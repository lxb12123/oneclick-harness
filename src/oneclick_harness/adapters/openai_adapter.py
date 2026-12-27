"""Official `openai` Python SDK Adapter (OpenAI Native + All OpenAI-Compatible Vendors).

Architectural guarantees:
- Initializes `openai.AsyncOpenAI(max_retries=0)` so Harness Router owns 100% of retries,
  key rotation, circuit breaking, and cheapest-first failover.
- Uses `extra_body` escape hatch for vendor extensions (DeepSeek `thinking`, Qwen
  `enable_thinking` + `thinking_budget`, OpenRouter `reasoning`, etc.) and `model_extra`
  to read `reasoning_content`, `reasoning_details`, and `extra_content` losslessly.
- Enforces `profile.reasoning_replay_policy` (DeepSeek `intra_turn_only`, Kimi K3
  `verbatim_multi_turn`, cross-provider automatic stripping preventing foreign-block 400s).
- Built-in 4-level HTTP 400 self-healing + character-level `StreamMarkupGuard`.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from typing import Any, Literal

from ..guard import (
    StreamMarkupGuard,
    flatten_tool_history_for_plain_text_fallback,
)
from ..protocols.drivers import (
    build_thinking_extra_body,
    classify_upstream_400_fallback,
)
from ..types import (
    CachePlan,
    CanonicalMessage,
    ImagePart,
    ModelRuntimeProfile,
    ModelStepResponse,
    TextPart,
    ThinkingMode,
    ToolCall,
    ToolSpec,
    UpstreamOverrides,
    UsageStats,
)
from .base import OnThinkingCallback, OnTokenCallback, calculate_usage_cost


async def _maybe_await(fn: Any, arg: str) -> None:
    if fn is None:
        return
    res = fn(arg)
    if inspect.isawaitable(res):
        await res


def serialize_openai_messages(
    messages: Sequence[CanonicalMessage],
    profile: ModelRuntimeProfile,
    overrides: UpstreamOverrides | None = None,
) -> list[dict[str, Any]]:
    """Serialize Canonical IR to OpenAI wire messages respecting provider replay policies."""
    ov = overrides or UpstreamOverrides()
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user":
            last_user_idx = i
            break

    policy = profile.reasoning_replay_policy
    out_list: list[dict[str, Any]] = []

    for idx, m in enumerate(messages):
        content_wire: Any
        if isinstance(m.content, list):
            parts_wire: list[dict[str, Any]] = []
            for p in m.content:
                if isinstance(p, TextPart):
                    parts_wire.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    img_url = p.url or (
                        f"data:{p.media_type};base64,{p.base64_data}" if p.base64_data else ""
                    )
                    if img_url:
                        parts_wire.append(
                            {"type": "image_url", "image_url": {"url": img_url, "detail": p.detail}}
                        )
            content_wire = parts_wire
        else:
            content_wire = m.content

        item: dict[str, Any] = {"role": m.role, "content": content_wire}

        if m.role == "assistant":
            if m.tool_calls:
                serialized_calls: list[dict[str, Any]] = []
                for tc in m.tool_calls:
                    c_dict: dict[str, Any] = {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.raw_arguments
                            or json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    if (
                        tc.extra_content is not None
                        and (m.source_provider is None or m.source_provider == profile.provider)
                    ):
                        c_dict["extra_content"] = tc.extra_content
                    serialized_calls.append(c_dict)
                item["tool_calls"] = serialized_calls

            # Cross-provider safety: NEVER replay foreign provider reasoning blocks!
            same_provider = m.source_provider is None or m.source_provider == profile.provider
            if same_provider and not ov.omit_reasoning_content:
                if policy == "verbatim_multi_turn" and m.reasoning_content is not None:
                    item["reasoning_content"] = m.reasoning_content
                elif (
                    policy == "intra_turn_only"
                    and idx > last_user_idx
                    and m.reasoning_content is not None
                ):
                    item["reasoning_content"] = m.reasoning_content
                elif (
                    policy == "opaque_signature"
                    and idx > last_user_idx
                    and m.reasoning_details is not None
                ):
                    item["reasoning_details"] = m.reasoning_details

        elif m.role == "tool":
            if m.tool_call_id:
                item["tool_call_id"] = m.tool_call_id
            if m.name:
                item["name"] = m.name

        out_list.append(item)

    return out_list


def serialize_openai_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


class OpenAISDKAdapter:
    """Official `openai.AsyncOpenAI` adapter with 4-level HTTP 400 self-healing & StreamMarkupGuard."""

    def __init__(
        self,
        profile: ModelRuntimeProfile,
        *,
        api_key: str,
        base_url: str | None = None,
        client: Any = None,
        timeout: float = 90.0,
    ) -> None:
        self._profile = profile
        self._api_key = api_key
        self._base_url = (base_url or profile.base_url or "").strip() or None
        self._timeout = timeout
        self._client = client

    @property
    def profile(self) -> ModelRuntimeProfile:
        return self._profile

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "Official `openai` SDK is required for this model. "
                "Install with: pip install 'oneclick-harness[openai]'"
            ) from exc
        # Always max_retries=0 so OneClick Harness Router owns key rotation & failover!
        self._client = AsyncOpenAI(
            api_key=self._api_key or "ollama",
            base_url=self._base_url,
            max_retries=0,
            timeout=self._timeout,
        )
        return self._client

    def build_sdk_kwargs(
        self,
        *,
        messages: Sequence[CanonicalMessage],
        tools: Sequence[ToolSpec],
        tool_choice: Literal["auto", "none"],
        stream: bool,
        thinking_mode: ThinkingMode,
        cache_plan: CachePlan | None,
        overrides: UpstreamOverrides,
    ) -> tuple[dict[str, Any], dict[str, bool]]:
        """Pure request builder returning `(sdk_kwargs, sent_flags)` for testability and 400 healing."""
        wire_messages = serialize_openai_messages(messages, self._profile, overrides)
        has_sent_reasoning = any("reasoning_content" in m for m in wire_messages)

        kwargs: dict[str, Any] = {
            "model": self._profile.model,
            "messages": wire_messages,
            "stream": False if overrides.disable_stream else stream,
        }
        if kwargs["stream"]:
            kwargs["stream_options"] = {"include_usage": True}

        thinking_on = (
            self._profile.is_reasoning_model and thinking_mode != "off"
        ) or (
            thinking_mode in ("low", "medium", "high", "max")
            and not overrides.omit_thinking_params
        )

        has_sent_temp = False
        if (
            not thinking_on
            and not overrides.omit_temperature
            and self._profile.default_temperature is not None
        ):
            kwargs["temperature"] = self._profile.default_temperature
            has_sent_temp = True

        extra_body: dict[str, Any] = {}
        has_sent_thinking = False
        if thinking_mode != "default" and not overrides.omit_thinking_params:
            std_t, ext_t = build_thinking_extra_body(self._profile, thinking_mode)
            if std_t:
                kwargs.update(std_t)
                has_sent_thinking = True
            if ext_t:
                extra_body.update(ext_t)
                has_sent_thinking = True

        if cache_plan and self._profile.cache_wire_mode == "openai_keyed_ttl":
            if cache_plan.prompt_cache_key:
                extra_body["prompt_cache_key"] = cache_plan.prompt_cache_key

        if tools:
            kwargs["tools"] = serialize_openai_tools(tools)
            kwargs["tool_choice"] = tool_choice

        if extra_body:
            kwargs["extra_body"] = extra_body

        return kwargs, {
            "has_sent_temperature": has_sent_temp,
            "has_sent_reasoning_content": has_sent_reasoning,
            "has_sent_thinking_params": has_sent_thinking,
            "has_tools": bool(tools),
        }

    async def complete(
        self,
        *,
        messages: Sequence[CanonicalMessage],
        tools: Sequence[ToolSpec] = (),
        tool_choice: Literal["auto", "none"] = "auto",
        stream: bool = True,
        thinking_mode: ThinkingMode = "default",
        cache_plan: CachePlan | None = None,
        on_token: OnTokenCallback | None = None,
        on_thinking: OnThinkingCallback | None = None,
    ) -> ModelStepResponse:
        client = self._get_client()
        overrides = UpstreamOverrides()
        working_messages = list(messages)
        working_tools = list(tools)
        working_tool_choice = tool_choice

        for _attempt in range(5):
            kwargs, flags = self.build_sdk_kwargs(
                messages=working_messages,
                tools=working_tools,
                tool_choice=working_tool_choice,
                stream=stream,
                thinking_mode=thinking_mode,
                cache_plan=cache_plan,
                overrides=overrides,
            )
            try:
                if kwargs["stream"]:
                    return await self._consume_stream(
                        client, kwargs, thinking_mode, on_token, on_thinking
                    )
                return await self._consume_non_stream(
                    client, kwargs, thinking_mode, on_token, on_thinking
                )
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                err_text = str(exc)
                if status is None:
                    return ModelStepResponse(
                        ok=False,
                        status_code=None,
                        error=err_text,
                        error_code="NETWORK_ERROR",
                        model_used=self._profile.model,
                        provider_used=self._profile.provider,
                    )

                action = classify_upstream_400_fallback(
                    status=int(status),
                    err_text=err_text,
                    has_tools_payload=flags["has_tools"],
                    tool_choice=working_tool_choice,
                    stream=bool(kwargs["stream"]),
                    overrides=overrides,
                    has_sent_temperature=flags["has_sent_temperature"],
                    has_sent_reasoning_content=flags["has_sent_reasoning_content"],
                    has_sent_thinking_params=flags["has_sent_thinking_params"],
                )
                if action == "context_overflow":
                    return ModelStepResponse(
                        ok=False,
                        status_code=int(status),
                        error=err_text,
                        error_code="CONTEXT_OVERFLOW",
                        context_overflow=True,
                        model_used=self._profile.model,
                        provider_used=self._profile.provider,
                    )
                if action == "tools_unsupported":
                    return ModelStepResponse(
                        ok=False,
                        status_code=int(status),
                        error=err_text,
                        error_code="TOOLS_UNSUPPORTED",
                        tools_unsupported=True,
                        model_used=self._profile.model,
                        provider_used=self._profile.provider,
                    )
                if action == "omit_temperature":
                    overrides.omit_temperature = True
                    continue
                if action == "omit_thinking_params":
                    overrides.omit_thinking_params = True
                    continue
                if action == "omit_reasoning_content":
                    overrides.omit_reasoning_content = True
                    continue
                if action == "disable_stream":
                    overrides.disable_stream = True
                    continue
                if action == "flatten_tool_choice_none":
                    working_messages = flatten_tool_history_for_plain_text_fallback(
                        working_messages
                    )
                    working_tools = []
                    continue

                return ModelStepResponse(
                    ok=False,
                    status_code=int(status),
                    error=err_text,
                    error_code=f"HTTP_{status}",
                    model_used=self._profile.model,
                    provider_used=self._profile.provider,
                )

        return ModelStepResponse(
            ok=False,
            status_code=400,
            error="Exhausted HTTP 400 recovery attempts",
            error_code="HTTP_400_EXHAUSTED",
            model_used=self._profile.model,
            provider_used=self._profile.provider,
        )

    async def _consume_stream(
        self,
        client: Any,
        kwargs: dict[str, Any],
        thinking_mode: ThinkingMode,
        on_token: OnTokenCallback | None,
        on_thinking: OnThinkingCallback | None,
    ) -> ModelStepResponse:
        guard = StreamMarkupGuard()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        saw_reasoning_field = False
        reasoning_details: Any = None
        tool_acc: dict[int, dict[str, Any]] = {}
        usage = UsageStats()
        streamed_tokens = 0

        stream_resp = await client.chat.completions.create(**kwargs)
        async for chunk in stream_resp:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                self._extract_usage(chunk_usage, usage)

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            extra = getattr(delta, "model_extra", None) or {}
            r_text = extra.get("reasoning_content") or extra.get("reasoning")
            if isinstance(r_text, str) and r_text:
                saw_reasoning_field = True
                reasoning_parts.append(r_text)
                await _maybe_await(on_thinking, r_text)
            if "reasoning_details" in extra and extra["reasoning_details"] is not None:
                saw_reasoning_field = True
                reasoning_details = extra["reasoning_details"]

            delta_content = getattr(delta, "content", None)
            if isinstance(delta_content, str) and delta_content:
                safe = guard.push(delta_content)
                if safe:
                    content_parts.append(safe)
                    streamed_tokens += 1
                    await _maybe_await(on_token, safe)

            delta_calls = getattr(delta, "tool_calls", None) or []
            for tc in delta_calls:
                idx = getattr(tc, "index", 0) or 0
                slot = tool_acc.setdefault(
                    idx, {"id": f"call_{idx}", "name": "", "args": "", "extra": None}
                )
                tc_id = getattr(tc, "id", None)
                if tc_id:
                    slot["id"] = tc_id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        slot["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        slot["args"] += fn.arguments
                tc_extra = getattr(tc, "model_extra", None) or {}
                if "extra_content" in tc_extra and tc_extra["extra_content"] is not None:
                    slot["extra"] = tc_extra["extra_content"]

        tail = guard.flush()
        if tail:
            content_parts.append(tail)
            streamed_tokens += 1
            await _maybe_await(on_token, tail)

        if guard.captured_thinking:
            await _maybe_await(on_thinking, guard.captured_thinking)

        calls = self._finalize_tool_calls(tool_acc)
        msg = self._finalize_message(
            content="".join(content_parts) or None,
            calls=calls,
            reasoning="".join(reasoning_parts),
            saw_reasoning_field=saw_reasoning_field,
            inline_thinking=guard.captured_thinking,
            reasoning_details=reasoning_details,
            thinking_disabled=(thinking_mode == "off"),
        )
        usage.estimated_cost_usd = calculate_usage_cost(self._profile, usage)
        return ModelStepResponse(
            ok=True,
            message=msg,
            usage=usage,
            captured_markup=guard.captured_markup,
            captured_thinking=guard.captured_thinking,
            streamed_tokens=streamed_tokens,
            model_used=self._profile.model,
            provider_used=self._profile.provider,
        )

    async def _consume_non_stream(
        self,
        client: Any,
        kwargs: dict[str, Any],
        thinking_mode: ThinkingMode,
        on_token: OnTokenCallback | None,
        on_thinking: OnThinkingCallback | None,
    ) -> ModelStepResponse:
        resp = await client.chat.completions.create(**kwargs)
        usage = UsageStats()
        if getattr(resp, "usage", None) is not None:
            self._extract_usage(resp.usage, usage)

        choices = getattr(resp, "choices", None) or []
        raw_msg = getattr(choices[0], "message", None) if choices else None
        guard = StreamMarkupGuard()
        raw_content = getattr(raw_msg, "content", None) if raw_msg else None
        clean_content = ""
        if isinstance(raw_content, str) and raw_content:
            clean_content = guard.push(raw_content) + guard.flush()
            if clean_content:
                await _maybe_await(on_token, clean_content)

        extra = getattr(raw_msg, "model_extra", None) or {}
        r_text = extra.get("reasoning_content") or extra.get("reasoning") or ""
        saw_r = isinstance(extra.get("reasoning_content"), str) or isinstance(
            extra.get("reasoning"), str
        )
        r_details = extra.get("reasoning_details")
        if r_text:
            await _maybe_await(on_thinking, r_text)
        elif guard.captured_thinking:
            await _maybe_await(on_thinking, guard.captured_thinking)

        calls: list[ToolCall] = []
        raw_calls = getattr(raw_msg, "tool_calls", None) or []
        for idx, tc in enumerate(raw_calls):
            fn = getattr(tc, "function", None)
            if not fn or not getattr(fn, "name", None):
                continue
            raw_args = getattr(fn, "arguments", "{}") or "{}"
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            except Exception:
                parsed_args = {}
            tc_extra = getattr(tc, "model_extra", None) or {}
            calls.append(
                ToolCall(
                    id=getattr(tc, "id", None) or f"call_{idx}",
                    name=fn.name,
                    arguments=parsed_args,
                    raw_arguments=raw_args,
                    extra_content=tc_extra.get("extra_content"),
                )
            )

        msg = self._finalize_message(
            content=clean_content or None,
            calls=calls,
            reasoning=r_text if isinstance(r_text, str) else "",
            saw_reasoning_field=saw_r,
            inline_thinking=guard.captured_thinking,
            reasoning_details=r_details,
            thinking_disabled=(thinking_mode == "off"),
        )
        usage.estimated_cost_usd = calculate_usage_cost(self._profile, usage)
        return ModelStepResponse(
            ok=True,
            message=msg,
            usage=usage,
            captured_markup=guard.captured_markup,
            captured_thinking=guard.captured_thinking,
            streamed_tokens=1 if clean_content else 0,
            model_used=self._profile.model,
            provider_used=self._profile.provider,
        )

    def _finalize_tool_calls(self, acc: dict[int, dict[str, Any]]) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for idx in sorted(acc.keys()):
            slot = acc[idx]
            name = (slot["name"] or "").strip()
            if not name:
                continue
            raw_args = slot["args"] or "{}"
            try:
                parsed = json.loads(raw_args)
                if not isinstance(parsed, dict):
                    parsed = {"value": parsed}
            except Exception:
                parsed = {}
            calls.append(
                ToolCall(
                    id=slot["id"] or f"call_{idx}",
                    name=name,
                    arguments=parsed,
                    raw_arguments=raw_args,
                    extra_content=slot["extra"],
                )
            )
        return calls

    def _finalize_message(
        self,
        *,
        content: str | None,
        calls: list[ToolCall],
        reasoning: str,
        saw_reasoning_field: bool,
        inline_thinking: str,
        reasoning_details: Any,
        thinking_disabled: bool,
    ) -> CanonicalMessage:
        final_reasoning: str | None = None
        if self._profile.reasoning_replay_policy in ("intra_turn_only", "verbatim_multi_turn"):
            if saw_reasoning_field:
                final_reasoning = reasoning
            elif inline_thinking:
                final_reasoning = inline_thinking
            elif (
                self._profile.ensure_empty_reasoning_on_tool_call
                and calls
                and not thinking_disabled
            ):
                final_reasoning = ""

        return CanonicalMessage(
            role="assistant",
            content=content,
            tool_calls=calls,
            reasoning_content=final_reasoning,
            reasoning_details=reasoning_details,
            source_provider=self._profile.provider,
        )

    def _extract_usage(self, raw_usage: Any, target: UsageStats) -> None:
        target.prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
        target.completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
        extra = getattr(raw_usage, "model_extra", None) or {}
        details = getattr(raw_usage, "prompt_tokens_details", None)
        cached = (
            getattr(details, "cached_tokens", None)
            if details is not None
            else extra.get("prompt_cache_hit_tokens")
        )
        if cached:
            target.cached_read_tokens = int(cached)
        comp_details = getattr(raw_usage, "completion_tokens_details", None)
        if comp_details is not None and getattr(comp_details, "reasoning_tokens", None):
            target.reasoning_tokens = int(comp_details.reasoning_tokens)
