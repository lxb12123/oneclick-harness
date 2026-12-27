"""Official `anthropic` Python SDK Adapter with Strict Cache Breakpoint & Defer-Loading Synergy.

Architectural guarantees:
- Wraps `anthropic.AsyncAnthropic(max_retries=0)` (also accepts `AsyncAnthropicBedrock` /
  `AsyncAnthropicVertex` clients via dependency injection).
- **Structurally prevents the Anthropic HTTP 400 `defer_loading` + `cache_control` conflict**:
  places `cache_control: {"type": "ephemeral"}` ONLY on the static system prompt block,
  the **last non-deferred tool**, and an optional sliding breakpoint at the conversation tail.
- Native `thinking` + `signature` passback strictly scoped to `source_provider == "anthropic"`
  so cross-provider fallbacks never crash Anthropic validation.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from typing import Any, Literal

from ..guard import StreamMarkupGuard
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
    UsageStats,
)
from .base import OnThinkingCallback, OnTokenCallback, calculate_usage_cost

_EPHEMERAL_CACHE = {"type": "ephemeral"}


async def _maybe_await(fn: Any, arg: str) -> None:
    if fn is None:
        return
    res = fn(arg)
    if inspect.isawaitable(res):
        await res


def build_anthropic_payload(
    *,
    profile: ModelRuntimeProfile,
    messages: Sequence[CanonicalMessage],
    tools: Sequence[ToolSpec] = (),
    tool_choice: Literal["auto", "none"] = "auto",
    thinking_mode: ThinkingMode = "default",
    cache_plan: CachePlan | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Pure Anthropic Messages payload builder — guaranteed zero cache_control/defer_loading conflict."""
    system_texts: list[str] = []
    wire_messages: list[dict[str, Any]] = []

    for m in messages:
        if m.role == "system":
            if isinstance(m.content, str) and m.content.strip():
                system_texts.append(m.content.strip())
            continue

        if m.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id or "tool_call",
                "content": m.content if isinstance(m.content, str) else json.dumps(m.content or ""),
            }
            # Anthropic requires consecutive tool results to be merged into a single `user` turn
            if (
                wire_messages
                and wire_messages[-1]["role"] == "user"
                and isinstance(wire_messages[-1]["content"], list)
                and wire_messages[-1]["content"]
                and wire_messages[-1]["content"][0].get("type") == "tool_result"
            ):
                wire_messages[-1]["content"].append(block)
            else:
                wire_messages.append({"role": "user", "content": [block]})
            continue

        if m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            # Replay Anthropic thinking blocks ONLY if they came from Anthropic with a signature
            if (
                m.source_provider == "anthropic"
                and m.reasoning_content
                and m.reasoning_signature
            ):
                blocks.append(
                    {
                        "type": "thinking",
                        "thinking": m.reasoning_content,
                        "signature": m.reasoning_signature,
                    }
                )
            if isinstance(m.content, str) and m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            if not blocks:
                blocks.append({"type": "text", "text": ""})
            wire_messages.append({"role": "assistant", "content": blocks})
            continue

        # role == "user"
        user_blocks: list[dict[str, Any]] = []
        if isinstance(m.content, str):
            user_blocks.append({"type": "text", "text": m.content})
        elif isinstance(m.content, list):
            for p in m.content:
                if isinstance(p, TextPart):
                    user_blocks.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    if p.base64_data:
                        user_blocks.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": p.media_type,
                                    "data": p.base64_data,
                                },
                            }
                        )
                    elif p.url:
                        user_blocks.append(
                            {"type": "image", "source": {"type": "url", "url": p.url}}
                        )
        wire_messages.append({"role": "user", "content": user_blocks})

    # Apply sliding tail cache breakpoint ONLY on the penultimate/last user/tool block
    if cache_plan and cache_plan.enable_sliding_tail_cache and len(wire_messages) >= 2:
        target_msg = wire_messages[-1]
        if isinstance(target_msg.get("content"), list) and target_msg["content"]:
            target_msg["content"][-1]["cache_control"] = dict(_EPHEMERAL_CACHE)

    payload: dict[str, Any] = {
        "model": profile.model,
        "max_tokens": max_tokens or min(16_384, profile.max_output_tokens),
        "messages": wire_messages,
    }

    if system_texts:
        sys_block: dict[str, Any] = {"type": "text", "text": "\n\n".join(system_texts)}
        if cache_plan and cache_plan.enable_static_prefix_cache:
            sys_block["cache_control"] = dict(_EPHEMERAL_CACHE)
        payload["system"] = [sys_block]

    # Tools array: place `cache_control` STRICTLY on the LAST NON-DEFERRED tool!
    if tools:
        wire_tools: list[dict[str, Any]] = []
        last_non_deferred_idx = -1
        for i, t in enumerate(tools):
            t_obj: dict[str, Any] = {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            if t.deferred:
                t_obj["defer_loading"] = True
            else:
                last_non_deferred_idx = i
            wire_tools.append(t_obj)

        if (
            cache_plan
            and cache_plan.enable_static_prefix_cache
            and last_non_deferred_idx >= 0
            and not wire_tools[last_non_deferred_idx].get("defer_loading")
        ):
            wire_tools[last_non_deferred_idx]["cache_control"] = dict(_EPHEMERAL_CACHE)

        payload["tools"] = wire_tools
        payload["tool_choice"] = {"type": "none"} if tool_choice == "none" else {"type": "auto"}

    # Native Anthropic extended thinking
    if thinking_mode in ("low", "medium", "high", "max"):
        budgets = {"low": 2048, "medium": 8192, "high": 16384, "max": 32768}
        budget = budgets[thinking_mode]
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        if payload["max_tokens"] <= budget:
            payload["max_tokens"] = budget + 4096
    elif profile.default_temperature is not None and not profile.is_reasoning_model:
        payload["temperature"] = profile.default_temperature

    return payload


class AnthropicSDKAdapter:
    """Official `anthropic.AsyncAnthropic` adapter with cache breakpoint synergy."""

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
        self._base_url = base_url
        self._timeout = timeout
        self._client = client

    @property
    def profile(self) -> ModelRuntimeProfile:
        return self._profile

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:
            raise ImportError(
                "Official `anthropic` SDK is required for Claude models. "
                "Install with: pip install 'oneclick-harness[anthropic]'"
            ) from exc
        kwargs: dict[str, Any] = {
            "api_key": self._api_key,
            "max_retries": 0,
            "timeout": self._timeout,
        }
        if self._base_url:
            kwargs["base_url"] = self._base_url
        self._client = AsyncAnthropic(**kwargs)
        return self._client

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
        payload = build_anthropic_payload(
            profile=self._profile,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            thinking_mode=thinking_mode,
            cache_plan=cache_plan,
        )
        guard = StreamMarkupGuard()
        try:
            if stream:
                text_parts: list[str] = []
                thinking_parts: list[str] = []
                signature: str | None = None
                calls: list[ToolCall] = []
                usage = UsageStats()
                streamed = 0

                async with client.messages.stream(**payload) as s:
                    async for event in s:
                        etype = getattr(event, "type", "")
                        if etype == "content_block_delta":
                            delta = getattr(event, "delta", None)
                            dtype = getattr(delta, "type", "")
                            if dtype == "text_delta":
                                safe = guard.push(getattr(delta, "text", "") or "")
                                if safe:
                                    text_parts.append(safe)
                                    streamed += 1
                                    await _maybe_await(on_token, safe)
                            elif dtype == "thinking_delta":
                                t_chunk = getattr(delta, "thinking", "") or ""
                                if t_chunk:
                                    thinking_parts.append(t_chunk)
                                    await _maybe_await(on_thinking, t_chunk)
                            elif dtype == "signature_delta":
                                sig_chunk = getattr(delta, "signature", "") or ""
                                signature = (signature or "") + sig_chunk

                    final_msg = await s.get_final_message()
                    tail = guard.flush()
                    if tail:
                        text_parts.append(tail)
                        await _maybe_await(on_token, tail)
                    self._extract_final_blocks_and_usage(
                        final_msg, calls, usage, thinking_parts, signature
                    )
                    if not signature:
                        for b in getattr(final_msg, "content", []) or []:
                            if getattr(b, "type", "") == "thinking" and getattr(b, "signature", None):
                                signature = b.signature

                usage.estimated_cost_usd = calculate_usage_cost(self._profile, usage)
                return ModelStepResponse(
                    ok=True,
                    message=CanonicalMessage(
                        role="assistant",
                        content="".join(text_parts) or None,
                        tool_calls=calls,
                        reasoning_content="".join(thinking_parts) or None,
                        reasoning_signature=signature,
                        source_provider="anthropic",
                    ),
                    usage=usage,
                    captured_markup=guard.captured_markup,
                    captured_thinking="".join(thinking_parts),
                    streamed_tokens=streamed,
                    model_used=self._profile.model,
                    provider_used="anthropic",
                )

            resp = await client.messages.create(**payload)
            text_parts = []
            thinking_parts = []
            signature = None
            calls = []
            usage = UsageStats()
            for b in getattr(resp, "content", []) or []:
                btype = getattr(b, "type", "")
                if btype == "text":
                    clean = guard.push(getattr(b, "text", "") or "") + guard.flush()
                    if clean:
                        text_parts.append(clean)
                        await _maybe_await(on_token, clean)
                elif btype == "thinking":
                    t_str = getattr(b, "thinking", "") or ""
                    if t_str:
                        thinking_parts.append(t_str)
                        await _maybe_await(on_thinking, t_str)
                    if getattr(b, "signature", None):
                        signature = b.signature
            self._extract_final_blocks_and_usage(resp, calls, usage, thinking_parts, signature)
            usage.estimated_cost_usd = calculate_usage_cost(self._profile, usage)
            return ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    content="".join(text_parts) or None,
                    tool_calls=calls,
                    reasoning_content="".join(thinking_parts) or None,
                    reasoning_signature=signature,
                    source_provider="anthropic",
                ),
                usage=usage,
                captured_markup=guard.captured_markup,
                captured_thinking="".join(thinking_parts),
                streamed_tokens=1 if text_parts else 0,
                model_used=self._profile.model,
                provider_used="anthropic",
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            err = str(exc)
            overflow = status in (400, 413) and "prompt is too long" in err.lower()
            return ModelStepResponse(
                ok=False,
                status_code=int(status) if status is not None else None,
                error=err,
                error_code="CONTEXT_OVERFLOW" if overflow else f"HTTP_{status or 'ERR'}",
                context_overflow=overflow,
                model_used=self._profile.model,
                provider_used="anthropic",
            )

    def _extract_final_blocks_and_usage(
        self,
        resp: Any,
        calls: list[ToolCall],
        usage: UsageStats,
        thinking_parts: list[str],
        signature: str | None,
    ) -> None:
        for b in getattr(resp, "content", []) or []:
            if getattr(b, "type", "") == "tool_use":
                inp = getattr(b, "input", {}) or {}
                calls.append(
                    ToolCall(
                        id=getattr(b, "id", "toolu_0"),
                        name=getattr(b, "name", ""),
                        arguments=inp if isinstance(inp, dict) else {"value": inp},
                        raw_arguments=json.dumps(inp, ensure_ascii=False),
                    )
                )
        raw_u = getattr(resp, "usage", None)
        if raw_u is not None:
            usage.prompt_tokens = int(getattr(raw_u, "input_tokens", 0) or 0)
            usage.completion_tokens = int(getattr(raw_u, "output_tokens", 0) or 0)
            usage.cached_read_tokens = int(getattr(raw_u, "cache_read_input_tokens", 0) or 0)
            usage.cached_write_tokens = int(
                getattr(raw_u, "cache_creation_input_tokens", 0) or 0
            )
            usage.prompt_tokens += usage.cached_read_tokens + usage.cached_write_tokens
