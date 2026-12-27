"""Official `google-genai` Python SDK Adapter with Implicit/Explicit Caching & Thought Signature Passback."""

from __future__ import annotations

import base64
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


async def _maybe_await(fn: Any, arg: str) -> None:
    if fn is None:
        return
    res = fn(arg)
    if inspect.isawaitable(res):
        await res


def build_gemini_payload(
    *,
    profile: ModelRuntimeProfile,
    messages: Sequence[CanonicalMessage],
    tools: Sequence[ToolSpec] = (),
    tool_choice: Literal["auto", "none"] = "auto",
    thinking_mode: ThinkingMode = "default",
    cache_plan: CachePlan | None = None,
) -> dict[str, Any]:
    """Pure Google GenAI payload builder supporting `cached_content` & `thought_signature`."""
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []

    for m in messages:
        if m.role == "system":
            if isinstance(m.content, str) and m.content.strip():
                system_texts.append(m.content.strip())
            continue

        if m.role == "tool":
            fn_resp = {
                "function_response": {
                    "name": m.name or "tool",
                    "response": {
                        "result": m.content if isinstance(m.content, str) else json.dumps(m.content)
                    },
                }
            }
            if contents and contents[-1]["role"] == "user" and "function_response" in contents[-1]["parts"][0]:
                contents[-1]["parts"].append(fn_resp)
            else:
                contents.append({"role": "user", "parts": [fn_resp]})
            continue

        if m.role == "assistant":
            parts: list[dict[str, Any]] = []
            if isinstance(m.content, str) and m.content:
                parts.append({"text": m.content})
            for tc in m.tool_calls:
                fc_part: dict[str, Any] = {
                    "function_call": {"name": tc.name, "args": tc.arguments}
                }
                if (
                    tc.extra_content is not None
                    and (m.source_provider is None or m.source_provider == "gemini")
                ):
                    fc_part["thought_signature"] = tc.extra_content
                parts.append(fc_part)
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
            continue

        user_parts: list[dict[str, Any]] = []
        if isinstance(m.content, str):
            user_parts.append({"text": m.content})
        elif isinstance(m.content, list):
            for p in m.content:
                if isinstance(p, TextPart):
                    user_parts.append({"text": p.text})
                elif isinstance(p, ImagePart) and p.base64_data:
                    user_parts.append(
                        {
                            "inline_data": {
                                "mime_type": p.media_type,
                                "data": base64.b64decode(p.base64_data),
                            }
                        }
                    )
        contents.append({"role": "user", "parts": user_parts or [{"text": ""}]})

    config: dict[str, Any] = {}
    if system_texts:
        config["system_instruction"] = "\n\n".join(system_texts)
    if cache_plan and cache_plan.gemini_cached_content_name:
        config["cached_content"] = cache_plan.gemini_cached_content_name
    if tools:
        config["tools"] = [
            {
                "function_declarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in tools
                ]
            }
        ]
        if tool_choice == "none":
            config["tool_config"] = {"function_calling_config": {"mode": "NONE"}}

    if thinking_mode != "default" and profile.thinking_capability.kind != "none":
        budgets = {"off": 0, "low": 2048, "medium": 8192, "high": 16384, "max": 24576}
        if thinking_mode in budgets:
            config["thinking_config"] = {"thinking_budget": budgets[thinking_mode]}

    return {"model": profile.model, "contents": contents, "config": config}


class GeminiSDKAdapter:
    """Official `google.genai.Client` adapter."""

    def __init__(
        self,
        profile: ModelRuntimeProfile,
        *,
        api_key: str,
        client: Any = None,
    ) -> None:
        self._profile = profile
        self._api_key = api_key
        self._client = client

    @property
    def profile(self) -> ModelRuntimeProfile:
        return self._profile

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "Official `google-genai` SDK is required for Gemini models. "
                "Install with: pip install 'oneclick-harness[gemini]'"
            ) from exc
        self._client = genai.Client(api_key=self._api_key)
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
        payload = build_gemini_payload(
            profile=self._profile,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            thinking_mode=thinking_mode,
            cache_plan=cache_plan,
        )
        guard = StreamMarkupGuard()
        try:
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            calls: list[ToolCall] = []
            usage = UsageStats()
            streamed = 0

            if stream:
                resp_stream = await client.aio.models.generate_content_stream(
                    model=payload["model"],
                    contents=payload["contents"],
                    config=payload["config"] or None,
                )
                async for chunk in resp_stream:
                    self._consume_candidate(
                        chunk, guard, text_parts, thinking_parts, calls, usage
                    )
                    if text_parts and on_token:
                        streamed += 1
                        await _maybe_await(on_token, text_parts[-1])
                tail = guard.flush()
                if tail:
                    text_parts.append(tail)
                    await _maybe_await(on_token, tail)
            else:
                resp = await client.aio.models.generate_content(
                    model=payload["model"],
                    contents=payload["contents"],
                    config=payload["config"] or None,
                )
                self._consume_candidate(resp, guard, text_parts, thinking_parts, calls, usage)
                tail = guard.flush()
                if tail:
                    text_parts.append(tail)
                if text_parts and on_token:
                    await _maybe_await(on_token, "".join(text_parts))

            if thinking_parts and on_thinking:
                await _maybe_await(on_thinking, "".join(thinking_parts))

            usage.estimated_cost_usd = calculate_usage_cost(self._profile, usage)
            return ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    content="".join(text_parts) or None,
                    tool_calls=calls,
                    reasoning_content="".join(thinking_parts) or None,
                    source_provider="gemini",
                ),
                usage=usage,
                captured_markup=guard.captured_markup,
                captured_thinking="".join(thinking_parts),
                streamed_tokens=streamed,
                model_used=self._profile.model,
                provider_used="gemini",
            )
        except Exception as exc:
            status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            err = str(exc)
            overflow = "exceeds the maximum number of tokens" in err.lower()
            return ModelStepResponse(
                ok=False,
                status_code=int(status) if isinstance(status, int) else None,
                error=err,
                error_code="CONTEXT_OVERFLOW" if overflow else "GEMINI_ERROR",
                context_overflow=overflow,
                model_used=self._profile.model,
                provider_used="gemini",
            )

    def _consume_candidate(
        self,
        resp: Any,
        guard: StreamMarkupGuard,
        text_parts: list[str],
        thinking_parts: list[str],
        calls: list[ToolCall],
        usage: UsageStats,
    ) -> None:
        meta = getattr(resp, "usage_metadata", None)
        if meta is not None:
            usage.prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
            usage.completion_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
            usage.cached_read_tokens = int(getattr(meta, "cached_content_token_count", 0) or 0)

        candidates = getattr(resp, "candidates", None) or []
        if not candidates:
            return
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        for idx, p in enumerate(parts):
            is_thought = bool(getattr(p, "thought", False))
            txt = getattr(p, "text", None)
            if isinstance(txt, str) and txt:
                if is_thought:
                    thinking_parts.append(txt)
                else:
                    safe = guard.push(txt)
                    if safe:
                        text_parts.append(safe)
            fc = getattr(p, "function_call", None)
            if fc is not None and getattr(fc, "name", None):
                args = dict(getattr(fc, "args", None) or {})
                calls.append(
                    ToolCall(
                        id=getattr(fc, "id", None) or f"gemini_call_{len(calls) + idx}",
                        name=fc.name,
                        arguments=args,
                        raw_arguments=json.dumps(args, ensure_ascii=False),
                        extra_content=getattr(p, "thought_signature", None),
                    )
                )
