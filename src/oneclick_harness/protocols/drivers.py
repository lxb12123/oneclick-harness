"""Layer 2 — Family Protocol Ruler, Dual-Layer Profile Merger & HTTP 400 Self-Healing.

Combines:
- Layer 1 (Data Ruler: `models.dev` -> `BerriAI/litellm` -> Bundled Snapshot)
- Layer 2 (Family Protocol Ruler: 6+ vendor wire families covering cache syntax,
  reasoning replay rules, Context Rot retention ratio, and native compact support)
into a single immutable `ModelRuntimeProfile`.

Also carries the battle-tested HTTP 400 4-level automatic self-healing classifier
and vendor-specific `extra_body` builder for official SDK adapters.
"""

from __future__ import annotations

import re
from typing import Any, Literal
from urllib.parse import urlparse

from ..catalog.bundled_snapshot import CatalogSpecEntry
from ..catalog.live_registry import LiveModelCatalog, global_model_catalog
from ..types import (
    ModelRuntimeProfile,
    ProviderFamily,
    ReasoningReplayPolicy,
    ThinkingCapability,
    ThinkingMode,
    TransportKind,
    UpstreamOverrides,
)

Upstream400Action = Literal[
    "context_overflow",
    "vision_unsupported",
    "omit_temperature",
    "omit_thinking_params",
    "omit_reasoning_content",
    "disable_stream",
    "flatten_tool_choice_none",
    "tools_unsupported",
    "none",
]

DEFAULT_BASE_URLS: dict[ProviderFamily, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "qwen_dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "moonshot_kimi": "https://api.moonshot.cn/v1",
    "zhipu_glm": "https://open.bigmodel.cn/api/paas/v4",
    "xai_grok": "https://api.x.ai/v1",
    "ollama_local": "http://localhost:11434/v1",
    "generic_openai": "https://api.openai.com/v1",
}


def detect_provider_family(
    model: str,
    base_url: str = "",
    api_key: str = "",
) -> ProviderFamily:
    """Zero-config provider classifier using base_url -> key prefix -> model ID."""
    host = ""
    if base_url:
        try:
            host = (urlparse(base_url).hostname or "").lower()
        except Exception:
            host = base_url.lower()

    m = (model or "").strip().lower()
    k = (api_key or "").strip()

    # 1. Explicit host signal
    if "openrouter.ai" in host:
        return "openrouter"
    if "deepseek" in host:
        return "deepseek"
    if "anthropic.com" in host:
        return "anthropic"
    if "generativelanguage.googleapis.com" in host or "aiplatform.googleapis.com" in host:
        return "gemini"
    if "api.openai.com" in host or "openai.azure.com" in host:
        return "openai"
    if "dashscope.aliyuncs.com" in host:
        return "qwen_dashscope"
    if "moonshot.cn" in host or "moonshot.ai" in host:
        return "moonshot_kimi"
    if "bigmodel.cn" in host:
        return "zhipu_glm"
    if "api.x.ai" in host:
        return "xai_grok"
    if host in ("localhost", "127.0.0.1", "0.0.0.0") or "ollama" in host:
        return "ollama_local"

    # 2. Explicit model prefix (e.g. `openrouter/anthropic/claude-sonnet-4`)
    if m.startswith("openrouter/"):
        return "openrouter"
    if m.startswith("ollama/"):
        return "ollama_local"

    # 3. API key prefix hint (when user passes a raw key without base_url)
    if k.startswith("sk-or-"):
        return "openrouter"
    if k.startswith("sk-ant-"):
        return "anthropic"
    if k.startswith("AIza"):
        return "gemini"

    # 4. Model ID classification
    if "deepseek" in m:
        return "deepseek"
    if "claude" in m:
        return "anthropic"
    if "gemini" in m:
        return "gemini"
    if re.search(r"(?:^|/)(?:o1|o3|o4|gpt-[4-9]|chatgpt|codex)", m):
        return "openai"
    if "qwen" in m or m.startswith("qwq"):
        return "qwen_dashscope"
    if "kimi" in m or "moonshot" in m:
        return "moonshot_kimi"
    if "glm-" in m:
        return "zhipu_glm"
    if "grok" in m:
        return "xai_grok"

    return "generic_openai"


def infer_default_model_from_key(api_key: str) -> str:
    """Allows `Agent(api_key='sk-ant-...')` zero-model-name initialization."""
    k = (api_key or "").strip()
    if k.startswith("sk-ant-"):
        return "claude-sonnet-4"
    if k.startswith("AIza"):
        return "gemini-2.5-pro"
    if k.startswith("sk-or-"):
        return "deepseek/deepseek-chat"
    return "gpt-4.1-mini"


def _resolve_transport(provider: ProviderFamily, base_url: str) -> TransportKind:
    # If user points Claude/Gemini at an OpenAI-compatible proxy base_url, use openai_compat!
    if base_url:
        host = (urlparse(base_url).hostname or "").lower()
        if provider == "anthropic" and "anthropic.com" not in host:
            return "openai_compat"
        if provider == "gemini" and "googleapis.com" not in host:
            return "openai_compat"
    if provider == "anthropic":
        return "anthropic"
    if provider == "gemini":
        return "gemini"
    if provider == "openai":
        return "openai"
    return "openai_compat"


def _detect_local_reasoning_and_caps(
    provider: ProviderFamily, model: str
) -> tuple[bool, ThinkingCapability, bool, int, int]:
    """Deterministic local fallback for reasoning, vision, and context window."""
    full = (model or "").strip().lower()
    bare = full.rsplit("/", 1)[-1]

    # Context window fallback
    ctx = 128_000
    k_match = re.search(r"(?:^|[-_.:/])(\d+)k(?:$|[-_.:/])", bare)
    if k_match:
        kv = int(k_match.group(1))
        if 4 <= kv <= 2048:
            ctx = kv * 1024
    elif provider == "deepseek" or "deepseek" in bare:
        ctx = 1_048_576 if (bare == "deepseek-flash" or "v4" in bare) else 128_000
    elif provider == "gemini" or "gemini" in bare:
        ctx = 1_048_576
    elif provider == "anthropic" or "claude" in bare:
        ctx = 200_000
    elif provider == "openai":
        if "gpt-4.1" in bare:
            ctx = 1_047_576
        elif re.match(r"^gpt-[5-9]", bare):
            ctx = 400_000
        elif re.match(r"^o[134]", bare):
            ctx = 200_000
    elif provider == "moonshot_kimi" or "kimi" in bare:
        ctx = 1_048_576 if "k3" in bare else (262_144 if "k2.5" in bare else 131_072)
    elif provider == "ollama_local":
        ctx = 32_768

    # Vision fallback
    vision = False
    if provider in ("anthropic", "gemini"):
        vision = True
    elif provider == "openai" and not bare.startswith(("gpt-3.5", "o1-mini", "o3-mini")):
        vision = True
    elif provider == "deepseek":
        vision = bare == "deepseek-flash" or "vl" in bare or "v4" in bare and "flash" in bare
    elif any(tag in bare for tag in ("vl", "vision", "omni", "k2.5", "k3", "4o", "claude", "gemini")):
        vision = True

    # Reasoning & thinking capability fallback
    is_reasoning = False
    cap = ThinkingCapability(kind="none", can_disable=False, default_mode="off")
    if bare == "deepseek-flash" or "deepseek-v4" in full:
        is_reasoning = True
        cap = ThinkingCapability(
            kind="levels", levels=("low", "high", "max"), can_disable=True, default_mode="high"
        )
    elif "deepseek" in full and any(w in full for w in ("reasoner", "r1", "thinking")):
        is_reasoning = True
        cap = ThinkingCapability(kind="toggle", can_disable=True, default_mode="high")
    elif provider == "deepseek":
        cap = ThinkingCapability(kind="toggle", can_disable=True, default_mode="off")
    elif re.match(r"^(?:o1|o3|o4)(?:$|[-_.:])", bare) or (
        re.match(r"^gpt-[5-9]", bare) and "chat" not in bare
    ):
        is_reasoning = True
        can_dis = bool(re.match(r"^gpt-[5-9]", bare))
        cap = ThinkingCapability(
            kind="levels", levels=("low", "medium", "high"), can_disable=can_dis, default_mode="medium"
        )
    elif "gemini-2.5" in bare or "gemini-3" in bare or ("gemini" in bare and "thinking" in bare):
        is_reasoning = True
        cap = ThinkingCapability(
            kind="levels",
            levels=("low", "medium", "high"),
            can_disable="pro" not in bare,
            default_mode="medium",
        )
    elif "claude" in bare and re.search(r"thinking|3[.-]7|(?:sonnet|opus|haiku)-[4-9]", bare):
        is_reasoning = True
        cap = ThinkingCapability(
            kind="levels",
            levels=("low", "medium", "high", "max"),
            can_disable=True,
            default_mode="medium",
        )
    elif bare.startswith("qwq") or (bare.startswith("qwen3") and "instruct" not in bare):
        is_reasoning = True
        cap = ThinkingCapability(
            kind="levels",
            levels=("low", "medium", "high"),
            can_disable=not bare.startswith("qwq"),
            default_mode="medium",
        )
    elif ("kimi" in bare and any(w in bare for w in ("thinking", "k2.5", "k3"))) or (
        "glm" in bare and any(w in bare for w in ("z1", "thinking"))
    ):
        is_reasoning = True
        cap = ThinkingCapability(kind="toggle", can_disable=True, default_mode="high")
    elif re.search(r"(?:^|[-_/])(?:reasoner|reasoning|thinking|r1)(?:$|[-_.:])", full):
        is_reasoning = True
        cap = ThinkingCapability(kind="toggle", can_disable=False, default_mode="high")

    return is_reasoning, cap, vision, (8 if vision else 0), ctx


def _family_protocol_rules(
    provider: ProviderFamily, bare_model: str
) -> dict[str, Any]:
    """Layer 2 — Fixed 6-Family Protocol Ruler (cache syntax, replay rule, rot curve)."""
    if provider == "anthropic":
        return {
            "cache_wire_mode": "anthropic_breakpoints",
            "reasoning_replay_policy": "opaque_signature",
            "rot_effective_ratio": 0.60,
            "supports_native_compact": True,
            "uses_max_completion_tokens": False,
            "may_emit_inline_think_tags": False,
            "ensure_empty_reasoning_on_tool_call": False,
            "recommended_max_core_tools": 7,
            "default_cliff": 200_000,
        }
    if provider == "openai":
        is_o_or_5 = bool(re.match(r"^(?:o[134]|gpt-[5-9])", bare_model))
        return {
            "cache_wire_mode": "openai_keyed_ttl",
            "reasoning_replay_policy": "strip_all",
            "rot_effective_ratio": 0.65,
            "supports_native_compact": True,
            "uses_max_completion_tokens": is_o_or_5,
            "may_emit_inline_think_tags": False,
            "ensure_empty_reasoning_on_tool_call": False,
            "recommended_max_core_tools": 7,
            "default_cliff": None,
        }
    if provider == "gemini":
        is_pro = "pro" in bare_model
        return {
            "cache_wire_mode": "gemini_implicit_or_resource",
            "reasoning_replay_policy": "opaque_signature",
            "rot_effective_ratio": 0.60,
            "supports_native_compact": False,
            "uses_max_completion_tokens": False,
            "may_emit_inline_think_tags": False,
            "ensure_empty_reasoning_on_tool_call": False,
            "recommended_max_core_tools": 7,
            "default_cliff": 200_000 if is_pro else None,
        }
    if provider == "deepseek":
        return {
            "cache_wire_mode": "auto_prefix_disk",
            "reasoning_replay_policy": "intra_turn_only",
            "rot_effective_ratio": 0.65,
            "supports_native_compact": False,
            "uses_max_completion_tokens": False,
            "may_emit_inline_think_tags": True,
            "ensure_empty_reasoning_on_tool_call": True,
            "recommended_max_core_tools": 7,
            "default_cliff": None,
        }
    if provider == "moonshot_kimi":
        # Kimi K3 explicitly preserves verbatim multi-turn reasoning_content for cache + coherence
        replay: ReasoningReplayPolicy = (
            "verbatim_multi_turn" if "k3" in bare_model else "intra_turn_only"
        )
        return {
            "cache_wire_mode": "auto_prefix_disk",
            "reasoning_replay_policy": replay,
            "rot_effective_ratio": 0.60,
            "supports_native_compact": False,
            "uses_max_completion_tokens": False,
            "may_emit_inline_think_tags": True,
            "ensure_empty_reasoning_on_tool_call": False,
            "recommended_max_core_tools": 7,
            "default_cliff": None,
        }
    if provider == "qwen_dashscope":
        return {
            "cache_wire_mode": "qwen_dual",
            "reasoning_replay_policy": "intra_turn_only",
            "rot_effective_ratio": 0.60,
            "supports_native_compact": False,
            "uses_max_completion_tokens": False,
            "may_emit_inline_think_tags": True,
            "ensure_empty_reasoning_on_tool_call": False,
            "recommended_max_core_tools": 6,
            "default_cliff": None,
        }
    if provider == "ollama_local":
        return {
            "cache_wire_mode": "auto_prefix_disk",
            "reasoning_replay_policy": "intra_turn_only",
            "rot_effective_ratio": 0.55,
            "supports_native_compact": False,
            "uses_max_completion_tokens": False,
            "may_emit_inline_think_tags": True,
            "ensure_empty_reasoning_on_tool_call": False,
            "recommended_max_core_tools": 5,
            "default_cliff": None,
        }
    # openrouter, zhipu_glm, xai_grok, generic_openai
    return {
        "cache_wire_mode": "auto_prefix_disk" if provider != "generic_openai" else "none",
        "reasoning_replay_policy": "opaque_signature"
        if provider == "openrouter"
        else "intra_turn_only",
        "rot_effective_ratio": 0.60,
        "supports_native_compact": False,
        "uses_max_completion_tokens": False,
        "may_emit_inline_think_tags": True,
        "ensure_empty_reasoning_on_tool_call": False,
        "recommended_max_core_tools": 7,
        "default_cliff": None,
    }


def _pick(
    primary: CatalogSpecEntry | None,
    secondary: CatalogSpecEntry | None,
    attr: str,
    fallback: Any,
) -> Any:
    for entry in (primary, secondary):
        if entry is not None:
            val = getattr(entry, attr, None)
            if val is not None:
                return val
    return fallback


def resolve_runtime_profile(
    model: str,
    *,
    base_url: str = "",
    api_key: str = "",
    catalog: LiveModelCatalog | None = None,
) -> ModelRuntimeProfile:
    """Synthesize Dual-Layer Ruler (Data Ruler + Family Protocol Ruler) -> ModelRuntimeProfile."""
    cat = catalog or global_model_catalog
    provider = detect_provider_family(model, base_url=base_url, api_key=api_key)
    transport = _resolve_transport(provider, base_url)
    effective_base_url = base_url.strip() or DEFAULT_BASE_URLS.get(provider, "")
    bare = (model or "").strip().lower().rsplit("/", 1)[-1]

    local_reasoning, local_cap, local_vision, local_max_imgs, local_ctx = (
        _detect_local_reasoning_and_caps(provider, model)
    )
    family = _family_protocol_rules(provider, bare)
    primary, secondary = cat.lookup(provider, model)

    source: Literal["models.dev", "litellm", "bundled", "local"] = "local"
    if primary is not None and primary.source in ("models.dev", "litellm", "bundled"):
        source = primary.source  # type: ignore[assignment]

    max_input = int(_pick(primary, secondary, "max_input_tokens", local_ctx))
    max_output = int(_pick(primary, secondary, "max_output_tokens", 8_192))
    # LiteLLM often carries `_above_200k_tokens` even when models.dev is primary
    pricing_cliff = _pick(secondary, primary, "pricing_cliff_tokens", family["default_cliff"])
    in_cost = float(_pick(primary, secondary, "input_cost_per_million", 1.0))
    out_cost = float(_pick(primary, secondary, "output_cost_per_million", 3.0))
    above_cliff_in = _pick(secondary, primary, "above_cliff_input_cost_per_million", None)

    supports_caching = bool(
        _pick(
            primary,
            secondary,
            "supports_prompt_caching",
            family["cache_wire_mode"] != "none",
        )
    )
    cache_read_ratio = _pick(primary, secondary, "cache_read_ratio", None)
    cache_write_ratio = _pick(primary, secondary, "cache_write_ratio", None)
    supports_vision = bool(_pick(primary, secondary, "supports_vision", local_vision))
    thinking_cap: ThinkingCapability = _pick(
        primary, secondary, "thinking_capability", local_cap
    )
    is_reasoning = bool(
        _pick(primary, secondary, "reasoning", local_reasoning)
        or (thinking_cap.kind != "none" and thinking_cap.default_mode != "off")
    )
    display_name = str(_pick(primary, secondary, "display_name", model))

    return ModelRuntimeProfile(
        model=model,
        display_name=display_name,
        provider=provider,
        transport=transport,
        base_url=effective_base_url,
        catalog_source=source,
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        pricing_cliff_tokens=pricing_cliff,
        input_cost_per_million=in_cost,
        output_cost_per_million=out_cost,
        above_cliff_input_cost_per_million=above_cliff_in,
        supports_prompt_caching=supports_caching,
        cache_read_ratio=cache_read_ratio,
        cache_write_ratio=cache_write_ratio,
        supports_vision=supports_vision,
        max_images=local_max_imgs if supports_vision else 0,
        thinking_capability=thinking_cap,
        is_reasoning_model=is_reasoning,
        cache_wire_mode=family["cache_wire_mode"],
        reasoning_replay_policy=family["reasoning_replay_policy"],
        rot_effective_ratio=family["rot_effective_ratio"],
        supports_native_compact=family["supports_native_compact"],
        uses_max_completion_tokens=family["uses_max_completion_tokens"],
        default_temperature=None if is_reasoning else 0.3,
        may_emit_inline_think_tags=family["may_emit_inline_think_tags"],
        ensure_empty_reasoning_on_tool_call=family["ensure_empty_reasoning_on_tool_call"],
        recommended_max_core_tools=family["recommended_max_core_tools"],
    )


def build_thinking_extra_body(
    profile: ModelRuntimeProfile,
    thinking_mode: ThinkingMode,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(standard_kwargs, extra_body)` for OpenAI/Compat SDK calls without vendor `if` spam in loops."""
    if thinking_mode == "default" or profile.thinking_capability.kind == "none":
        return {}, {}

    std: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    prov = profile.provider
    cap = profile.thinking_capability

    if prov == "openrouter":
        if thinking_mode == "off":
            extra["reasoning"] = {"enabled": False} if cap.can_disable else {"effort": "low"}
        else:
            extra["reasoning"] = {"effort": thinking_mode}
        return std, extra

    if prov == "openai":
        if thinking_mode == "off":
            std["reasoning_effort"] = "none" if cap.can_disable else "low"
        else:
            std["reasoning_effort"] = "high" if thinking_mode == "max" else thinking_mode
        return std, extra

    if prov == "deepseek":
        if thinking_mode == "off":
            extra["thinking"] = {"type": "disabled"}
            if cap.kind == "levels":
                extra["reasoning_effort"] = "none"
        else:
            extra["thinking"] = {"type": "enabled"}
            if cap.kind == "levels":
                extra["reasoning_effort"] = "high" if thinking_mode == "medium" else thinking_mode
        return std, extra

    if prov == "qwen_dashscope":
        extra["enable_thinking"] = thinking_mode != "off"
        budgets = {"low": 2048, "medium": 8192, "high": 20000, "max": 32768}
        if thinking_mode in budgets:
            extra["thinking_budget"] = budgets[thinking_mode]
        return std, extra

    if prov == "zhipu_glm":
        extra["thinking"] = {"type": "disabled" if thinking_mode == "off" else "enabled"}
        return std, extra

    if prov == "xai_grok":
        std["reasoning_effort"] = "low" if thinking_mode == "off" else thinking_mode
        return std, extra

    return std, extra


def classify_upstream_400_fallback(
    *,
    status: int,
    err_text: str,
    has_tools_payload: bool,
    tool_choice: Literal["auto", "none"] | None = None,
    stream: bool = True,
    overrides: UpstreamOverrides | None = None,
    has_sent_temperature: bool = False,
    has_sent_reasoning_content: bool = False,
    has_sent_thinking_params: bool = False,
) -> Upstream400Action:
    """Deterministic HTTP 400/413 recovery classifier ported from MathField."""
    err = err_text or ""
    ov = overrides or UpstreamOverrides()

    if status in (400, 413) and re.search(
        r"context_length_exceeded|maximum context length|context window|too many tokens|"
        r"prompt is too long|input is too long|exceeds? (?:the )?(?:model(?:'s)? )?"
        r"(?:maximum )?(?:context|token)|request too large|token limit exceeded",
        err,
        flags=re.IGNORECASE,
    ):
        return "context_overflow"

    if status != 400:
        return "none"

    if re.search(
        r"image_url|multimodal|does not support image|image input|vision",
        err,
        flags=re.IGNORECASE,
    ):
        return "vision_unsupported"

    if has_sent_temperature and not ov.omit_temperature and re.search(
        r"temperature", err, flags=re.IGNORECASE
    ):
        return "omit_temperature"

    if has_sent_thinking_params and not ov.omit_thinking_params and re.search(
        r"reasoning_effort|enable_thinking|thinking_budget|thinking|reasoning\b",
        err,
        flags=re.IGNORECASE,
    ):
        return "omit_thinking_params"

    if has_sent_reasoning_content and not ov.omit_reasoning_content and re.search(
        r"reasoning_content|unknown\s+field|extra_forbidden|additional\s+properties",
        err,
        flags=re.IGNORECASE,
    ):
        return "omit_reasoning_content"

    if stream and not ov.disable_stream and re.search(r"stream", err, flags=re.IGNORECASE):
        return "disable_stream"

    if (
        has_tools_payload
        and tool_choice == "none"
        and re.search(r"tool_choice|none|tool", err, flags=re.IGNORECASE)
    ):
        return "flatten_tool_choice_none"

    if (
        has_tools_payload
        and tool_choice != "none"
        and re.search(r"tool|function|unsupported", err, flags=re.IGNORECASE)
    ):
        return "tools_unsupported"

    return "none"
