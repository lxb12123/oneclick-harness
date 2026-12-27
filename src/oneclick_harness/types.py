"""Canonical Intermediate Representation (IR) & Core Models for OneClick Harness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ProviderFamily = Literal[
    "openai",
    "anthropic",
    "gemini",
    "deepseek",
    "openrouter",
    "qwen_dashscope",
    "moonshot_kimi",
    "zhipu_glm",
    "xai_grok",
    "ollama_local",
    "generic_openai",
]

TransportKind = Literal["openai", "anthropic", "gemini", "openai_compat"]

ThinkingLevel = Literal["low", "medium", "high", "max"]
ThinkingMode = Literal["default", "off", "low", "medium", "high", "max"]
ThinkingControlKind = Literal["none", "toggle", "levels"]

CacheWireMode = Literal[
    "anthropic_breakpoints",
    "openai_keyed_ttl",
    "gemini_implicit_or_resource",
    "qwen_dual",
    "auto_prefix_disk",
    "none",
]

ReasoningReplayPolicy = Literal[
    "intra_turn_only",
    "verbatim_multi_turn",
    "opaque_signature",
    "strip_all",
]

CompactionMode = Literal["harness_rolling", "native_server", "auto"]
ToolConcurrency = Literal["serial", "parallel"]
StopReason = Literal["completed", "interrupt", "max_steps", "budget_exceeded", "error"]


class ThinkingCapability(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: ThinkingControlKind = "none"
    levels: tuple[ThinkingLevel, ...] = ()
    can_disable: bool = False
    default_mode: ThinkingMode = "off"


class ModelRuntimeProfile(BaseModel):
    """Synthesized result of Layer 1 (Live Data Ruler) + Layer 2 (Family Protocol Ruler)."""

    model_config = ConfigDict(frozen=True)

    model: str
    display_name: str
    provider: ProviderFamily
    transport: TransportKind
    base_url: str = ""

    # Layer 1 — Data Ruler (models.dev -> LiteLLM -> bundled -> local)
    catalog_source: Literal["models.dev", "litellm", "bundled", "local"] = "local"
    max_input_tokens: int = 128_000
    max_output_tokens: int = 8_192
    pricing_cliff_tokens: int | None = None
    input_cost_per_million: float = 1.0
    output_cost_per_million: float = 3.0
    above_cliff_input_cost_per_million: float | None = None
    supports_prompt_caching: bool = False
    cache_read_ratio: float | None = None
    cache_write_ratio: float | None = None
    supports_vision: bool = False
    max_images: int = 0
    thinking_capability: ThinkingCapability = Field(default_factory=ThinkingCapability)
    is_reasoning_model: bool = False

    # Layer 2 — Family Protocol Ruler
    cache_wire_mode: CacheWireMode = "none"
    reasoning_replay_policy: ReasoningReplayPolicy = "strip_all"
    rot_effective_ratio: float = 0.65
    supports_native_compact: bool = False
    uses_max_completion_tokens: bool = False
    default_temperature: float | None = 0.3
    may_emit_inline_think_tags: bool = True
    ensure_empty_reasoning_on_tool_call: bool = False
    recommended_max_core_tools: int = 7

    @property
    def blended_cost_per_million(self) -> float:
        """Weighted 75% input / 25% output cost estimate for cheapest-first routing."""
        return round(self.input_cost_per_million * 0.75 + self.output_cost_per_million * 0.25, 6)

    @property
    def effective_working_window(self) -> int:
        """Sweet-spot working window respecting both pricing cliff and context rot curve."""
        rot_cap = int(self.max_input_tokens * self.rot_effective_ratio)
        if self.pricing_cliff_tokens and self.pricing_cliff_tokens > 0:
            cliff_cap = int(self.pricing_cliff_tokens * 0.90)
            return max(8_000, min(rot_cap, cliff_cap, self.max_input_tokens))
        return max(8_000, min(rot_cap, 400_000, self.max_input_tokens))


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    type: Literal["image"] = "image"
    url: str | None = None
    base64_data: str | None = None
    media_type: str = "image/png"
    detail: Literal["auto", "low", "high"] = "auto"


ContentPart = TextPart | ImagePart


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = "{}"
    extra_content: Any = None  # e.g. Gemini thought_signature


class CanonicalMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[ContentPart] | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    # Vendor-normalized reasoning metadata (isolated & sanitized per target provider)
    reasoning_content: str | None = None
    reasoning_signature: str | None = None  # Anthropic thinking signature
    reasoning_details: Any = None  # OpenRouter opaque reasoning_details
    source_provider: ProviderFamily | None = None

    # Deterministic stub used during High-Water-Mark pruning (never mangles JSON)
    pruned_stub: str | None = None
    artifact_id: str | None = None


class ToolSpec(BaseModel):
    """Canonical schema for both local Python tools and deferred MCP tools."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    concurrency: ToolConcurrency = "serial"
    approval_required: bool = False
    deferred: bool = False
    max_inline_tokens: int = 1_500
    timeout_seconds: float = 60.0
    source: Literal["local", "mcp", "builtin", "subagent"] = "local"
    server_name: str | None = None
    tags: list[str] = Field(default_factory=list)


class ToolExecutionResult(BaseModel):
    call_id: str
    tool_name: str
    status: Literal["ok", "error", "guided", "rejected"] = "ok"
    content: str
    pruned_stub: str | None = None
    artifact_id: str | None = None
    elapsed_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class CachePlan(BaseModel):
    """Per-request caching directive computed from ModelRuntimeProfile + Context state."""

    enable_static_prefix_cache: bool = False
    enable_sliding_tail_cache: bool = False
    prompt_cache_key: str | None = None
    prompt_cache_ttl: str | None = None
    gemini_cached_content_name: str | None = None
    last_non_deferred_tool_index: int | None = None


class UsageStats(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_read_tokens: int = 0
    cached_write_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def add(self, other: UsageStats) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_read_tokens += other.cached_read_tokens
        self.cached_write_tokens += other.cached_write_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.estimated_cost_usd = round(
            self.estimated_cost_usd + other.estimated_cost_usd, 8
        )


class UpstreamOverrides(BaseModel):
    omit_temperature: bool = False
    omit_reasoning_content: bool = False
    omit_thinking_params: bool = False
    disable_stream: bool = False


class ModelStepResponse(BaseModel):
    ok: bool = True
    message: CanonicalMessage | None = None
    usage: UsageStats = Field(default_factory=UsageStats)
    captured_markup: str = ""
    captured_thinking: str = ""
    streamed_tokens: int = 0
    status_code: int | None = None
    error: str | None = None
    error_code: str | None = None
    context_overflow: bool = False
    tools_unsupported: bool = False
    model_used: str = ""
    provider_used: str = ""


class SessionFact(BaseModel):
    key: str
    text: str
    updated_at_turn: int = 1


class CompactedSummary(BaseModel):
    covered_up_to_turn: int
    summary: str


class TurnRecord(BaseModel):
    turn_index: int
    user_prompt: str
    assistant_reply: str
    headline: str = ""
    tool_summaries: list[str] = Field(default_factory=list)


class InterruptRequest(BaseModel):
    interrupt_id: str
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str
    payload: dict[str, Any] = Field(default_factory=dict)
    call_path: list[str] = Field(default_factory=list)


class StreamEvent(BaseModel):
    type: Literal[
        "stage",
        "token",
        "token_reset",
        "thinking",
        "tool_start",
        "tool_result",
        "steering",
        "failover",
        "compaction",
        "interrupt",
        "done",
        "error",
    ]
    step: int | None = None
    delta: str | None = None
    message: str | None = None
    call_id: str | None = None
    tool_name: str | None = None
    status: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class RunResult(BaseModel):
    text: str = ""
    stop_reason: StopReason = "completed"
    session_id: str
    checkpoint_id: str | None = None
    steps_executed: int = 0
    usage: UsageStats = Field(default_factory=UsageStats)
    tool_results: list[ToolExecutionResult] = Field(default_factory=list)
    interrupts: list[InterruptRequest] = Field(default_factory=list)
    model_used: str = ""
    provider_used: str = ""
    structured_output: Any = None
    error: str | None = None

    @property
    def interrupted(self) -> bool:
        return self.stop_reason == "interrupt" and len(self.interrupts) > 0
