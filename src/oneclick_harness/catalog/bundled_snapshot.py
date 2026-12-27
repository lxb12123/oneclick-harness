"""Zero-latency bundled offline catalog snapshot for major flagship models.

Ensures 0ms cold start and full offline accuracy for pricing cliffs, prompt-cache
economics, context limits, vision support, and thinking tiers before async refresh
from `models.dev` + `BerriAI/litellm` completes.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types import ThinkingCapability


@dataclass(frozen=True)
class CatalogSpecEntry:
    source: str  # "models.dev" | "litellm" | "bundled"
    display_name: str | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    pricing_cliff_tokens: int | None = None
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    above_cliff_input_cost_per_million: float | None = None
    supports_prompt_caching: bool | None = None
    cache_read_ratio: float | None = None
    cache_write_ratio: float | None = None
    supports_vision: bool | None = None
    reasoning: bool | None = None
    thinking_capability: ThinkingCapability | None = None


_CLAUDE_LEVELS = ThinkingCapability(
    kind="levels", levels=("low", "medium", "high", "max"), can_disable=True, default_mode="medium"
)
_OPENAI_GPT5_LEVELS = ThinkingCapability(
    kind="levels", levels=("low", "medium", "high"), can_disable=True, default_mode="medium"
)
_OPENAI_O_LEVELS = ThinkingCapability(
    kind="levels", levels=("low", "medium", "high"), can_disable=False, default_mode="medium"
)
_GEMINI_PRO_LEVELS = ThinkingCapability(
    kind="levels", levels=("low", "medium", "high"), can_disable=False, default_mode="medium"
)
_GEMINI_FLASH_LEVELS = ThinkingCapability(
    kind="levels", levels=("low", "medium", "high"), can_disable=True, default_mode="medium"
)
_DEEPSEEK_V4_LEVELS = ThinkingCapability(
    kind="levels", levels=("low", "high", "max"), can_disable=True, default_mode="high"
)
_DEEPSEEK_TOGGLE = ThinkingCapability(kind="toggle", can_disable=True, default_mode="high")
_DEEPSEEK_CHAT_TOGGLE = ThinkingCapability(kind="toggle", can_disable=True, default_mode="off")
_QWEN_LEVELS = ThinkingCapability(
    kind="levels", levels=("low", "medium", "high"), can_disable=True, default_mode="medium"
)


BUNDLED_MODEL_SPECS: dict[str, CatalogSpecEntry] = {
    # ---------------- Anthropic Claude ----------------
    "claude-sonnet-4": CatalogSpecEntry(
        source="bundled",
        display_name="Claude Sonnet 4",
        max_input_tokens=200_000,
        max_output_tokens=64_000,
        pricing_cliff_tokens=200_000,
        input_cost_per_million=3.0,
        output_cost_per_million=15.0,
        above_cliff_input_cost_per_million=6.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.25,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_CLAUDE_LEVELS,
    ),
    "claude-sonnet-4-5": CatalogSpecEntry(
        source="bundled",
        display_name="Claude Sonnet 4.5",
        max_input_tokens=1_000_000,
        max_output_tokens=64_000,
        pricing_cliff_tokens=200_000,
        input_cost_per_million=3.0,
        output_cost_per_million=15.0,
        above_cliff_input_cost_per_million=6.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.25,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_CLAUDE_LEVELS,
    ),
    "claude-opus-4": CatalogSpecEntry(
        source="bundled",
        display_name="Claude Opus 4",
        max_input_tokens=200_000,
        max_output_tokens=32_000,
        pricing_cliff_tokens=200_000,
        input_cost_per_million=15.0,
        output_cost_per_million=75.0,
        above_cliff_input_cost_per_million=30.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.25,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_CLAUDE_LEVELS,
    ),
    "claude-haiku-4-5": CatalogSpecEntry(
        source="bundled",
        display_name="Claude Haiku 4.5",
        max_input_tokens=200_000,
        max_output_tokens=16_384,
        pricing_cliff_tokens=200_000,
        input_cost_per_million=1.0,
        output_cost_per_million=5.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.25,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_CLAUDE_LEVELS,
    ),
    # ---------------- OpenAI ----------------
    "gpt-5": CatalogSpecEntry(
        source="bundled",
        display_name="GPT-5",
        max_input_tokens=400_000,
        max_output_tokens=128_000,
        input_cost_per_million=1.25,
        output_cost_per_million=10.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_OPENAI_GPT5_LEVELS,
    ),
    "gpt-5-mini": CatalogSpecEntry(
        source="bundled",
        display_name="GPT-5 mini",
        max_input_tokens=400_000,
        max_output_tokens=128_000,
        input_cost_per_million=0.25,
        output_cost_per_million=2.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_OPENAI_GPT5_LEVELS,
    ),
    "gpt-4.1": CatalogSpecEntry(
        source="bundled",
        display_name="GPT-4.1",
        max_input_tokens=1_047_576,
        max_output_tokens=32_768,
        input_cost_per_million=2.0,
        output_cost_per_million=8.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.25,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=False,
    ),
    "gpt-4.1-mini": CatalogSpecEntry(
        source="bundled",
        display_name="GPT-4.1 mini",
        max_input_tokens=1_047_576,
        max_output_tokens=32_768,
        input_cost_per_million=0.40,
        output_cost_per_million=1.60,
        supports_prompt_caching=True,
        cache_read_ratio=0.25,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=False,
    ),
    "gpt-4o": CatalogSpecEntry(
        source="bundled",
        display_name="GPT-4o",
        max_input_tokens=128_000,
        max_output_tokens=16_384,
        input_cost_per_million=2.5,
        output_cost_per_million=10.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.50,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=False,
    ),
    "o3": CatalogSpecEntry(
        source="bundled",
        display_name="o3",
        max_input_tokens=200_000,
        max_output_tokens=100_000,
        input_cost_per_million=2.0,
        output_cost_per_million=8.0,
        supports_prompt_caching=True,
        cache_read_ratio=0.25,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_OPENAI_O_LEVELS,
    ),
    "o4-mini": CatalogSpecEntry(
        source="bundled",
        display_name="o4-mini",
        max_input_tokens=200_000,
        max_output_tokens=100_000,
        input_cost_per_million=1.10,
        output_cost_per_million=4.40,
        supports_prompt_caching=True,
        cache_read_ratio=0.25,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_OPENAI_O_LEVELS,
    ),
    # ---------------- Google Gemini ----------------
    "gemini-2.5-pro": CatalogSpecEntry(
        source="bundled",
        display_name="Gemini 2.5 Pro",
        max_input_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing_cliff_tokens=200_000,
        input_cost_per_million=1.25,
        output_cost_per_million=10.0,
        above_cliff_input_cost_per_million=2.50,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_GEMINI_PRO_LEVELS,
    ),
    "gemini-2.5-flash": CatalogSpecEntry(
        source="bundled",
        display_name="Gemini 2.5 Flash",
        max_input_tokens=1_048_576,
        max_output_tokens=65_536,
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
        supports_prompt_caching=True,
        cache_read_ratio=0.25,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_GEMINI_FLASH_LEVELS,
    ),
    # ---------------- DeepSeek ----------------
    "deepseek-chat": CatalogSpecEntry(
        source="bundled",
        display_name="DeepSeek Chat",
        max_input_tokens=128_000,
        max_output_tokens=8_192,
        input_cost_per_million=0.27,
        output_cost_per_million=1.10,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.0,
        supports_vision=False,
        reasoning=False,
        thinking_capability=_DEEPSEEK_CHAT_TOGGLE,
    ),
    "deepseek-reasoner": CatalogSpecEntry(
        source="bundled",
        display_name="DeepSeek Reasoner",
        max_input_tokens=128_000,
        max_output_tokens=64_000,
        input_cost_per_million=0.55,
        output_cost_per_million=2.19,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.0,
        supports_vision=False,
        reasoning=True,
        thinking_capability=_DEEPSEEK_TOGGLE,
    ),
    "deepseek-flash": CatalogSpecEntry(
        source="bundled",
        display_name="DeepSeek V4.1 Flash",
        max_input_tokens=1_048_576,
        max_output_tokens=65_536,
        input_cost_per_million=0.14,
        output_cost_per_million=0.55,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
        thinking_capability=_DEEPSEEK_V4_LEVELS,
    ),
    # ---------------- Qwen & Moonshot Kimi ----------------
    "qwen-max": CatalogSpecEntry(
        source="bundled",
        display_name="Qwen Max",
        max_input_tokens=131_072,
        max_output_tokens=8_192,
        input_cost_per_million=0.40,
        output_cost_per_million=1.20,
        supports_prompt_caching=True,
        cache_read_ratio=0.10,
        cache_write_ratio=1.25,
        supports_vision=False,
        reasoning=False,
    ),
    "qwen3-235b-a22b": CatalogSpecEntry(
        source="bundled",
        display_name="Qwen3 235B",
        max_input_tokens=131_072,
        max_output_tokens=32_768,
        input_cost_per_million=0.22,
        output_cost_per_million=0.88,
        supports_prompt_caching=True,
        cache_read_ratio=0.20,
        cache_write_ratio=1.25,
        supports_vision=False,
        reasoning=True,
        thinking_capability=_QWEN_LEVELS,
    ),
    "kimi-k2.5": CatalogSpecEntry(
        source="bundled",
        display_name="Kimi K2.5",
        max_input_tokens=262_144,
        max_output_tokens=32_768,
        input_cost_per_million=0.60,
        output_cost_per_million=2.50,
        supports_prompt_caching=True,
        cache_read_ratio=0.15,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
    ),
    "kimi-k3": CatalogSpecEntry(
        source="bundled",
        display_name="Kimi K3",
        max_input_tokens=1_048_576,
        max_output_tokens=65_536,
        input_cost_per_million=0.60,
        output_cost_per_million=2.50,
        supports_prompt_caching=True,
        cache_read_ratio=0.15,
        cache_write_ratio=1.0,
        supports_vision=True,
        reasoning=True,
    ),
}
