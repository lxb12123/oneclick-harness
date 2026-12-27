"""Base ModelAdapter interface and usage cost calculator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from ..types import (
    CachePlan,
    CanonicalMessage,
    ModelRuntimeProfile,
    ModelStepResponse,
    ThinkingMode,
    ToolSpec,
    UsageStats,
)

OnTokenCallback = Callable[[str], Any]
OnThinkingCallback = Callable[[str], Any]


def calculate_usage_cost(profile: ModelRuntimeProfile, usage: UsageStats) -> float:
    """Compute exact USD cost accounting for pricing cliffs and cache read/write multipliers."""
    in_price = profile.input_cost_per_million
    if (
        profile.pricing_cliff_tokens
        and profile.above_cliff_input_cost_per_million
        and usage.prompt_tokens > profile.pricing_cliff_tokens
    ):
        in_price = profile.above_cliff_input_cost_per_million

    read_mult = profile.cache_read_ratio if profile.cache_read_ratio is not None else 0.25
    write_mult = profile.cache_write_ratio if profile.cache_write_ratio is not None else 1.0

    uncached_in = max(0, usage.prompt_tokens - usage.cached_read_tokens - usage.cached_write_tokens)
    cost = (
        (uncached_in * in_price)
        + (usage.cached_read_tokens * in_price * read_mult)
        + (usage.cached_write_tokens * in_price * write_mult)
        + (usage.completion_tokens * profile.output_cost_per_million)
    ) / 1_000_000.0
    return round(cost, 8)


@runtime_checkable
class ModelAdapter(Protocol):
    @property
    def profile(self) -> ModelRuntimeProfile: ...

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
    ) -> ModelStepResponse: ...
