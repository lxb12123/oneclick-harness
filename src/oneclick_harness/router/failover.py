"""Multi-Key Round-Robin Pool, Circuit Breaker, Cheapest-First Failover & Soft-Cap Router.

Ported and generalized from MathField's production `hosted-router.ts`:
1. Multi-key round-robin per provider endpoint
2. Circuit breaker: 60s exponential backoff (up to 4x) on 429/5xx/timeout; 10m on 401/402/403
3. Cheapest-first failover chain sorted strictly by live Data Ruler `blended_cost_per_million`
4. Soft-cap economy routing (85% budget threshold routes cheapest healthy channel first)
5. Vision-safe fallback filtering (image turns never fall over to text-only models)
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..adapters.anthropic_adapter import AnthropicSDKAdapter
from ..adapters.base import ModelAdapter, OnThinkingCallback, OnTokenCallback
from ..adapters.gemini_adapter import GeminiSDKAdapter
from ..adapters.openai_adapter import OpenAISDKAdapter
from ..catalog.live_registry import LiveModelCatalog
from ..protocols.drivers import resolve_runtime_profile
from ..types import (
    CachePlan,
    CanonicalMessage,
    ModelRuntimeProfile,
    ModelStepResponse,
    ThinkingMode,
    ToolSpec,
)

TRANSIENT_COOLDOWN_SECONDS = 60.0
AUTH_OR_BILLING_COOLDOWN_SECONDS = 600.0


@dataclass
class KeyHealthEntry:
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    last_status: int | None = None


class KeyHealthRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, KeyHealthEntry] = {}
        self._rr_counters: dict[str, int] = {}

    def is_healthy(self, key_slot: str, now: float | None = None) -> bool:
        entry = self._entries.get(key_slot)
        if not entry:
            return True
        return entry.cooldown_until <= (now if now is not None else time.time())

    def get_cooldown_until(self, key_slot: str) -> float:
        entry = self._entries.get(key_slot)
        return entry.cooldown_until if entry else 0.0

    def mark_success(self, key_slot: str) -> None:
        self._entries.pop(key_slot, None)

    def mark_failure(
        self, key_slot: str, status: int | None, now: float | None = None
    ) -> None:
        ts = now if now is not None else time.time()
        prev = self._entries.get(key_slot)
        failures = (prev.consecutive_failures if prev else 0) + 1
        is_auth_billing = status in (401, 402, 403)
        base = AUTH_OR_BILLING_COOLDOWN_SECONDS if is_auth_billing else TRANSIENT_COOLDOWN_SECONDS
        multiplier = min(4, 2 ** (failures - 1))
        self._entries[key_slot] = KeyHealthEntry(
            cooldown_until=ts + base * multiplier,
            consecutive_failures=failures,
            last_status=status,
        )

    def next_round_robin_offset(self, pool_id: str, pool_size: int) -> int:
        if pool_size <= 1:
            return 0
        cur = self._rr_counters.get(pool_id, 0)
        self._rr_counters[pool_id] = (cur + 1) % pool_size
        return cur % pool_size

    def clear(self) -> None:
        self._entries.clear()
        self._rr_counters.clear()


global_key_health = KeyHealthRegistry()


def is_failover_worthy_error(
    *,
    status_code: int | None = None,
    error_code: str | None = None,
    error: str | None = None,
) -> bool:
    code = (error_code or "").upper()
    if code in (
        "VISION_UNSUPPORTED",
        "CONTEXT_OVERFLOW",
        "CONCURRENCY_LIMIT",
        "RATE_LIMITED",
        "BUDGET_EXCEEDED",
    ):
        return False
    if code in ("TIMEOUT", "NETWORK_ERROR"):
        return True
    if status_code in (401, 402, 403, 408, 429) or (status_code is not None and status_code >= 500):
        return True
    msg = (error or "").lower()
    return bool(
        re.search(
            r"rate.?limit|too many requests|insufficient|balance|quota|overloaded|"
            r"bad gateway|service unavailable|timed? ?out|connection|502|503|504|429",
            msg,
        )
    )


@dataclass
class RouteEndpoint:
    """Single configured model target with one or more API keys (or a custom adapter)."""

    model: str
    api_keys: list[str] = field(default_factory=list)
    base_url: str = ""
    profile: ModelRuntimeProfile | None = None
    adapter_override: ModelAdapter | None = None

    def resolved_profile(self, catalog: LiveModelCatalog | None = None) -> ModelRuntimeProfile:
        if self.profile is not None:
            return self.profile
        first_key = self.api_keys[0] if self.api_keys else ""
        self.profile = resolve_runtime_profile(
            self.model,
            base_url=self.base_url,
            api_key=first_key,
            catalog=catalog,
        )
        return self.profile


@dataclass
class PlannedCandidate:
    endpoint: RouteEndpoint
    profile: ModelRuntimeProfile
    api_key: str
    key_slot: str
    is_primary: bool
    is_fallback: bool
    is_economy_degraded: bool


def resolve_env_api_key(model: str, base_url: str = "") -> str:
    """Zero-config fallback to standard provider environment variables."""
    prof = resolve_runtime_profile(model, base_url=base_url)
    env_map = {
        "anthropic": ("ANTHROPIC_API_KEY",),
        "openai": ("OPENAI_API_KEY",),
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "deepseek": ("DEEPSEEK_API_KEY",),
        "openrouter": ("OPENROUTER_API_KEY",),
        "qwen_dashscope": ("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
        "moonshot_kimi": ("MOONSHOT_API_KEY", "KIMI_API_KEY"),
        "zhipu_glm": ("ZHIPU_API_KEY", "GLM_API_KEY"),
        "xai_grok": ("XAI_API_KEY",),
        "ollama_local": ("OLLAMA_API_KEY",),
    }
    for var in env_map.get(prof.provider, ("OPENAI_API_KEY",)):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return ""


def build_adapter_for_candidate(candidate: PlannedCandidate) -> ModelAdapter:
    if candidate.endpoint.adapter_override is not None:
        return candidate.endpoint.adapter_override
    prof = candidate.profile
    if prof.transport == "anthropic":
        return AnthropicSDKAdapter(
            prof, api_key=candidate.api_key, base_url=candidate.endpoint.base_url or None
        )
    if prof.transport == "gemini":
        return GeminiSDKAdapter(prof, api_key=candidate.api_key)
    return OpenAISDKAdapter(
        prof, api_key=candidate.api_key, base_url=candidate.endpoint.base_url or prof.base_url
    )


class FailoverRouter:
    """Plans & executes cheapest-first failover across multi-key pools and heterogeneous providers."""

    def __init__(
        self,
        primary: RouteEndpoint,
        fallbacks: Sequence[RouteEndpoint] = (),
        *,
        health: KeyHealthRegistry | None = None,
        catalog: LiveModelCatalog | None = None,
        max_attempts: int = 5,
    ) -> None:
        self._primary = primary
        self._fallbacks = list(fallbacks)
        self._health = health or global_key_health
        self._catalog = catalog
        self._max_attempts = max(1, min(10, max_attempts))

    @property
    def primary_profile(self) -> ModelRuntimeProfile:
        return self._primary.resolved_profile(self._catalog)

    def pick_economy_endpoint(self, requires_vision: bool = False) -> RouteEndpoint:
        """Select cheapest configured healthy endpoint (used for economy Subagent exploration)."""
        all_eps = [self._primary, *self._fallbacks]
        eligible = [
            ep
            for ep in all_eps
            if not requires_vision or ep.resolved_profile(self._catalog).supports_vision
        ]
        if not eligible:
            return self._primary
        eligible.sort(
            key=lambda ep: (
                ep.resolved_profile(self._catalog).blended_cost_per_million,
                ep.model,
            )
        )
        return eligible[0]

    def plan_candidates(
        self,
        *,
        soft_cap_degrade: bool = False,
        requires_vision: bool = False,
        now: float | None = None,
    ) -> list[PlannedCandidate]:
        ts = now if now is not None else time.time()
        all_eps = [self._primary, *self._fallbacks]

        def expand(
            ep: RouteEndpoint,
            *,
            is_primary: bool,
            is_fallback: bool,
            is_economy: bool,
            max_keys: int,
        ) -> list[PlannedCandidate]:
            prof = ep.resolved_profile(self._catalog)
            keys = ep.api_keys or ([""] if ep.adapter_override or prof.provider == "ollama_local" else [])
            if not keys:
                env_k = resolve_env_api_key(ep.model, ep.base_url)
                if env_k:
                    keys = [env_k]
            if not keys:
                return []

            pool_id = f"{prof.provider}:{ep.model}"
            offset = self._health.next_round_robin_offset(pool_id, len(keys))
            rotated = [
                (keys[(offset + i) % len(keys)], f"{pool_id}:k{(offset + i) % len(keys)}")
                for i in range(len(keys))
            ]
            rotated.sort(
                key=lambda pair: (
                    0 if self._health.is_healthy(pair[1], ts) else 1,
                    self._health.get_cooldown_until(pair[1]),
                )
            )
            healthy = [p for p in rotated if self._health.is_healthy(p[1], ts)]
            chosen = (healthy if healthy else rotated)[:max_keys]
            return [
                PlannedCandidate(
                    endpoint=ep,
                    profile=prof,
                    api_key=k,
                    key_slot=slot,
                    is_primary=is_primary and idx == 0,
                    is_fallback=is_fallback or idx > 0,
                    is_economy_degraded=is_economy,
                )
                for idx, (k, slot) in enumerate(chosen)
            ]

        def sort_cheapest(ep: RouteEndpoint) -> tuple[int, float, str]:
            prof = ep.resolved_profile(self._catalog)
            keys = ep.api_keys or [""]
            pool_id = f"{prof.provider}:{ep.model}"
            any_healthy = any(
                self._health.is_healthy(f"{pool_id}:k{i}", ts) for i in range(len(keys))
            )
            return (0 if any_healthy else 1, prof.blended_cost_per_million, ep.model)

        plan: list[PlannedCandidate] = []
        if soft_cap_degrade:
            ordered = sorted(
                [
                    ep
                    for ep in all_eps
                    if not requires_vision or ep.resolved_profile(self._catalog).supports_vision
                ],
                key=sort_cheapest,
            )
            for ep in ordered:
                same = ep is self._primary
                for c in expand(
                    ep, is_primary=same, is_fallback=not same, is_economy=not same, max_keys=1
                ):
                    if len(plan) < self._max_attempts:
                        plan.append(c)
            return plan

        # Normal mode: primary (up to 2 keys in pool), then fallbacks STRICTLY cheapest -> pricier
        for c in expand(
            self._primary, is_primary=True, is_fallback=False, is_economy=False, max_keys=2
        ):
            if len(plan) < self._max_attempts:
                plan.append(c)

        fb_ordered = sorted(
            [
                ep
                for ep in self._fallbacks
                if not requires_vision or ep.resolved_profile(self._catalog).supports_vision
            ],
            key=sort_cheapest,
        )
        for ep in fb_ordered:
            if len(plan) >= self._max_attempts:
                break
            for c in expand(ep, is_primary=False, is_fallback=True, is_economy=False, max_keys=1):
                if len(plan) < self._max_attempts:
                    plan.append(c)
        return plan

    async def complete(
        self,
        *,
        messages: Sequence[CanonicalMessage],
        tools: Sequence[ToolSpec] = (),
        tool_choice: Literal["auto", "none"] = "auto",
        stream: bool = True,
        thinking_mode: ThinkingMode = "default",
        cache_plan_builder: Any = None,
        soft_cap_degrade: bool = False,
        requires_vision: bool = False,
        on_token: OnTokenCallback | None = None,
        on_thinking: OnThinkingCallback | None = None,
        on_failover: Any = None,
    ) -> tuple[ModelStepResponse, ModelRuntimeProfile]:
        candidates = self.plan_candidates(
            soft_cap_degrade=soft_cap_degrade, requires_vision=requires_vision
        )
        if not candidates:
            return (
                ModelStepResponse(
                    ok=False,
                    error="No API key or model endpoint configured",
                    error_code="NO_CREDENTIALS",
                ),
                self.primary_profile,
            )

        last_resp: ModelStepResponse | None = None
        last_prof = candidates[0].profile

        for idx, cand in enumerate(candidates):
            last_prof = cand.profile
            if idx > 0 and on_failover:
                on_failover(
                    {
                        "from_model": candidates[idx - 1].profile.model,
                        "to_model": cand.profile.model,
                        "to_provider": cand.profile.provider,
                        "blended_cost_per_million": cand.profile.blended_cost_per_million,
                        "reason": last_resp.error if last_resp else "failover",
                    }
                )

            adapter = build_adapter_for_candidate(cand)
            c_plan: CachePlan | None = (
                cache_plan_builder(cand.profile) if callable(cache_plan_builder) else None
            )
            resp = await adapter.complete(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                stream=stream,
                thinking_mode=thinking_mode,
                cache_plan=c_plan,
                on_token=on_token,
                on_thinking=on_thinking,
            )
            if resp.ok:
                self._health.mark_success(cand.key_slot)
                return resp, cand.profile

            last_resp = resp
            if is_failover_worthy_error(
                status_code=resp.status_code, error_code=resp.error_code, error=resp.error
            ):
                self._health.mark_failure(cand.key_slot, resp.status_code)
                continue
            return resp, cand.profile

        return (
            last_resp
            or ModelStepResponse(ok=False, error="All model candidates failed", error_code="FAILED"),
            last_prof,
        )
