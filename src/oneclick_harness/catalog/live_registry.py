"""Layer 1 — Live Data Ruler (`models.dev` -> `BerriAI/litellm` -> Bundled Snapshot).

Zero-hardcoding live spec & economics resolver:
- Automatically detects `pricing_cliff_tokens` from LiteLLM `*_above_200k_tokens` / `*_above_100k_tokens`
  and `models.dev` tiered pricing fields whenever tiered cost exceeds base cost.
- Automatically computes `cache_read_ratio` & `cache_write_ratio` so the Context Engine knows
  whether explicit cache breakpoints pay off or incur a 25% write surcharge on short chats.
- Uses local disk cache (`~/.cache/oneclick-harness/catalog.json`, 6h TTL) + bundled snapshot
  so imports and first calls NEVER block on network latency and work 100% offline.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from ..types import ProviderFamily, ThinkingCapability, ThinkingLevel
from .bundled_snapshot import BUNDLED_MODEL_SPECS, CatalogSpecEntry

MODELS_DEV_CATALOG_URL = "https://models.dev/api.json"
LITELLM_CATALOG_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)

CATALOG_TTL_SECONDS = 6 * 3600
FETCH_TIMEOUT_SECONDS = 3.0

_CANONICAL_PROVIDER_PRIORITY: tuple[str, ...] = (
    "deepseek",
    "openai",
    "anthropic",
    "google",
    "xai",
    "zhipuai",
    "moonshotai",
    "alibaba",
    "dashscope",
    "openrouter",
)

_PROVIDER_TO_MODELS_DEV: dict[ProviderFamily, tuple[str, ...]] = {
    "deepseek": ("deepseek",),
    "openai": ("openai",),
    "gemini": ("google", "google-vertex"),
    "anthropic": ("anthropic",),
    "openrouter": ("openrouter",),
    "qwen_dashscope": ("alibaba", "alibaba-cn", "dashscope", "qwen"),
    "moonshot_kimi": ("moonshotai", "moonshotai-cn", "moonshot"),
    "zhipu_glm": ("zhipuai", "zhipu", "zai"),
    "xai_grok": ("xai",),
    "ollama_local": ("ollama",),
    "generic_openai": (),
}

_PROVIDER_TO_LITELLM: dict[ProviderFamily, tuple[str, ...]] = {
    "deepseek": ("deepseek",),
    "openai": ("openai",),
    "gemini": ("gemini", "vertex_ai"),
    "anthropic": ("anthropic",),
    "openrouter": ("openrouter",),
    "qwen_dashscope": ("dashscope", "qwen"),
    "moonshot_kimi": ("moonshot",),
    "zhipu_glm": ("zai", "zhipu"),
    "xai_grok": ("xai",),
    "ollama_local": ("ollama",),
    "generic_openai": (),
}

_ABOVE_K_COST_RE = re.compile(r"^input_cost_per_token_above_(\d+)k_tokens$", re.IGNORECASE)


def _positive_float(val: Any) -> float | None:
    try:
        n = float(val)
    except (TypeError, ValueError):
        return None
    if n > 0 and n == n:  # not NaN
        return n
    return None


def _positive_int(val: Any, min_val: int = 1, max_val: int = 20_000_000) -> int | None:
    try:
        n = int(round(float(val)))
    except (TypeError, ValueError):
        return None
    if min_val <= n <= max_val:
        return n
    return None


def parse_models_dev_thinking(
    reasoning: Any, reasoning_options: Any
) -> ThinkingCapability | None:
    if reasoning is False:
        return ThinkingCapability(kind="none", can_disable=False, default_mode="off")

    options = reasoning_options if isinstance(reasoning_options, list) else []
    has_toggle = False
    can_disable = False
    level_set: set[ThinkingLevel] = set()

    for item in options:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "toggle":
            has_toggle = True
        elif item.get("type") == "effort" and isinstance(item.get("values"), list):
            for raw_val in item["values"]:
                if not isinstance(raw_val, str):
                    continue
                v = raw_val.strip().lower()
                if v in ("none", "off", "disabled"):
                    can_disable = True
                elif v in ("minimal", "low"):
                    level_set.add("low")
                elif v == "medium":
                    level_set.add("medium")
                elif v == "high":
                    level_set.add("high")
                elif v in ("xhigh", "max"):
                    level_set.add("max")

    ordered: tuple[ThinkingLevel, ...] = tuple(
        lvl for lvl in ("low", "medium", "high", "max") if lvl in level_set
    )
    if ordered:
        default_mode: ThinkingLevel = (
            "medium" if "medium" in ordered else ("high" if "high" in ordered else ordered[0])
        )
        return ThinkingCapability(
            kind="levels",
            levels=ordered,
            can_disable=has_toggle or can_disable,
            default_mode=default_mode,
        )
    if has_toggle and reasoning is True:
        return ThinkingCapability(kind="toggle", can_disable=True, default_mode="high")
    return None


def parse_models_dev_catalog(
    raw: Any,
) -> tuple[dict[str, CatalogSpecEntry], dict[str, CatalogSpecEntry]]:
    """Parse `https://models.dev/api.json` into provider-scoped and bare-model lookups."""
    by_provider_model: dict[str, CatalogSpecEntry] = {}
    by_bare_model: dict[str, CatalogSpecEntry] = {}
    bare_priority: dict[str, int] = {}

    if not isinstance(raw, dict):
        return by_provider_model, by_bare_model

    for raw_provider_id, provider_val in raw.items():
        if not isinstance(provider_val, dict):
            continue
        provider_id = str(raw_provider_id).strip().lower()
        models_obj = provider_val.get("models")
        if not isinstance(models_obj, dict):
            continue
        rank = (
            _CANONICAL_PROVIDER_PRIORITY.index(provider_id)
            if provider_id in _CANONICAL_PROVIDER_PRIORITY
            else 1000
        )

        for raw_key, model_val in models_obj.items():
            if not isinstance(model_val, dict):
                continue
            model_id = str(model_val.get("id") or raw_key).strip().lower()
            if not model_id:
                continue

            modalities = model_val.get("modalities")
            supports_vision: bool | None = None
            if isinstance(modalities, dict) and isinstance(modalities.get("input"), list):
                supports_vision = any(
                    str(x).lower() == "image" for x in modalities["input"]
                )

            raw_limit = model_val.get("limit")
            limit: dict[str, Any] = raw_limit if isinstance(raw_limit, dict) else {}
            max_input = _positive_int(
                limit.get("input") or limit.get("context"), min_val=4_096
            )
            max_output = _positive_int(limit.get("output"), min_val=256)

            raw_cost = model_val.get("cost")
            cost: dict[str, Any] = raw_cost if isinstance(raw_cost, dict) else {}
            in_cost = _positive_float(cost.get("input"))
            out_cost = _positive_float(cost.get("output"))
            cache_read = _positive_float(cost.get("cache_read"))
            cache_write = _positive_float(cost.get("cache_write"))

            cache_read_ratio = (
                round(cache_read / in_cost, 4) if (cache_read and in_cost) else None
            )
            cache_write_ratio = (
                round(cache_write / in_cost, 4) if (cache_write and in_cost) else None
            )
            supports_caching = True if (cache_read is not None) else None

            pricing_cliff: int | None = None
            above_cliff_in: float | None = None
            over_200k = cost.get("context_over_200k")
            if isinstance(over_200k, dict):
                over_in = _positive_float(over_200k.get("input"))
                if over_in and (in_cost is None or over_in > in_cost):
                    pricing_cliff = 200_000
                    above_cliff_in = over_in

            raw_name = model_val.get("name")
            display_name = (
                " ".join(str(raw_name).split())[:48]
                if isinstance(raw_name, str) and raw_name.strip()
                else None
            )

            entry = CatalogSpecEntry(
                source="models.dev",
                display_name=display_name,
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
                reasoning=(
                    model_val.get("reasoning")
                    if isinstance(model_val.get("reasoning"), bool)
                    else None
                ),
                thinking_capability=parse_models_dev_thinking(
                    model_val.get("reasoning"), model_val.get("reasoning_options")
                ),
            )
            by_provider_model[f"{provider_id}::{model_id}"] = entry
            bare = model_id.rsplit("/", 1)[-1]
            if bare not in bare_priority or rank < bare_priority[bare]:
                bare_priority[bare] = rank
                by_bare_model[bare] = entry

    return by_provider_model, by_bare_model


def parse_litellm_catalog(raw: Any) -> dict[str, CatalogSpecEntry]:
    """Parse BerriAI/litellm JSON — automatically extracting pricing cliffs & cache ratios."""
    index: dict[str, CatalogSpecEntry] = {}
    if not isinstance(raw, dict):
        return index

    for raw_key, val in raw.items():
        if raw_key == "sample_spec" or not isinstance(val, dict):
            continue

        max_input = _positive_int(
            val.get("max_input_tokens") or val.get("max_tokens"), min_val=4_096
        )
        max_output = _positive_int(
            val.get("max_output_tokens") or val.get("max_tokens"), min_val=256
        )

        in_per_tok = _positive_float(val.get("input_cost_per_token"))
        out_per_tok = _positive_float(val.get("output_cost_per_token"))
        in_per_m = round(in_per_tok * 1_000_000, 6) if in_per_tok else None
        out_per_m = round(out_per_tok * 1_000_000, 6) if out_per_tok else None

        # Auto-scan ANY `input_cost_per_token_above_<N>k_tokens` tiered pricing cliff!
        pricing_cliff: int | None = None
        above_cliff_in_m: float | None = None
        for k, v in val.items():
            m = _ABOVE_K_COST_RE.match(k)
            if not m:
                continue
            tiered_tok = _positive_float(v)
            if tiered_tok is None:
                continue
            if in_per_tok is None or tiered_tok > in_per_tok * 1.05:
                cliff_tokens = int(m.group(1)) * 1_000
                if pricing_cliff is None or cliff_tokens < pricing_cliff:
                    pricing_cliff = cliff_tokens
                    above_cliff_in_m = round(tiered_tok * 1_000_000, 6)

        cache_read_tok = _positive_float(val.get("cache_read_input_token_cost"))
        cache_write_tok = _positive_float(val.get("cache_creation_input_token_cost"))
        cache_read_ratio = (
            round(cache_read_tok / in_per_tok, 4) if (cache_read_tok and in_per_tok) else None
        )
        cache_write_ratio = (
            round(cache_write_tok / in_per_tok, 4) if (cache_write_tok and in_per_tok) else None
        )

        supports_caching = (
            val.get("supports_prompt_caching")
            if isinstance(val.get("supports_prompt_caching"), bool)
            else (True if cache_read_tok is not None else None)
        )

        supports_vision: bool | None = None
        if isinstance(val.get("supports_vision"), bool):
            supports_vision = val["supports_vision"]
        elif isinstance(val.get("supported_modalities"), list):
            supports_vision = any(
                str(x).lower() == "image" for x in val["supported_modalities"]
            )

        reasoning = (
            val.get("supports_reasoning")
            if isinstance(val.get("supports_reasoning"), bool)
            else None
        )

        if all(
            x is None
            for x in (
                max_input,
                in_per_m,
                pricing_cliff,
                supports_caching,
                supports_vision,
                reasoning,
            )
        ):
            continue

        index[str(raw_key).strip().lower()] = CatalogSpecEntry(
            source="litellm",
            max_input_tokens=max_input,
            max_output_tokens=max_output,
            pricing_cliff_tokens=pricing_cliff,
            input_cost_per_million=in_per_m,
            output_cost_per_million=out_per_m,
            above_cliff_input_cost_per_million=above_cliff_in_m,
            supports_prompt_caching=supports_caching,
            cache_read_ratio=cache_read_ratio,
            cache_write_ratio=cache_write_ratio,
            supports_vision=supports_vision,
            reasoning=reasoning,
        )

    return index


class LiveModelCatalog:
    """Thread/async-safe 3-tier Data Ruler with disk cache + 0ms bundled offline fallback."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        default_dir = Path(
            os.environ.get("ONECLICK_HARNESS_CACHE_DIR")
            or Path.home() / ".cache" / "oneclick-harness"
        )
        self._cache_dir = Path(cache_dir) if cache_dir else default_dir
        self._models_dev_by_pm: dict[str, CatalogSpecEntry] = {}
        self._models_dev_by_bare: dict[str, CatalogSpecEntry] = {}
        self._litellm_index: dict[str, CatalogSpecEntry] = {}
        self._expires_at: float = 0.0
        self._refresh_lock = asyncio.Lock()
        self._load_disk_cache_silently()

    def _disk_path(self) -> Path:
        return self._cache_dir / "catalog_v1.json"

    def _load_disk_cache_silently(self) -> None:
        path = self._disk_path()
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            ts = float(raw.get("fetched_at", 0))
            if ts > 0:
                self._expires_at = ts + CATALOG_TTL_SECONDS
            if isinstance(raw.get("models_dev"), dict):
                self._models_dev_by_pm, self._models_dev_by_bare = parse_models_dev_catalog(
                    raw["models_dev"]
                )
            if isinstance(raw.get("litellm"), dict):
                self._litellm_index = parse_litellm_catalog(raw["litellm"])
        except Exception:
            return

    def inject_catalog_data(
        self,
        *,
        models_dev_raw: dict[str, Any] | None = None,
        litellm_raw: dict[str, Any] | None = None,
    ) -> None:
        """Directly seed catalog indices (useful for tests or air-gapped enterprise snapshots)."""
        if models_dev_raw is not None:
            self._models_dev_by_pm, self._models_dev_by_bare = parse_models_dev_catalog(
                models_dev_raw
            )
        if litellm_raw is not None:
            self._litellm_index = parse_litellm_catalog(litellm_raw)
        self._expires_at = time.time() + CATALOG_TTL_SECONDS

    async def refresh(self, force: bool = False) -> bool:
        """Async refresh from models.dev + BerriAI/litellm. Never raises; degrades silently offline."""
        if not force and time.time() < self._expires_at and (
            self._models_dev_by_bare or self._litellm_index
        ):
            return True

        async with self._refresh_lock:
            if not force and time.time() < self._expires_at and (
                self._models_dev_by_bare or self._litellm_index
            ):
                return True

            md_raw: dict[str, Any] | None = None
            lt_raw: dict[str, Any] | None = None
            async with httpx.AsyncClient(timeout=FETCH_TIMEOUT_SECONDS) as client:
                md_task = self._fetch_json(client, MODELS_DEV_CATALOG_URL)
                lt_task = self._fetch_json(client, LITELLM_CATALOG_URL)
                md_res, lt_res = await asyncio.gather(md_task, lt_task)
                if isinstance(md_res, dict):
                    md_raw = md_res
                if isinstance(lt_res, dict):
                    lt_raw = lt_res

            updated = False
            if md_raw:
                pm, bare = parse_models_dev_catalog(md_raw)
                if bare:
                    self._models_dev_by_pm = pm
                    self._models_dev_by_bare = bare
                    updated = True
            if lt_raw:
                lt_idx = parse_litellm_catalog(lt_raw)
                if lt_idx:
                    self._litellm_index = lt_idx
                    updated = True

            if updated:
                self._expires_at = time.time() + CATALOG_TTL_SECONDS
                self._save_disk_cache_silently(md_raw, lt_raw)
            return updated

    async def _fetch_json(self, client: httpx.AsyncClient, url: str) -> Any:
        try:
            resp = await client.get(url, headers={"Accept": "application/json"})
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            return None
        return None

    def _save_disk_cache_silently(
        self, md_raw: dict[str, Any] | None, lt_raw: dict[str, Any] | None
    ) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "fetched_at": time.time(),
                "models_dev": md_raw,
                "litellm": lt_raw,
            }
            tmp = self._disk_path().with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self._disk_path())
        except Exception:
            return

    def lookup(
        self, provider: ProviderFamily, model: str
    ) -> tuple[CatalogSpecEntry | None, CatalogSpecEntry | None]:
        """Zero-latency synchronous lookup returning (primary_entry, secondary_litellm_entry)."""
        full = (model or "").strip().lower()
        if not full:
            return None, None
        prefix, _, bare = full.rpartition("/")
        if not bare:
            bare = full

        # 1. models.dev lookup
        md_hit: CatalogSpecEntry | None = None
        candidates = list(_PROVIDER_TO_MODELS_DEV.get(provider, ()))
        if prefix:
            candidates.append(prefix)
        for prov in candidates:
            md_hit = self._models_dev_by_pm.get(f"{prov}::{full}") or self._models_dev_by_pm.get(
                f"{prov}::{bare}"
            )
            if md_hit:
                break
        if md_hit is None:
            md_hit = self._models_dev_by_bare.get(bare)

        # 2. LiteLLM lookup (always queried to enrich pricing_cliff_tokens & cache ratios!)
        lt_hit: CatalogSpecEntry | None = None
        for pref in _PROVIDER_TO_LITELLM.get(provider, ()):
            lt_hit = self._litellm_index.get(f"{pref}/{bare}")
            if lt_hit:
                break
        if lt_hit is None:
            lt_hit = self._litellm_index.get(full) or self._litellm_index.get(bare)

        # 3. Bundled zero-latency offline snapshot fallback
        if md_hit is None and lt_hit is None:
            bundled = self._lookup_bundled(bare)
            return bundled, None

        return md_hit or lt_hit, (lt_hit if md_hit else None)

    def _lookup_bundled(self, bare: str) -> CatalogSpecEntry | None:
        if bare in BUNDLED_MODEL_SPECS:
            return BUNDLED_MODEL_SPECS[bare]
        # Prefix match versioned releases (e.g. `claude-sonnet-4-20250514` -> `claude-sonnet-4`)
        for key in sorted(BUNDLED_MODEL_SPECS.keys(), key=len, reverse=True):
            if bare.startswith(key + "-") or bare.startswith(key + "."):
                return BUNDLED_MODEL_SPECS[key]
        return None


global_model_catalog = LiveModelCatalog()
