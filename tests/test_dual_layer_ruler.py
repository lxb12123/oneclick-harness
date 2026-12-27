"""Tests for Layer 1 (Data Ruler: models.dev + LiteLLM) & Layer 2 (Family Protocol Ruler)."""

from __future__ import annotations

from oneclick_harness import (
    LiveModelCatalog,
    classify_upstream_400_fallback,
    compute_cache_plan,
    detect_provider_family,
    resolve_adaptive_budget,
    resolve_runtime_profile,
)
from oneclick_harness.types import UpstreamOverrides


def test_litellm_auto_pricing_cliff_and_cache_ratios() -> None:
    cat = LiveModelCatalog()
    cat.inject_catalog_data(
        litellm_raw={
            "gemini/gemini-future-pro": {
                "max_input_tokens": 2_000_000,
                "max_output_tokens": 65_536,
                "input_cost_per_token": 0.0000015,
                "output_cost_per_token": 0.000010,
                "input_cost_per_token_above_200k_tokens": 0.0000030,
                "supports_prompt_caching": True,
                "cache_read_input_token_cost": 0.00000015,
                "cache_creation_input_token_cost": 0.0000015,
                "supports_vision": True,
                "supports_reasoning": True,
            }
        }
    )

    prof = resolve_runtime_profile("gemini-future-pro", catalog=cat)
    assert prof.catalog_source == "litellm"
    assert prof.pricing_cliff_tokens == 200_000
    assert prof.above_cliff_input_cost_per_million == 3.0
    assert prof.cache_read_ratio == 0.1
    assert prof.cache_write_ratio == 1.0
    # Effective working window MUST stay safely below the 200K pricing cliff (200K * 0.9 = 180K)
    assert prof.effective_working_window == 180_000

    budget = resolve_adaptive_budget(prof)
    assert budget.compaction_watermark < 180_000
    assert budget.tool_prune_watermark < budget.compaction_watermark


def test_model_family_distinct_context_and_replay_profiles() -> None:
    claude = resolve_runtime_profile("claude-sonnet-4-5")
    deepseek = resolve_runtime_profile("deepseek-flash")
    kimi_k3 = resolve_runtime_profile("kimi-k3")
    ollama = resolve_runtime_profile("llama3:8b", base_url="http://localhost:11434/v1")

    assert claude.pricing_cliff_tokens == 200_000
    assert claude.effective_working_window == 180_000
    assert claude.cache_wire_mode == "anthropic_breakpoints"
    assert claude.cache_write_ratio == 1.25

    assert deepseek.pricing_cliff_tokens is None
    assert deepseek.effective_working_window == 400_000
    assert deepseek.reasoning_replay_policy == "intra_turn_only"
    assert deepseek.ensure_empty_reasoning_on_tool_call is True

    # Kimi K3 preserves verbatim reasoning across multi-turn replays
    assert kimi_k3.reasoning_replay_policy == "verbatim_multi_turn"

    # Local/Ollama models automatically get tighter window & core tool cap
    assert ollama.provider == "ollama_local"
    assert ollama.effective_working_window < 25_000
    assert ollama.recommended_max_core_tools == 5


def test_cache_plan_respects_write_surcharge_economics() -> None:
    claude = resolve_runtime_profile("claude-sonnet-4")
    # Single-turn short prompt with 1.25x Anthropic write surcharge -> do NOT waste 25% surcharge
    short_plan = compute_cache_plan(
        claude, estimated_prefix_tokens=1_200, step=1, turn_count=0, session_id="s1"
    )
    assert short_plan.enable_static_prefix_cache is False

    # Multi-step tool loop -> caching pays off cleanly with static + sliding breakpoints
    loop_plan = compute_cache_plan(
        claude,
        estimated_prefix_tokens=2_000,
        step=2,
        turn_count=1,
        session_id="s1",
        last_non_deferred_tool_index=3,
    )
    assert loop_plan.enable_static_prefix_cache is True
    assert loop_plan.enable_sliding_tail_cache is True
    assert loop_plan.last_non_deferred_tool_index == 3

    # OpenAI emits prompt_cache_key and TTL
    gpt5 = resolve_runtime_profile("gpt-5")
    oa_plan = compute_cache_plan(
        gpt5, estimated_prefix_tokens=1_500, step=1, turn_count=5, session_id="sess_abc"
    )
    assert oa_plan.prompt_cache_key == "och:sess_abc"
    assert oa_plan.prompt_cache_ttl == "12h"


def test_zero_config_key_prefix_provider_detection() -> None:
    assert detect_provider_family("custom-alias", api_key="sk-ant-api03-xyz") == "anthropic"
    assert detect_provider_family("custom-alias", api_key="AIzaSyDummyKey") == "gemini"
    assert detect_provider_family("custom-alias", api_key="sk-or-v1-abc") == "openrouter"
    assert detect_provider_family("deepseek-chat", api_key="sk-123") == "deepseek"


def test_http_400_four_level_self_healing_classifier() -> None:
    assert (
        classify_upstream_400_fallback(
            status=400,
            err_text="Unsupported parameter: temperature is not allowed for reasoning models",
            has_tools_payload=True,
            has_sent_temperature=True,
        )
        == "omit_temperature"
    )
    assert (
        classify_upstream_400_fallback(
            status=400,
            err_text="Unknown field: reasoning_effort",
            has_tools_payload=True,
            has_sent_thinking_params=True,
        )
        == "omit_thinking_params"
    )
    assert (
        classify_upstream_400_fallback(
            status=400,
            err_text="extra_forbidden: reasoning_content",
            has_tools_payload=True,
            has_sent_reasoning_content=True,
        )
        == "omit_reasoning_content"
    )
    assert (
        classify_upstream_400_fallback(
            status=400,
            err_text="tool_choice='none' is unsupported by this proxy",
            has_tools_payload=True,
            tool_choice="none",
            overrides=UpstreamOverrides(disable_stream=True),
        )
        == "flatten_tool_choice_none"
    )
    assert (
        classify_upstream_400_fallback(
            status=413,
            err_text="maximum context length exceeded: prompt is too long",
            has_tools_payload=False,
        )
        == "context_overflow"
    )
