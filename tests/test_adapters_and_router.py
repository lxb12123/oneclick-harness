"""Tests for Official SDK Wire Payloads, Anthropic Cache/Defer Synergy, Cross-Provider Reasoning & Cheapest-First Router."""

from __future__ import annotations

from oneclick_harness import (
    CachePlan,
    CanonicalMessage,
    FailoverRouter,
    KeyHealthRegistry,
    RouteEndpoint,
    ToolCall,
    ToolSpec,
    build_anthropic_payload,
    build_gemini_payload,
    resolve_runtime_profile,
    serialize_openai_messages,
)


def test_anthropic_cache_breakpoints_never_collide_with_defer_loading() -> None:
    profile = resolve_runtime_profile("claude-sonnet-4")
    tools = [
        ToolSpec(name="read_file", description="core 1", deferred=False),
        ToolSpec(name="search_tools", description="core 2", deferred=False),
        ToolSpec(name="github.create_issue", description="mcp deferred 1", deferred=True),
        ToolSpec(name="slack.post_msg", description="mcp deferred 2", deferred=True),
    ]
    msgs = [
        CanonicalMessage(role="system", content="Static system rules."),
        CanonicalMessage(role="user", content="Step 1"),
        CanonicalMessage(
            role="assistant",
            content="Checking...",
            reasoning_content="DeepSeek foreign chain that MUST be stripped for Claude",
            source_provider="deepseek",
        ),
        CanonicalMessage(role="user", content="Step 2"),
    ]
    plan = CachePlan(enable_static_prefix_cache=True, enable_sliding_tail_cache=True)

    payload = build_anthropic_payload(
        profile=profile, messages=msgs, tools=tools, cache_plan=plan
    )

    # 1. Static system prompt cached
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}

    # 2. cache_control placed STRICTLY on last NON-DEFERRED tool (`search_tools`), NEVER on `defer_loading=True`!
    wire_tools = payload["tools"]
    assert "cache_control" not in wire_tools[0]
    assert wire_tools[1]["name"] == "search_tools"
    assert wire_tools[1]["cache_control"] == {"type": "ephemeral"}
    assert wire_tools[2]["defer_loading"] is True
    assert "cache_control" not in wire_tools[2]
    assert wire_tools[3]["defer_loading"] is True
    assert "cache_control" not in wire_tools[3]

    # 3. Sliding tail cache breakpoint attached on final user turn
    assert payload["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}

    # 4. Foreign DeepSeek reasoning block was cleanly stripped (zero cross-provider crash!)
    assistant_blocks = payload["messages"][1]["content"]
    assert all(b["type"] != "thinking" for b in assistant_blocks)


def test_reasoning_replay_isolation_deepseek_vs_kimi_vs_openai() -> None:
    msgs = [
        CanonicalMessage(role="user", content="Turn 1"),
        CanonicalMessage(
            role="assistant",
            content="Answer 1",
            reasoning_content="Turn 1 thought",
            source_provider="deepseek",
        ),
        CanonicalMessage(role="user", content="Turn 2"),
        CanonicalMessage(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="c1", name="calc", arguments={"x": 1}, raw_arguments='{"x":1}')],
            reasoning_content="Turn 2 active thought",
            source_provider="deepseek",
        ),
        CanonicalMessage(role="tool", tool_call_id="c1", name="calc", content="2"),
    ]

    # DeepSeek: strips prior-turn reasoning_content, preserves intra-turn active reasoning_content
    ds_prof = resolve_runtime_profile("deepseek-reasoner")
    ds_wire = serialize_openai_messages(msgs, ds_prof)
    assert "reasoning_content" not in ds_wire[1]
    assert ds_wire[3]["reasoning_content"] == "Turn 2 active thought"

    # OpenAI: strips ALL reasoning_content
    oa_prof = resolve_runtime_profile("gpt-5")
    oa_wire = serialize_openai_messages(msgs, oa_prof)
    assert all("reasoning_content" not in m for m in oa_wire)

    # Kimi K3: replays its own verbatim multi-turn reasoning_content across turns!
    kimi_msgs = [m.model_copy(update={"source_provider": "moonshot_kimi"}) for m in msgs]
    kimi_prof = resolve_runtime_profile("kimi-k3")
    kimi_wire = serialize_openai_messages(kimi_msgs, kimi_prof)
    assert kimi_wire[1]["reasoning_content"] == "Turn 1 thought"
    assert kimi_wire[3]["reasoning_content"] == "Turn 2 active thought"


def test_gemini_payload_cached_content_and_thought_signature() -> None:
    prof = resolve_runtime_profile("gemini-2.5-pro")
    msgs = [
        CanonicalMessage(role="system", content="System rules"),
        CanonicalMessage(role="user", content="Check data"),
        CanonicalMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="g1",
                    name="lookup",
                    arguments={"k": "v"},
                    extra_content="opaque_sig_xyz",
                )
            ],
            source_provider="gemini",
        ),
        CanonicalMessage(role="tool", tool_call_id="g1", name="lookup", content="ok"),
    ]
    payload = build_gemini_payload(
        profile=prof,
        messages=msgs,
        cache_plan=CachePlan(gemini_cached_content_name="cachedContents/doc123"),
    )
    assert payload["config"]["cached_content"] == "cachedContents/doc123"
    assert payload["contents"][1]["parts"][0]["thought_signature"] == "opaque_sig_xyz"


def test_cheapest_first_failover_circuit_breaker_and_soft_cap() -> None:
    health = KeyHealthRegistry()
    primary = RouteEndpoint(model="claude-sonnet-4", api_keys=["sk-ant-k1", "sk-ant-k2"])
    fb_expensive = RouteEndpoint(model="gpt-4o", api_keys=["sk-oa-1"])
    fb_mid = RouteEndpoint(model="gemini-2.5-pro", api_keys=["AIza-1"])
    fb_cheapest = RouteEndpoint(model="deepseek-chat", api_keys=["sk-ds-1"])

    router = FailoverRouter(primary, [fb_expensive, fb_mid, fb_cheapest], health=health)

    # Normal mode: primary multi-key pool first, then fallbacks STRICTLY cheapest -> priciest!
    plan = router.plan_candidates(now=1000.0)
    models = [c.profile.model for c in plan]
    assert models[:2] == ["claude-sonnet-4", "claude-sonnet-4"]
    assert models[2:] == ["deepseek-chat", "gemini-2.5-pro", "gpt-4o"]

    # Vision request: text-only deepseek-chat is automatically skipped!
    vis_plan = router.plan_candidates(requires_vision=True, now=1000.0)
    vis_models = [c.profile.model for c in vis_plan]
    assert "deepseek-chat" not in vis_models
    assert vis_models[2] == "gemini-2.5-pro"

    # Soft-cap 85% degrade mode: routes cheapest healthy model FIRST!
    eco_plan = router.plan_candidates(soft_cap_degrade=True, now=1000.0)
    assert eco_plan[0].profile.model == "deepseek-chat"
    assert eco_plan[0].is_economy_degraded is True

    # Circuit breaker: 401 cools down for 10m, 429 cools down for 60s
    health.mark_failure("anthropic:claude-sonnet-4:k0", 401, now=1000.0)
    assert health.is_healthy("anthropic:claude-sonnet-4:k0", now=1200.0) is False
    assert health.is_healthy("anthropic:claude-sonnet-4:k0", now=1601.0) is True

    health.mark_failure("deepseek:deepseek-chat:k0", 429, now=1000.0)
    assert health.is_healthy("deepseek:deepseek-chat:k0", now=1030.0) is False
    assert health.is_healthy("deepseek:deepseek-chat:k0", now=1061.0) is True
