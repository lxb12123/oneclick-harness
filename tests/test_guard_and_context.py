"""Tests for StreamMarkupGuard, DSML Rescue, Context Engine, and Precision Artifact Slicing."""

from __future__ import annotations

import json

import pytest

from oneclick_harness import (
    CanonicalMessage,
    MemoryArtifactStore,
    StreamMarkupGuard,
    ToolSpec,
    append_harness_steering_note,
    build_adaptive_context_messages,
    maybe_offload_tool_output,
    parse_leaked_dsml_tool_calls,
    prune_in_loop_tool_messages,
    resolve_runtime_profile,
    resolve_step_tool_policy,
    slice_artifact_content,
)
from oneclick_harness.types import TurnRecord


def test_stream_markup_guard_char_by_char_zero_leak_and_math_safe() -> None:
    guard = StreamMarkupGuard()
    raw = (
        "<think>internal reasoning with x < 5</think>\n\n"
        "Verified: 0 < p < 1 and x < 10."
        '<｜DSML｜function_calls><｜DSML｜invoke name="calc">'
        '<｜DSML｜parameter name="x" string="false">42</｜DSML｜parameter>'
        "</｜DSML｜invoke></｜DSML｜function_calls>"
    )
    emitted = []
    for ch in raw:
        emitted.append(guard.push(ch))
    emitted.append(guard.flush())

    visible = "".join(emitted)
    assert visible == "Verified: 0 < p < 1 and x < 10."
    assert "internal reasoning" in guard.captured_thinking
    assert guard.is_suppressed is True
    assert guard.reason == "dsml"

    rescued = parse_leaked_dsml_tool_calls(guard.captured_markup)
    assert len(rescued) == 1
    assert rescued[0].name == "calc"
    assert rescued[0].arguments == {"x": 42}


def test_three_phase_fsm_and_protocol_safe_steering_note() -> None:
    tools = [
        ToolSpec(name="search", description="search"),
        ToolSpec(name="commit_doc", description="commit"),
    ]
    p_explore = resolve_step_tool_policy(
        step=2, max_steps=10, all_tools=tools, commit_tool_name="commit_doc"
    )
    assert p_explore.phase == "explore" and len(p_explore.tools) == 2

    p_converge = resolve_step_tool_policy(
        step=9,
        max_steps=10,
        all_tools=tools,
        has_committed=False,
        tool_trace_count=3,
        commit_tool_name="commit_doc",
    )
    assert p_converge.phase == "converge"
    assert [t.name for t in p_converge.tools] == ["commit_doc"]

    p_synth = resolve_step_tool_policy(step=11, max_steps=10, all_tools=tools)
    assert p_synth.phase == "synthesize" and p_synth.tool_choice == "none"

    # Steering note attaches inside trailing tool message so intra-turn reasoning chain stays intact
    msgs = [
        CanonicalMessage(role="user", content="hello"),
        CanonicalMessage(role="assistant", content=None, reasoning_content="thinking..."),
        CanonicalMessage(role="tool", tool_call_id="c1", name="search", content="ok"),
    ]
    append_harness_steering_note(msgs, "Please converge now.")
    assert len(msgs) == 3
    assert msgs[-1].role == "tool"
    assert "Please converge now." in (msgs[-1].content or "")


@pytest.mark.asyncio
async def test_artifact_offload_and_jsonpath_grep_slicing() -> None:
    store = MemoryArtifactStore()
    big_json = json.dumps(
        {
            "meta": {"total": 200},
            "orders": [
                {"id": f"ORD-{i}", "amount": i * 10, "status": "refunded" if i == 77 else "paid"}
                for i in range(200)
            ],
        }
    )

    inline, stub, art_id = await maybe_offload_tool_output(
        tool_name="fetch_orders",
        content=big_json,
        max_inline_tokens=200,
        artifact_store=store,
    )
    assert art_id is not None
    assert "Artifact Offloaded" in inline
    assert "orders: list[200]" in inline
    assert art_id in stub

    stored = await store.get(art_id)
    assert stored is not None

    # JSONPath precision slice
    sliced_json = slice_artifact_content(stored, json_path="orders[77]")
    assert "ORD-77" in sliced_json
    assert "refunded" in sliced_json
    assert "ORD-199" not in sliced_json

    # Grep slice on plain text
    text_blob = "\n".join([f"line {i}: value={i}" for i in range(500)])
    _, _, txt_id = await maybe_offload_tool_output(
        tool_name="read_log", content=text_blob, max_inline_tokens=100, artifact_store=store
    )
    assert txt_id is not None
    txt_art = await store.get(txt_id)
    assert txt_art is not None
    grepped = slice_artifact_content(txt_art, grep="value=432")
    assert "433: line 432: value=432" in grepped


def test_high_water_mark_stub_pruning_protects_prefix_below_watermark() -> None:
    msgs = [
        CanonicalMessage(role="system", content="You are helpful."),
        CanonicalMessage(role="user", content="Run analysis"),
        CanonicalMessage(
            role="tool",
            tool_call_id="c1",
            name="calc",
            content="X" * 2000,
            pruned_stub="[calc: result=42.5]",
        ),
        CanonicalMessage(
            role="tool",
            tool_call_id="c2",
            name="calc",
            content="Y" * 2000,
            pruned_stub="[calc: result=99.1]",
        ),
        CanonicalMessage(
            role="tool",
            tool_call_id="c3",
            name="calc",
            content="Z" * 2000,
            pruned_stub="[calc: result=100.0]",
        ),
    ]

    # Below watermark: ZERO mutation -> KV Cache untouched
    pruned_below, _ = prune_in_loop_tool_messages(msgs, high_water_tokens=50_000, keep_recent_tools=2)
    assert pruned_below == 0
    assert msgs[2].content == "X" * 2000

    # Above watermark: oldest tool replaced by deterministic stub, newest 2 kept intact
    pruned_above, _ = prune_in_loop_tool_messages(msgs, high_water_tokens=500, keep_recent_tools=2)
    assert pruned_above == 1
    assert msgs[2].content == "[calc: result=42.5]"
    assert msgs[3].content == "Y" * 2000
    assert msgs[4].content == "Z" * 2000


def test_explicit_turn_recall_in_adaptive_context() -> None:
    profile = resolve_runtime_profile("deepseek-chat")
    turns = [
        TurnRecord(turn_index=1, user_prompt="Alpha spec is 42", assistant_reply="Confirmed 42."),
        TurnRecord(turn_index=2, user_prompt="Beta spec is 88", assistant_reply="Confirmed 88."),
        TurnRecord(turn_index=3, user_prompt="Now check gamma", assistant_reply="Gamma ready."),
    ]
    from oneclick_harness.types import CompactedSummary

    assembled = build_adaptive_context_messages(
        system_prompt="System constitution.",
        user_prompt="对比一下第 2 轮的参数和现在",
        profile=profile,
        conversation=turns,
        compacted_summary=CompactedSummary(covered_up_to_turn=2, summary="Summary of turns 1-2"),
    )
    tail_user = assembled.messages[-1].content
    assert isinstance(tail_user, str)
    assert "<explicit_turn_context>" in tail_user
    assert "Beta spec is 88" in tail_user
    assert "<archived_turn_index>" in tail_user
