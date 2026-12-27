"""Model-Adaptive Context Engine driven by the Dual-Layer Ruler (`ModelRuntimeProfile`).

Key upgrades over fixed-threshold context managers:
1. Dynamic working ceiling = `min(pricing_cliff * 0.90, max_input * rot_effective_ratio)`
   minus output safety buffer — automatically respects Claude/Gemini 200K pricing cliffs,
   DeepSeek/Qwen cheap long windows, and Ollama/local 32K tight windows.
2. Cache-economics aware `compute_cache_plan`: checks `cache_write_ratio` so high write-surcharge
   models (Anthropic/Qwen 1.25x) skip explicit write breakpoints on tiny single-turn chats and
   enable static + sliding breakpoints on multi-turn/agentic runs while NEVER touching
   `defer_loading=True` tools.
3. Append-Only prefix preservation + High-Water-Mark deterministic `_prunedStub` pruning.
4. 4-Section Structured Rolling Compaction + `<archived_turn_index>` + zero-cost explicit
   turn recall (`第 N 轮` / `turn N`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..types import (
    CachePlan,
    CanonicalMessage,
    CompactedSummary,
    ImagePart,
    ModelRuntimeProfile,
    SessionFact,
    TextPart,
    TurnRecord,
)
from .artifacts import estimate_string_tokens

MIN_COMPACTION_BUFFER = 4_000
MAX_COMPACTION_BUFFER = 33_000
COMPACTION_BUFFER_RATIO = 0.165
TOOL_PRUNE_COMPACTION_RATIO = 0.75
MAX_UNCOMPACTED_TURNS = 150

COMPACTION_SYSTEM_PROMPT = (
    "You are a precision conversation memory compactor. Merge the existing handoff summary "
    "(if any) with the newly archived turns into a dense, lossless 4-section Markdown brief:\n"
    "1. **Goal & Scope**\n"
    "2. **Confirmed Facts & Active Parameters**\n"
    "3. **Key Findings & Rejected Options**\n"
    "4. **Current State & Next Steps**\n"
    "Rules: preserve exact numbers, IDs, units, file paths, and latest overrides. "
    "Never invent unverified facts. Keep total length concise (350-900 words/chars)."
)

_ZH_NUMERALS = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


@dataclass(frozen=True)
class AdaptiveContextBudget:
    raw_input_window: int
    pricing_cliff_tokens: int | None
    effective_window: int
    output_reserve: int
    compaction_buffer: int
    compaction_watermark: int
    tool_prune_watermark: int
    recent_hot_turns: int


def resolve_adaptive_budget(profile: ModelRuntimeProfile) -> AdaptiveContextBudget:
    """Compute per-model optimal context budget from Dual-Layer `ModelRuntimeProfile`."""
    effective = profile.effective_working_window
    output_reserve = min(max(2_048, profile.max_output_tokens // 4), effective // 5)
    usable = max(6_000, effective - output_reserve)
    compaction_buffer = min(
        MAX_COMPACTION_BUFFER,
        max(MIN_COMPACTION_BUFFER, int(round(usable * COMPACTION_BUFFER_RATIO))),
    )
    compaction_watermark = max(4_000, usable - compaction_buffer)
    tool_prune_watermark = int(round(compaction_watermark * TOOL_PRUNE_COMPACTION_RATIO))
    recent_hot_turns = 3 if effective <= 28_000 else (4 if effective <= 64_000 else 6)

    return AdaptiveContextBudget(
        raw_input_window=profile.max_input_tokens,
        pricing_cliff_tokens=profile.pricing_cliff_tokens,
        effective_window=effective,
        output_reserve=output_reserve,
        compaction_buffer=compaction_buffer,
        compaction_watermark=compaction_watermark,
        tool_prune_watermark=tool_prune_watermark,
        recent_hot_turns=recent_hot_turns,
    )


def estimate_messages_tokens(
    messages: Sequence[CanonicalMessage],
    *,
    extra_overhead_tokens: int = 0,
    include_all_reasoning: bool = False,
) -> int:
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user":
            last_user_idx = i
            break

    total = max(0, extra_overhead_tokens)
    for i, m in enumerate(messages):
        total += 8
        if isinstance(m.content, str):
            total += estimate_string_tokens(m.content)
        elif isinstance(m.content, list):
            for part in m.content:
                if isinstance(part, TextPart):
                    total += estimate_string_tokens(part.text)
                elif isinstance(part, ImagePart):
                    total += 1_000 if part.detail == "high" else 600
        if m.tool_calls:
            total += estimate_string_tokens(
                json.dumps(
                    [{"name": tc.name, "args": tc.raw_arguments} for tc in m.tool_calls],
                    ensure_ascii=False,
                )
            )
        if m.role == "assistant" and m.reasoning_content:
            if include_all_reasoning or i > last_user_idx:
                total += estimate_string_tokens(m.reasoning_content)
    return total


def compute_cache_plan(
    profile: ModelRuntimeProfile,
    *,
    estimated_prefix_tokens: int,
    step: int,
    turn_count: int,
    session_id: str,
    last_non_deferred_tool_index: int | None = None,
    gemini_cached_content_name: str | None = None,
) -> CachePlan:
    """Economically optimal prompt-cache planner driven by Data Ruler + Family Protocol Ruler."""
    if not profile.supports_prompt_caching or profile.cache_wire_mode == "none":
        return CachePlan()

    if profile.cache_wire_mode == "openai_keyed_ttl":
        # OpenAI auto-caches >= 1024 tokens with zero write surcharge; `prompt_cache_key` boosts locality
        return CachePlan(
            enable_static_prefix_cache=estimated_prefix_tokens >= 1_024,
            enable_sliding_tail_cache=False,
            prompt_cache_key=f"och:{session_id}",
            prompt_cache_ttl="30m" if turn_count < 4 else "12h",
        )

    if profile.cache_wire_mode == "anthropic_breakpoints":
        # Anthropic write surcharge is typically 1.25x -> only write explicit cache when
        # prefix >= 1024 tokens AND we expect reuse (multi-step tool loop, multi-turn, or large prefix).
        write_ratio = profile.cache_write_ratio or 1.25
        pays_off = (
            estimated_prefix_tokens >= 1_024
            and (step > 1 or turn_count >= 1 or estimated_prefix_tokens >= 2_500 or write_ratio <= 1.05)
        )
        return CachePlan(
            enable_static_prefix_cache=pays_off,
            enable_sliding_tail_cache=pays_off and (step > 1 or turn_count >= 2),
            last_non_deferred_tool_index=last_non_deferred_tool_index,
        )

    if profile.cache_wire_mode == "gemini_implicit_or_resource":
        return CachePlan(
            enable_static_prefix_cache=estimated_prefix_tokens >= 1_024,
            gemini_cached_content_name=gemini_cached_content_name,
        )

    # DeepSeek / Kimi / Qwen implicit auto-prefix disk caching: protected structurally via Append-Only
    return CachePlan(enable_static_prefix_cache=estimated_prefix_tokens >= 1_024)


def prune_in_loop_tool_messages(
    messages: list[CanonicalMessage],
    *,
    high_water_tokens: int,
    extra_overhead_tokens: int = 0,
    keep_recent_tools: int = 2,
    include_all_reasoning: bool = False,
) -> tuple[int, int]:
    """High-Water-Mark deterministic stub pruning: zero mutation below watermark (protects KV Cache!)."""
    before = estimate_messages_tokens(
        messages,
        extra_overhead_tokens=extra_overhead_tokens,
        include_all_reasoning=include_all_reasoning,
    )
    if before < high_water_tokens:
        return 0, before

    tool_indices = [
        i
        for i, m in enumerate(messages)
        if m.role == "tool" and m.pruned_stub and isinstance(m.content, str)
    ]
    keep = max(0, keep_recent_tools)
    targets = tool_indices[: max(0, len(tool_indices) - keep)]
    pruned = 0
    for idx in targets:
        msg = messages[idx]
        if (
            msg.pruned_stub
            and isinstance(msg.content, str)
            and len(msg.content) > len(msg.pruned_stub) + 40
        ):
            msg.content = msg.pruned_stub
            pruned += 1

    after = estimate_messages_tokens(
        messages,
        extra_overhead_tokens=extra_overhead_tokens,
        include_all_reasoning=include_all_reasoning,
    )
    return pruned, after


def find_explicitly_referenced_turns(
    archived_turns: Sequence[TurnRecord], query: str, max_turns: int = 3
) -> list[TurnRecord]:
    """Zero-false-positive explicit turn reference recall (`第 2 轮` / `turn 2` / `first turn`)."""
    if not archived_turns or not (query or "").strip():
        return []

    requested: set[int] = set()
    for m in re.finditer(r"第\s*(\d{1,4})\s*轮", query):
        idx = int(m.group(1))
        if idx > 0:
            requested.add(idx)
    for m in re.finditer(r"第\s*([一二两三四五六七八九十])\s*轮", query):
        idx = _ZH_NUMERALS.get(m.group(1), 0)
        if idx > 0:
            requested.add(idx)
    for m in re.finditer(r"\bturn\s*#?(\d{1,4})\b", query, flags=re.IGNORECASE):
        idx = int(m.group(1))
        if idx > 0:
            requested.add(idx)
    if re.search(r"(?:最开始|最早|最初)(?:那|这一?|的)?一?轮|\bfirst\s+turn\b", query, re.IGNORECASE):
        requested.add(1)

    if not requested:
        return []

    by_idx = {t.turn_index: t for t in archived_turns}
    return [by_idx[i] for i in sorted(requested) if i in by_idx][:max_turns]


def select_turns_for_compaction(
    conversation: Sequence[TurnRecord],
    existing_summary: CompactedSummary | None,
    keep_recent_hot_turns: int,
) -> tuple[list[TurnRecord], int]:
    covered = existing_summary.covered_up_to_turn if existing_summary else 0
    uncompacted = [t for t in conversation if t.turn_index > covered]
    if len(uncompacted) <= 1:
        return [], covered
    safe_keep = max(1, min(keep_recent_hot_turns, len(uncompacted) - 1))
    cand_count = len(uncompacted) - safe_keep
    if cand_count <= 0:
        return [], covered
    turns = uncompacted[:cand_count]
    return turns, turns[-1].turn_index


def build_compaction_prompt_messages(
    *,
    existing_summary: CompactedSummary | None,
    turns_to_compact: Sequence[TurnRecord],
    session_facts: Sequence[SessionFact] = (),
) -> list[CanonicalMessage]:
    sections: list[str] = []
    if existing_summary and existing_summary.summary.strip():
        sections.append(
            f"### Existing Summary (through turn {existing_summary.covered_up_to_turn})\n"
            f"{existing_summary.summary.strip()}"
        )
    if session_facts:
        sections.append(
            "### Pinned Session Facts\n"
            + "\n".join(f"- [{f.key}] {f.text}" for f in session_facts[:10])
        )
    turn_lines: list[str] = []
    for t in turns_to_compact:
        tools_str = (
            "\n  Tools: " + " | ".join(t.tool_summaries[:6]) if t.tool_summaries else ""
        )
        turn_lines.append(
            f"[Turn {t.turn_index}]\nUser: {t.user_prompt[:500]}{tools_str}\n"
            f"Assistant: {t.assistant_reply[:900]}"
        )
    sections.append(
        f"### New Turns to Fold ({len(turns_to_compact)})\n" + "\n\n".join(turn_lines)
    )
    return [
        CanonicalMessage(role="system", content=COMPACTION_SYSTEM_PROMPT),
        CanonicalMessage(
            role="user",
            content="\n\n".join(sections) + "\n\nProduce the updated 4-section brief.",
        ),
    ]


@dataclass
class AssembledContext:
    messages: list[CanonicalMessage]
    archived_turns: list[TurnRecord]
    active_verbatim_turns: list[TurnRecord]
    turns_eligible_for_compaction: list[TurnRecord]
    estimated_tokens: int
    budget: AdaptiveContextBudget
    static_prefix_tokens: int


def build_adaptive_context_messages(
    *,
    system_prompt: str,
    user_prompt: str,
    profile: ModelRuntimeProfile,
    conversation: Sequence[TurnRecord] = (),
    compacted_summary: CompactedSummary | None = None,
    session_facts: Sequence[SessionFact] = (),
    user_memory: Sequence[str] = (),
    skills_index_text: str = "",
    images: Sequence[ImagePart] = (),
    tools_token_overhead: int = 1_600,
    fallback_archive_only: bool = False,
) -> AssembledContext:
    """Assemble Append-Only, Cache-Aware context adapted to the active ModelRuntimeProfile."""
    budget = resolve_adaptive_budget(profile)
    covered = compacted_summary.covered_up_to_turn if compacted_summary else 0

    compacted_turns = [t for t in conversation if t.turn_index <= covered] if covered > 0 else []
    uncompacted_turns = [t for t in conversation if t.turn_index > covered] if covered > 0 else list(conversation)

    archived_turns = list(compacted_turns)
    active_turns = list(uncompacted_turns)

    if fallback_archive_only and len(uncompacted_turns) > budget.recent_hot_turns:
        cut = len(uncompacted_turns) - budget.recent_hot_turns
        archived_turns.extend(uncompacted_turns[:cut])
        active_turns = list(uncompacted_turns[cut:])

    # Slot 1: Static System Prompt (ZERO dynamic interpolation -> max KV Prefix Cache hits!)
    messages: list[CanonicalMessage] = []
    if system_prompt.strip():
        messages.append(CanonicalMessage(role="system", content=system_prompt.strip()))
    static_prefix_tokens = estimate_messages_tokens(
        messages, extra_overhead_tokens=tools_token_overhead
    )

    # Slot 2: Append-Only verbatim uncompacted turns
    for t in active_turns:
        messages.append(CanonicalMessage(role="user", content=t.user_prompt[:4_000]))
        messages.append(CanonicalMessage(role="assistant", content=t.assistant_reply[:6_000]))

    # Slot 3 (Tail): Dynamic context blocks appended ONLY at tail so history prefix stays 100% frozen!
    tail_blocks: list[str] = []
    if user_memory:
        tail_blocks.append(
            "<user_memory>\n"
            + "\n".join(f"- {m[:160]}" for m in user_memory[:8])
            + "\n</user_memory>"
        )
    if compacted_summary and compacted_summary.summary.strip():
        tail_blocks.append(
            f'<compacted_summary covered_up_to="{compacted_summary.covered_up_to_turn}">\n'
            f"{compacted_summary.summary.strip()}\n"
            "</compacted_summary>"
        )
    if session_facts:
        tail_blocks.append(
            "<session_facts>\n"
            + "\n".join(f"- [{f.key}] {f.text}" for f in session_facts[:10])
            + "\n</session_facts>"
        )
    if skills_index_text.strip():
        tail_blocks.append(skills_index_text.strip())
    if archived_turns:
        shown = archived_turns[-40:]
        lines = [
            f"#{t.turn_index} {t.headline or t.user_prompt[:40]}" for t in shown
        ]
        tail_blocks.append(
            "<archived_turn_index>\n"
            "Call `read_archived_turn(turn_indices=[...])` to inspect verbatim history:\n"
            + "\n".join(lines)
            + "\n</archived_turn_index>"
        )
        explicit_hits = find_explicitly_referenced_turns(archived_turns, user_prompt)
        if explicit_hits:
            verbatim = [
                f"Turn {t.turn_index}:\n  User: {t.user_prompt[:400]}\n  Assistant: {t.assistant_reply[:600]}"
                for t in explicit_hits
            ]
            tail_blocks.append(
                "<explicit_turn_context>\n"
                + "\n\n".join(verbatim)
                + "\n</explicit_turn_context>"
            )

    clean_prompt = (user_prompt or "").strip()
    final_text = (
        "[Internal context for silent reference — do not echo XML tags]\n"
        + "\n\n".join(tail_blocks)
        + f"\n\n{clean_prompt}"
        if tail_blocks
        else clean_prompt
    )
    if images:
        messages.append(
            CanonicalMessage(role="user", content=[TextPart(text=final_text), *images])
        )
    else:
        messages.append(CanonicalMessage(role="user", content=final_text))

    include_all_reasoning = profile.reasoning_replay_policy == "verbatim_multi_turn"
    est_tokens = estimate_messages_tokens(
        messages,
        extra_overhead_tokens=tools_token_overhead,
        include_all_reasoning=include_all_reasoning,
    )

    normal_batch, _ = select_turns_for_compaction(
        conversation, compacted_summary, budget.recent_hot_turns
    )
    if not normal_batch and est_tokens >= budget.compaction_watermark:
        normal_batch, _ = select_turns_for_compaction(conversation, compacted_summary, 2)

    return AssembledContext(
        messages=messages,
        archived_turns=archived_turns,
        active_verbatim_turns=active_turns,
        turns_eligible_for_compaction=normal_batch,
        estimated_tokens=est_tokens,
        budget=budget,
        static_prefix_tokens=static_prefix_tokens,
    )


def should_trigger_compaction(assembled: AssembledContext) -> bool:
    if not assembled.turns_eligible_for_compaction:
        return False
    return (
        assembled.estimated_tokens >= assembled.budget.compaction_watermark
        or len(assembled.active_verbatim_turns) >= MAX_UNCOMPACTED_TURNS
    )
