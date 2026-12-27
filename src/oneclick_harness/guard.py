"""Character-level Stream Markup Firewall, DSML Rescue Parser, and Convergence FSM.

Ported and refined from battle-tested production MathField safeguards:
1. `resolve_step_tool_policy` — 3-phase FSM (`explore -> converge -> synthesize`)
2. `StreamMarkupGuard` — 0-leak character-level sliding-window firewall for `<think>`,
   `<|DSML|...>`, `<tool_call>`, `<function_calls>`, and fabricated stub headers (with
   0 false positives on math comparisons like `x < 10`, `0 < p < 1`, `a < b`).
3. `parse_leaked_dsml_tool_calls` — deterministic rescue parser converting leaked DSML
   markup into canonical `ToolCall` objects.
4. `flatten_tool_history_for_plain_text_fallback` — safe downgrade for exotic proxies
   rejecting `tool_choice="none"`.
5. `append_harness_steering_note` — protocol-safe directive injection that preserves
   active intra-turn reasoning chains without inserting breaking `user` turns.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .types import CanonicalMessage, TextPart, ToolCall, ToolSpec

DEFAULT_MAX_AGENT_STEPS = 24

AgentStepPhase = Literal["explore", "converge", "synthesize"]
StreamGuardState = Literal["NORMAL", "MAYBE_STUB", "MAYBE_TAG", "IN_THINK", "SUPPRESSED"]

DSML_TAG_RE = re.compile(r"<[|｜]+DSML[|｜]+", re.IGNORECASE)
LEAKED_MARKUP_RE = re.compile(
    r"<[|｜]+DSML[|｜]+|<tool_call>|<function_calls>", re.IGNORECASE
)

SUSPECT_TAG_PREFIXES_LOWER: tuple[str, ...] = (
    "<｜dsml｜",
    "<｜｜dsml",
    "<|dsml|",
    "<||dsml",
    "<tool_call>",
    "<function_calls>",
)

THINK_OPEN_LOWER = "<think>"
THINK_CLOSE_LOWER = "</think>"

STUB_PREFIXES: tuple[str, ...] = (
    "[已执行确定性工具存根]",
    "[已执行工具存根]",
    "[tool_stub]",
)


@dataclass(frozen=True)
class StepToolPolicy:
    phase: AgentStepPhase
    tools: list[ToolSpec]
    tool_choice: Literal["auto", "none"]
    inject_converge_hint: bool


def resolve_step_tool_policy(
    *,
    step: int,
    max_steps: int,
    all_tools: Sequence[ToolSpec],
    has_committed: bool = False,
    tool_trace_count: int = 0,
    commit_tool_name: str | None = None,
) -> StepToolPolicy:
    """3-phase deterministic execution FSM preventing infinite exploration loops."""
    tool_list = list(all_tools)

    if step > max_steps:
        return StepToolPolicy(
            phase="synthesize",
            tools=tool_list,
            tool_choice="none",
            inject_converge_hint=False,
        )

    if (
        commit_tool_name
        and step == max_steps - 1
        and not has_committed
        and tool_trace_count >= 2
    ):
        commit_only = [t for t in tool_list if t.name == commit_tool_name]
        if commit_only:
            return StepToolPolicy(
                phase="converge",
                tools=commit_only,
                tool_choice="auto",
                inject_converge_hint=True,
            )

    return StepToolPolicy(
        phase="explore",
        tools=tool_list,
        tool_choice="auto",
        inject_converge_hint=False,
    )


def has_leaked_tool_markup(text: str) -> bool:
    return bool(LEAKED_MARKUP_RE.search(text or ""))


def has_dsml_markup(text: str) -> bool:
    return bool(DSML_TAG_RE.search(text or ""))


def strip_leaked_internal_markup(raw: str) -> str:
    if not raw:
        return ""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^\s*(?:\[已执行(?:确定性)?工具存根\]|\[tool_stub\])\s*\n(?:\s*-\s+[^\n]+\n?)*",
        "",
        cleaned,
    )
    cleaned = re.sub(r"<[|｜]+DSML[|｜]+[\s\S]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<tool_call>[\s\S]*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<function_calls>[\s\S]*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


class StreamMarkupGuard:
    """Character-level sliding-window stream firewall with zero false positives on `<`."""

    def __init__(self) -> None:
        self._state: StreamGuardState = "NORMAL"
        self._seen_non_whitespace = False
        self._hold_buf = ""
        self._captured = ""
        self._think_buf = ""
        self._think_close_tail = ""
        self._trim_leading_newlines_after_think = False
        self._suppressed_reason: Literal["dsml", "stub"] | None = None

    @property
    def is_suppressed(self) -> bool:
        return self._state == "SUPPRESSED"

    @property
    def is_in_think(self) -> bool:
        return self._state == "IN_THINK"

    @property
    def captured_markup(self) -> str:
        return self._captured

    @property
    def captured_thinking(self) -> str:
        return self._think_buf

    @property
    def reason(self) -> Literal["dsml", "stub"] | None:
        return self._suppressed_reason

    def push(self, chunk: str) -> str:
        if not chunk:
            return ""
        out_parts: list[str] = []

        for ch in chunk:
            if self._state == "SUPPRESSED":
                self._captured += ch
                continue

            if self._state == "IN_THINK":
                self._think_close_tail += ch
                if len(self._think_close_tail) > len(THINK_CLOSE_LOWER):
                    excess = len(self._think_close_tail) - len(THINK_CLOSE_LOWER)
                    self._think_buf += self._think_close_tail[:excess]
                    self._think_close_tail = self._think_close_tail[excess:]
                if self._think_close_tail.lower() == THINK_CLOSE_LOWER:
                    self._think_close_tail = ""
                    self._state = "NORMAL"
                    self._trim_leading_newlines_after_think = True
                continue

            if self._state == "MAYBE_STUB":
                self._hold_buf += ch
                if any(self._hold_buf.startswith(p) for p in STUB_PREFIXES):
                    self._state = "SUPPRESSED"
                    self._suppressed_reason = "stub"
                    self._captured += self._hold_buf
                    self._hold_buf = ""
                    continue
                if any(p.startswith(self._hold_buf) for p in STUB_PREFIXES):
                    continue
                out_parts.append(self._hold_buf)
                self._hold_buf = ""
                self._state = "NORMAL"
                self._seen_non_whitespace = True
                continue

            if self._state == "MAYBE_TAG":
                if ch == "<":
                    out_parts.append(self._hold_buf)
                    self._hold_buf = "<"
                    continue
                self._hold_buf += ch
                lower = self._hold_buf.lower()

                if lower == THINK_OPEN_LOWER:
                    self._state = "IN_THINK"
                    self._hold_buf = ""
                    self._think_close_tail = ""
                    continue

                if any(lower.startswith(p) for p in SUSPECT_TAG_PREFIXES_LOWER):
                    self._state = "SUPPRESSED"
                    self._suppressed_reason = "dsml"
                    self._captured += self._hold_buf
                    self._hold_buf = ""
                    continue

                if THINK_OPEN_LOWER.startswith(lower) or any(
                    p.startswith(lower) for p in SUSPECT_TAG_PREFIXES_LOWER
                ):
                    continue

                # Benign `<` sequence (e.g. `x < 10`, `a<b`) -> emit immediately
                out_parts.append(self._hold_buf)
                self._hold_buf = ""
                self._state = "NORMAL"
                self._seen_non_whitespace = True
                continue

            # NORMAL state
            if self._trim_leading_newlines_after_think:
                if ch in ("\n", "\r"):
                    continue
                self._trim_leading_newlines_after_think = False

            if ch == "<":
                self._state = "MAYBE_TAG"
                self._hold_buf = "<"
                continue

            if not self._seen_non_whitespace and ch == "[":
                self._state = "MAYBE_STUB"
                self._hold_buf = "["
                continue

            if not self._seen_non_whitespace and not ch.isspace():
                self._seen_non_whitespace = True
            out_parts.append(ch)

        return "".join(out_parts)

    def flush(self) -> str:
        """Flush benign trailing `<` or `[` while discarding truncated leaked tag headers."""
        if self._state == "MAYBE_TAG":
            buf = self._hold_buf
            self._hold_buf = ""
            self._state = "NORMAL"
            if re.match(r"^<[|｜]+", buf, flags=re.IGNORECASE):
                self._captured += buf
                self._suppressed_reason = "dsml"
                return ""
            return buf
        if self._state == "MAYBE_STUB":
            buf = self._hold_buf
            self._hold_buf = ""
            self._state = "NORMAL"
            if buf.startswith("[已执行") or buf.startswith("[tool_stub"):
                self._captured += buf
                self._suppressed_reason = "stub"
                return ""
            return buf
        return ""


_INVOKE_RE = re.compile(
    r'<[|｜]+DSML[|｜]+\s*invoke\s+name="([^"]+)"\s*>([\s\S]*?)</[|｜]+DSML[|｜]+\s*invoke>',
    re.IGNORECASE,
)
_PARAM_RE = re.compile(
    r'<[|｜]+DSML[|｜]+\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>([\s\S]*?)</[|｜]+DSML[|｜]+\s*parameter>',
    re.IGNORECASE,
)


def parse_leaked_dsml_tool_calls(raw: str) -> list[ToolCall]:
    """Deterministically rescue leaked DeepSeek DSML tool markup into canonical ToolCalls."""
    if not has_dsml_markup(raw):
        return []
    rescued: list[ToolCall] = []
    ts = int(time.time() * 1000)

    for idx, inv in enumerate(_INVOKE_RE.finditer(raw)):
        tool_name = inv.group(1).strip()
        body = inv.group(2) or ""
        if not tool_name:
            continue
        args_obj: dict[str, object] = {}
        for pm in _PARAM_RE.finditer(body):
            key = pm.group(1).strip()
            is_str_flag = pm.group(2)
            val_raw = (pm.group(3) or "").strip()
            if not key:
                continue
            if is_str_flag == "false":
                try:
                    args_obj[key] = json.loads(val_raw)
                except json.JSONDecodeError:
                    args_obj[key] = val_raw
            else:
                args_obj[key] = val_raw

        rescued.append(
            ToolCall(
                id=f"call_dsml_rescue_{idx}_{ts:x}",
                name=tool_name,
                arguments=args_obj,
                raw_arguments=json.dumps(args_obj, ensure_ascii=False),
            )
        )
    return rescued


def flatten_tool_history_for_plain_text_fallback(
    messages: Sequence[CanonicalMessage],
) -> list[CanonicalMessage]:
    """Safely collapse tool history into plain-text facts when proxies reject `tool_choice=none`."""
    out: list[CanonicalMessage] = []
    collected_facts: list[str] = []

    def flush_facts() -> None:
        if not collected_facts:
            return
        out.append(
            CanonicalMessage(
                role="user",
                content=(
                    "[Verified tool results — synthesize the final answer directly "
                    "without emitting tool calls or XML tags]\n"
                    + "\n".join(collected_facts)
                ),
            )
        )
        collected_facts.clear()

    for m in messages:
        text = m.content if isinstance(m.content, str) else ""
        if m.role == "tool":
            summary = (m.pruned_stub or text).strip()[:600]
            if summary:
                collected_facts.append(f"- {m.name or 'tool'}: {summary}")
            continue
        if m.role == "assistant" and m.tool_calls:
            clean = strip_leaked_internal_markup(text)
            if clean:
                collected_facts.append(f"- note: {clean[:300]}")
            continue
        flush_facts()
        out.append(CanonicalMessage(role=m.role, content=m.content))

    flush_facts()
    return out


def append_harness_steering_note(messages: list[CanonicalMessage], note: str) -> None:
    """Inject internal directives WITHOUT breaking intra-turn reasoning chains."""
    trimmed = (note or "").strip()
    if not trimmed:
        return
    if messages:
        last = messages[-1]
        if last.role == "tool" and isinstance(last.content, str):
            last.content = f"{last.content}\n\n{trimmed}"
            return
        if last.role == "user":
            if isinstance(last.content, str):
                last.content = f"{last.content}\n\n{trimmed}"
                return
            if isinstance(last.content, list):
                last.content = [*last.content, TextPart(text=f"\n\n{trimmed}")]
                return
    messages.append(CanonicalMessage(role="user", content=trimmed))
