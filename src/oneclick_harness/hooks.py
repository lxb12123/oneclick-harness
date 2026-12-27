"""Typed Lifecycle Hooks & 3-State Deterministic ToolSteering (`Proceed / Guide / Interrupt`)."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from .types import (
    CanonicalMessage,
    ModelRuntimeProfile,
    ModelStepResponse,
    ToolCall,
    ToolExecutionResult,
    ToolSpec,
)

SteeringAction = Literal["proceed", "guide", "interrupt"]


@dataclass(frozen=True)
class Steering:
    """Deterministic 3-state verdict returned by `before_tool_call` hooks."""

    action: SteeringAction = "proceed"
    feedback: str = ""
    reason: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    modified_arguments: dict[str, Any] | None = None

    @classmethod
    def proceed(cls, *, modified_arguments: dict[str, Any] | None = None) -> Steering:
        return cls(action="proceed", modified_arguments=modified_arguments)

    @classmethod
    def guide(cls, feedback: str) -> Steering:
        return cls(action="guide", feedback=feedback)

    @classmethod
    def interrupt(
        cls, reason: str, *, payload: dict[str, Any] | None = None
    ) -> Steering:
        return cls(action="interrupt", reason=reason, payload=payload or {})


@dataclass
class HookContext:
    session_id: str
    step: int
    profile: ModelRuntimeProfile
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BeforeModelEvent:
    ctx: HookContext
    messages: list[CanonicalMessage]
    tools: list[ToolSpec]


@dataclass
class AfterModelEvent:
    ctx: HookContext
    response: ModelStepResponse


@dataclass
class BeforeToolEvent:
    ctx: HookContext
    call: ToolCall
    spec: ToolSpec | None
    approved_call_ids: set[str] = field(default_factory=set)


@dataclass
class AfterToolEvent:
    ctx: HookContext
    call: ToolCall
    result: ToolExecutionResult


class Hook:
    """Base class for composable lifecycle hooks (Strands-style clean interface)."""

    async def before_invocation(self, ctx: HookContext, prompt: str) -> None:
        return None

    async def after_invocation(self, ctx: HookContext, final_text: str) -> None:
        return None

    async def before_model_call(self, event: BeforeModelEvent) -> None:
        return None

    async def after_model_call(self, event: AfterModelEvent) -> None:
        return None

    async def before_tool_call(self, event: BeforeToolEvent) -> Steering | None:
        return None

    async def after_tool_call(self, event: AfterToolEvent) -> None:
        return None


class ApprovalGateHook(Hook):
    """Built-in hook automatically interrupting tools marked `approval=True` unless pre-approved."""

    async def before_tool_call(self, event: BeforeToolEvent) -> Steering | None:
        if (
            event.spec is not None
            and event.spec.approval_required
            and event.call.id not in event.approved_call_ids
        ):
            return Steering.interrupt(
                reason=f"Approval required before executing tool '{event.call.name}'",
                payload={
                    "tool_name": event.call.name,
                    "arguments": event.call.arguments,
                },
            )
        return None


class DuplicateToolCallGuardHook(Hook):
    """Built-in anti-loop guard migrated from MathField: steers model after repeated identical calls."""

    def __init__(self, max_consecutive: int = 2) -> None:
        self._max_consecutive = max(2, max_consecutive)
        self._last_sig: dict[str, str] = {}
        self._streak: dict[str, int] = {}

    async def before_tool_call(self, event: BeforeToolEvent) -> Steering | None:
        sid = event.ctx.session_id
        sig = f"{event.call.name}:{json.dumps(event.call.arguments, sort_keys=True, ensure_ascii=False)}"
        if self._last_sig.get(sid) == sig:
            self._streak[sid] = self._streak.get(sid, 0) + 1
        else:
            self._last_sig[sid] = sig
            self._streak[sid] = 0

        if self._streak[sid] >= self._max_consecutive:
            return Steering.guide(
                f"Anti-loop steering: you already invoked '{event.call.name}' with identical "
                f"arguments {self._streak[sid] + 1} times. Change parameters, use a different tool, "
                "or synthesize your final answer from existing results."
            )
        return None


async def _call_maybe_async(fn: Callable[..., Any], *args: Any) -> Any:
    res = fn(*args)
    if inspect.isawaitable(res):
        return await res
    return res


class HookRegistry:
    """Manages both class-based Hook plugins and ergonomic decorator hooks (`@agent.before_tool`)."""

    def __init__(self, hooks: list[Hook] | None = None) -> None:
        self._hooks: list[Hook] = list(hooks or [])
        self._before_tool_fns: list[Callable[[BeforeToolEvent], Any]] = []
        self._after_tool_fns: list[Callable[[AfterToolEvent], Any]] = []
        self._before_model_fns: list[Callable[[BeforeModelEvent], Any]] = []
        self._after_model_fns: list[Callable[[AfterModelEvent], Any]] = []

    def add_hook(self, hook: Hook) -> None:
        self._hooks.append(hook)

    def add_before_tool(self, fn: Callable[[BeforeToolEvent], Any]) -> None:
        self._before_tool_fns.append(fn)

    def add_after_tool(self, fn: Callable[[AfterToolEvent], Any]) -> None:
        self._after_tool_fns.append(fn)

    def add_before_model(self, fn: Callable[[BeforeModelEvent], Any]) -> None:
        self._before_model_fns.append(fn)

    def add_after_model(self, fn: Callable[[AfterModelEvent], Any]) -> None:
        self._after_model_fns.append(fn)

    async def emit_before_invocation(self, ctx: HookContext, prompt: str) -> None:
        for h in self._hooks:
            await h.before_invocation(ctx, prompt)

    async def emit_after_invocation(self, ctx: HookContext, final_text: str) -> None:
        for h in self._hooks:
            await h.after_invocation(ctx, final_text)

    async def emit_before_model(self, event: BeforeModelEvent) -> None:
        for h in self._hooks:
            await h.before_model_call(event)
        for fn in self._before_model_fns:
            await _call_maybe_async(fn, event)

    async def emit_after_model(self, event: AfterModelEvent) -> None:
        for h in self._hooks:
            await h.after_model_call(event)
        for fn in self._after_model_fns:
            await _call_maybe_async(fn, event)

    async def evaluate_before_tool(self, event: BeforeToolEvent) -> Steering:
        """Runs all hooks in order; first `interrupt` or `guide` short-circuits immediately."""
        for h in self._hooks:
            verdict = await h.before_tool_call(event)
            if verdict is not None:
                if verdict.modified_arguments is not None:
                    event.call.arguments = verdict.modified_arguments
                if verdict.action != "proceed":
                    return verdict

        for fn in self._before_tool_fns:
            verdict = await _call_maybe_async(fn, event)
            if isinstance(verdict, Steering):
                if verdict.modified_arguments is not None:
                    event.call.arguments = verdict.modified_arguments
                if verdict.action != "proceed":
                    return verdict

        return Steering.proceed()

    async def emit_after_tool(self, event: AfterToolEvent) -> None:
        for h in self._hooks:
            await h.after_tool_call(event)
        for fn in self._after_tool_fns:
            await _call_maybe_async(fn, event)
