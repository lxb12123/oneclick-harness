"""Scoped Subagent Delegator: Isolated Context + Budget Slicing + Economy Routing + Interrupt Bubbling."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from ..tools.registry import RegisteredTool
from ..types import InterruptRequest, RunResult, ToolSpec


@dataclass
class BudgetSlice:
    """Mutable parent budget pool supporting atomic child slicing and unused-remainder refund."""

    max_steps: int
    max_usd: float | None = None
    used_steps: int = 0
    used_usd: float = 0.0

    @property
    def remaining_steps(self) -> int:
        return max(0, self.max_steps - self.used_steps)

    @property
    def remaining_usd(self) -> float | None:
        if self.max_usd is None:
            return None
        return max(0.0, round(self.max_usd - self.used_usd, 8))

    def carve(self, requested_steps: int, requested_usd: float | None = None) -> BudgetSlice:
        child_steps = min(max(1, requested_steps), max(1, self.remaining_steps))
        child_usd: float | None = None
        if self.max_usd is not None:
            rem = self.remaining_usd or 0.0
            child_usd = min(rem, requested_usd) if requested_usd is not None else round(rem * 0.5, 8)
            self.used_usd = round(self.used_usd + child_usd, 8)
        elif requested_usd is not None:
            child_usd = requested_usd
        return BudgetSlice(max_steps=child_steps, max_usd=child_usd)

    def refund_unused(self, child: BudgetSlice) -> None:
        """Return unspent USD slice back to parent budget pool cleanly."""
        if self.max_usd is not None and child.max_usd is not None:
            unspent = max(0.0, child.max_usd - child.used_usd)
            self.used_usd = max(0.0, round(self.used_usd - unspent, 8))


class SubagentInterruptBubble(Exception):
    """Signals that a child subagent paused on an Interrupt and must bubble up cleanly to parent."""

    def __init__(
        self,
        *,
        child_checkpoint_id: str,
        interrupts: list[InterruptRequest],
        child_budget_slice: BudgetSlice,
    ) -> None:
        super().__init__("Subagent interrupted awaiting human approval")
        self.child_checkpoint_id = child_checkpoint_id
        self.interrupts = interrupts
        self.child_budget_slice = child_budget_slice


SubagentRunnerFactory = Callable[..., Any]


def create_subagent_tool(
    *,
    run_child_fn: SubagentRunnerFactory,
    parent_budget: BudgetSlice,
    max_depth: int = 2,
    current_depth: int = 0,
    allowed_tool_names: Sequence[str] | None = None,
    output_schema: type[BaseModel] | None = None,
    default_tier: Literal["economy", "primary"] = "economy",
) -> RegisteredTool:
    """Create the built-in `delegate_subagent` tool with budget slicing & economy model routing."""

    async def _execute(args: dict[str, Any]) -> Any:
        if current_depth >= max_depth:
            return json.dumps(
                {
                    "status": "rejected",
                    "error": f"Subagent recursion depth limit reached ({max_depth}).",
                }
            )
        task = str(args.get("task") or "").strip()
        if not task:
            return json.dumps({"status": "error", "error": "Missing required `task` string."})

        req_steps = int(args.get("max_steps") or 8)
        req_usd = args.get("max_usd")
        tier: Literal["economy", "primary"] = (
            "primary" if args.get("model_tier") == "primary" else default_tier
        )

        child_slice = parent_budget.carve(
            requested_steps=req_steps,
            requested_usd=float(req_usd) if req_usd is not None else None,
        )
        res: RunResult = await run_child_fn(
            task=task,
            budget_slice=child_slice,
            model_tier=tier,
            allowed_tool_names=allowed_tool_names,
            output_schema=output_schema,
            next_depth=current_depth + 1,
        )

        if res.interrupted and res.checkpoint_id:
            raise SubagentInterruptBubble(
                child_checkpoint_id=res.checkpoint_id,
                interrupts=res.interrupts,
                child_budget_slice=child_slice,
            )

        parent_budget.refund_unused(child_slice)
        payload: dict[str, Any] = {
            "status": res.stop_reason,
            "model_used": res.model_used,
            "steps_used": res.steps_executed,
            "cost_usd": res.usage.estimated_cost_usd,
            "summary": res.text,
            "artifact_ids": [
                tr.artifact_id for tr in res.tool_results if tr.artifact_id
            ],
        }
        if res.structured_output is not None:
            payload["structured_output"] = (
                res.structured_output.model_dump()
                if isinstance(res.structured_output, BaseModel)
                else res.structured_output
            )
        return json.dumps(payload, ensure_ascii=False)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Self-contained sub-task to execute inside an isolated empty context.",
            },
            "model_tier": {
                "type": "string",
                "enum": ["economy", "primary"],
                "default": default_tier,
                "description": "Use `economy` (cheapest model) for exploration/search, `primary` for deep synthesis.",
            },
            "max_steps": {
                "type": "integer",
                "default": 8,
                "description": "Maximum tool steps sliced from the parent budget.",
            },
            "max_usd": {
                "type": "number",
                "description": "Optional USD cap sliced from parent budget.",
            },
        },
        "required": ["task"],
    }

    return RegisteredTool(
        spec=ToolSpec(
            name="delegate_subagent",
            description=(
                "Delegate a heavy exploration, research, or multi-step sub-task to an isolated "
                "context subagent with strict step/USD budget limits. Returns only the distilled "
                "conclusion and artifact references without polluting your main context window."
            ),
            parameters=schema,
            concurrency="parallel",
            deferred=False,
            source="subagent",
        ),
        executor=_execute,
    )
