"""Event-Sourced Turn Transaction Checkpointer (`call_id`-Granular Idempotent Interrupt/Resume).

Solves the parallel tool interruption bug in naive snapshot frameworks:
- Tracks every individual `call_id` inside a parallel tool batch (`pending`, `completed`,
  `awaiting_approval`, `rejected`) along with its cached result.
- When resuming after human approval (even across process restarts via `FileCheckpointStore`),
  already-completed side-effect tools are NEVER re-executed; only pending/approved calls run.
- Supports nested Subagent interrupt bubbling (`child_checkpoint_id` + `call_path`) and
  time-travel replay via `parent_checkpoint_id`.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from .stores.memory import CheckpointStore, MemoryCheckpointStore
from .types import (
    CanonicalMessage,
    CompactedSummary,
    InterruptRequest,
    SessionFact,
    ToolExecutionResult,
    TurnRecord,
    UsageStats,
)

ToolBatchStatus = Literal["pending", "completed", "awaiting_approval", "rejected"]


class ToolCallState(BaseModel):
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = "{}"
    status: ToolBatchStatus = "pending"
    result: ToolExecutionResult | None = None
    interrupt: InterruptRequest | None = None
    child_checkpoint_id: str | None = None


class TurnCheckpoint(BaseModel):
    checkpoint_id: str = Field(default_factory=lambda: f"cp_{uuid.uuid4().hex[:12]}")
    parent_checkpoint_id: str | None = None
    session_id: str
    turn_index: int = 1
    step: int = 1
    user_prompt: str = ""
    status: Literal["in_progress", "interrupted", "completed"] = "in_progress"
    messages: list[CanonicalMessage] = Field(default_factory=list)
    pending_batch: list[ToolCallState] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    artifact_refs: list[str] = Field(default_factory=list)
    compacted_summary: CompactedSummary | None = None
    session_facts: list[SessionFact] = Field(default_factory=list)
    conversation: list[TurnRecord] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)


class CheckpointManager:
    def __init__(self, store: CheckpointStore | None = None) -> None:
        self._store: CheckpointStore = store or MemoryCheckpointStore()

    @property
    def store(self) -> CheckpointStore:
        return self._store

    async def save(self, cp: TurnCheckpoint) -> str:
        await self._store.save(cp.checkpoint_id, cp.model_dump(mode="json"))
        return cp.checkpoint_id

    async def load(self, checkpoint_id: str) -> TurnCheckpoint | None:
        raw = await self._store.load(checkpoint_id)
        if not raw:
            return None
        return TurnCheckpoint.model_validate(raw)

    async def latest_for_session(self, session_id: str) -> TurnCheckpoint | None:
        raw = await self._store.latest_for_session(session_id)
        if not raw:
            return None
        return TurnCheckpoint.model_validate(raw)
