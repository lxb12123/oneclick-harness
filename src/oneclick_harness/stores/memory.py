"""Pluggable Session, Artifact, Budget, and Fail-Open Memory Stores."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger("oneclick_harness.stores")


# ---------------- Artifact Store (Bulky Tool Output Offloading) ----------------


@dataclass
class StoredArtifact:
    artifact_id: str
    tool_name: str
    content: str
    content_type: str  # "json" | "text"
    char_count: int
    estimated_tokens: int
    created_at: float = field(default_factory=time.time)


@runtime_checkable
class ArtifactStore(Protocol):
    async def put(self, artifact: StoredArtifact) -> str: ...
    async def get(self, artifact_id: str) -> StoredArtifact | None: ...


class MemoryArtifactStore:
    def __init__(self, max_items: int = 256) -> None:
        self._items: dict[str, StoredArtifact] = {}
        self._max_items = max(16, max_items)

    async def put(self, artifact: StoredArtifact) -> str:
        if len(self._items) >= self._max_items:
            oldest = next(iter(self._items))
            self._items.pop(oldest, None)
        self._items[artifact.artifact_id] = artifact
        return artifact.artifact_id

    async def get(self, artifact_id: str) -> StoredArtifact | None:
        return self._items.get(artifact_id)


class FileArtifactStore:
    """Atomic disk-backed ArtifactStore surviving process restarts."""

    def __init__(self, directory: str | Path) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, artifact_id: str) -> Path:
        safe = "".join(c for c in artifact_id if c.isalnum() or c in ("_", "-"))
        return self._dir / f"{safe}.json"

    async def put(self, artifact: StoredArtifact) -> str:
        path = self._path(artifact.artifact_id)
        tmp = path.with_suffix(".tmp")
        payload = {
            "artifact_id": artifact.artifact_id,
            "tool_name": artifact.tool_name,
            "content": artifact.content,
            "content_type": artifact.content_type,
            "char_count": artifact.char_count,
            "estimated_tokens": artifact.estimated_tokens,
            "created_at": artifact.created_at,
        }
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return artifact.artifact_id

    async def get(self, artifact_id: str) -> StoredArtifact | None:
        path = self._path(artifact_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return StoredArtifact(**data)
        except Exception:
            return None


# ---------------- Session / Checkpoint Store ----------------


@runtime_checkable
class CheckpointStore(Protocol):
    async def save(self, checkpoint_id: str, data: dict[str, Any]) -> None: ...
    async def load(self, checkpoint_id: str) -> dict[str, Any] | None: ...
    async def latest_for_session(self, session_id: str) -> dict[str, Any] | None: ...


class MemoryCheckpointStore:
    def __init__(self) -> None:
        self._by_id: dict[str, dict[str, Any]] = {}
        self._latest_by_session: dict[str, str] = {}

    async def save(self, checkpoint_id: str, data: dict[str, Any]) -> None:
        self._by_id[checkpoint_id] = data
        sid = data.get("session_id")
        if isinstance(sid, str) and sid:
            self._latest_by_session[sid] = checkpoint_id

    async def load(self, checkpoint_id: str) -> dict[str, Any] | None:
        return self._by_id.get(checkpoint_id)

    async def latest_for_session(self, session_id: str) -> dict[str, Any] | None:
        cid = self._latest_by_session.get(session_id)
        return self._by_id.get(cid) if cid else None


class FileCheckpointStore:
    """Atomic JSON file checkpointer enabling cross-process Interrupt/Resume & Crash Recovery."""

    def __init__(self, directory: str | Path) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _cp_path(self, checkpoint_id: str) -> Path:
        safe = "".join(c for c in checkpoint_id if c.isalnum() or c in ("_", "-"))
        return self._dir / f"cp_{safe}.json"

    def _session_index_path(self, session_id: str) -> Path:
        safe = "".join(c for c in session_id if c.isalnum() or c in ("_", "-"))
        return self._dir / f"session_{safe}.latest"

    async def save(self, checkpoint_id: str, data: dict[str, Any]) -> None:
        path = self._cp_path(checkpoint_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

        sid = data.get("session_id")
        if isinstance(sid, str) and sid:
            idx_path = self._session_index_path(sid)
            idx_tmp = idx_path.with_suffix(".tmp")
            idx_tmp.write_text(checkpoint_id, encoding="utf-8")
            idx_tmp.replace(idx_path)

    async def load(self, checkpoint_id: str) -> dict[str, Any] | None:
        path = self._cp_path(checkpoint_id)
        if not path.is_file():
            return None
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else None
        except Exception:
            return None

    async def latest_for_session(self, session_id: str) -> dict[str, Any] | None:
        idx_path = self._session_index_path(session_id)
        if not idx_path.is_file():
            return None
        cid = idx_path.read_text(encoding="utf-8").strip()
        return await self.load(cid) if cid else None


# ---------------- Fail-Open Long-Term Memory Store ----------------


@runtime_checkable
class MemoryBackend(Protocol):
    async def recall(self, user_id: str, query: str, limit: int = 6) -> list[str]: ...
    async def remember(self, user_id: str, facts: list[str]) -> None: ...


class FileMemoryBackend:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _read_all(self) -> dict[str, list[str]]:
        if not self._path.is_file():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    async def recall(self, user_id: str, query: str, limit: int = 6) -> list[str]:
        all_mem = self._read_all()
        items = all_mem.get(user_id, [])
        return items[-limit:]

    async def remember(self, user_id: str, facts: list[str]) -> None:
        all_mem = self._read_all()
        existing = all_mem.get(user_id, [])
        merged = list(dict.fromkeys([*existing, *[f.strip() for f in facts if f.strip()]]))
        all_mem[user_id] = merged[-50:]
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_mem, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path)


class FailOpenMemoryManager:
    """Wraps any MemoryBackend with strict fail-open semantics: outages NEVER crash the loop."""

    def __init__(self, backend: MemoryBackend | None = None, timeout_seconds: float = 2.0) -> None:
        self._backend = backend
        self._timeout = timeout_seconds

    async def safe_recall(self, user_id: str, query: str, limit: int = 6) -> list[str]:
        if self._backend is None:
            return []
        try:
            return await asyncio.wait_for(
                self._backend.recall(user_id, query, limit=limit),
                timeout=self._timeout,
            )
        except Exception as exc:
            logger.debug("FailOpenMemoryManager recall degraded silently: %s", exc)
            return []

    async def safe_remember(self, user_id: str, facts: list[str]) -> None:
        if self._backend is None or not facts:
            return
        try:
            await asyncio.wait_for(
                self._backend.remember(user_id, facts),
                timeout=self._timeout,
            )
        except Exception as exc:
            logger.debug("FailOpenMemoryManager remember degraded silently: %s", exc)


# ---------------- Pluggable Budget & Concurrency Lease Store ----------------


@dataclass
class BudgetLease:
    lease_id: str
    allowed: bool
    reason: str = ""
    soft_cap_degrade: bool = False
    remaining_usd: float | None = None


@runtime_checkable
class BudgetStore(Protocol):
    async def reserve(
        self,
        *,
        tenant_id: str,
        estimated_usd: float,
        max_concurrency: int,
        max_rpm: int,
        budget_limit_usd: float | None,
        soft_cap_ratio: float = 0.85,
    ) -> BudgetLease: ...

    async def settle(self, lease_id: str, actual_usd: float) -> None: ...


class MemoryBudgetStore:
    """In-process atomic lease store matching Postgres/Redis reserve-settle RPC semantics."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._inflight: dict[str, set[str]] = {}
        self._rpm_window: dict[str, list[float]] = {}
        self._spent_usd: dict[str, float] = {}
        self._reserved_usd: dict[str, float] = {}
        self._lease_meta: dict[str, tuple[str, float]] = {}

    async def reserve(
        self,
        *,
        tenant_id: str,
        estimated_usd: float,
        max_concurrency: int = 4,
        max_rpm: int = 60,
        budget_limit_usd: float | None = None,
        soft_cap_ratio: float = 0.85,
    ) -> BudgetLease:
        async with self._lock:
            now = time.time()
            active = self._inflight.setdefault(tenant_id, set())
            if max_concurrency > 0 and len(active) >= max_concurrency:
                return BudgetLease(
                    lease_id="",
                    allowed=False,
                    reason=f"CONCURRENCY_LIMIT ({len(active)}/{max_concurrency})",
                )

            stamps = [t for t in self._rpm_window.get(tenant_id, []) if now - t < 60.0]
            self._rpm_window[tenant_id] = stamps
            if max_rpm > 0 and len(stamps) >= max_rpm:
                return BudgetLease(
                    lease_id="",
                    allowed=False,
                    reason=f"RATE_LIMITED ({len(stamps)}/{max_rpm} rpm)",
                )

            spent = self._spent_usd.get(tenant_id, 0.0)
            reserved = self._reserved_usd.get(tenant_id, 0.0)
            soft_degrade = False
            remaining: float | None = None

            if budget_limit_usd is not None and budget_limit_usd > 0:
                projected = spent + reserved + max(0.0, estimated_usd)
                if projected > budget_limit_usd:
                    return BudgetLease(
                        lease_id="",
                        allowed=False,
                        reason=f"BUDGET_EXCEEDED (${spent + reserved:.4f}/${budget_limit_usd:.2f})",
                        remaining_usd=max(0.0, budget_limit_usd - spent - reserved),
                    )
                remaining = max(0.0, budget_limit_usd - projected)
                if (spent + reserved) / budget_limit_usd >= soft_cap_ratio:
                    soft_degrade = True

            lease_id = f"lease_{uuid.uuid4().hex[:12]}"
            active.add(lease_id)
            stamps.append(now)
            self._reserved_usd[tenant_id] = reserved + max(0.0, estimated_usd)
            self._lease_meta[lease_id] = (tenant_id, max(0.0, estimated_usd))
            return BudgetLease(
                lease_id=lease_id,
                allowed=True,
                soft_cap_degrade=soft_degrade,
                remaining_usd=remaining,
            )

    async def settle(self, lease_id: str, actual_usd: float) -> None:
        if not lease_id:
            return
        async with self._lock:
            meta = self._lease_meta.pop(lease_id, None)
            if not meta:
                return
            tenant_id, est = meta
            if tenant_id in self._inflight:
                self._inflight[tenant_id].discard(lease_id)
            self._reserved_usd[tenant_id] = max(0.0, self._reserved_usd.get(tenant_id, 0.0) - est)
            self._spent_usd[tenant_id] = self._spent_usd.get(tenant_id, 0.0) + max(0.0, actual_usd)
