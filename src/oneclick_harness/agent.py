"""One-Line Zero-Config `Agent` Facade for OneClick Harness.

Examples:
    # 1. One-line zero-config start:
    agent = Agent("deepseek-flash", api_key="sk-...")
    res = agent.run_sync("Analyze this problem")

    # 2. Drop in a folder of Python tools + mcp.json + SKILL.md:
    agent = Agent("claude-sonnet-4", api_key="sk-ant-...", scan="./my_tools")

    # 3. Full production stack in 5 lines:
    agent = Agent(
        "claude-sonnet-4",
        api_key=["sk-ant-1", "sk-ant-2"],
        fallbacks=["deepseek-flash", "gemini-2.5-pro"],
        scan="./my_tools",
        subagent=True,
        checkpoint="./.state",
    )
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from .adapters.base import ModelAdapter
from .catalog.live_registry import LiveModelCatalog, global_model_catalog
from .checkpoint import CheckpointManager
from .context.engine import AdaptiveContextBudget, resolve_adaptive_budget
from .hooks import (
    AfterModelEvent,
    AfterToolEvent,
    ApprovalGateHook,
    BeforeModelEvent,
    BeforeToolEvent,
    DuplicateToolCallGuardHook,
    Hook,
    HookRegistry,
)
from .loop import HarnessLoop
from .mcp.client import MCPClient, MCPServerConfig
from .protocols.drivers import infer_default_model_from_key
from .router.failover import FailoverRouter, KeyHealthRegistry, RouteEndpoint, resolve_env_api_key
from .stores.memory import (
    ArtifactStore,
    BudgetStore,
    CheckpointStore,
    FailOpenMemoryManager,
    FileArtifactStore,
    FileCheckpointStore,
    FileMemoryBackend,
    MemoryArtifactStore,
    MemoryBackend,
    MemoryCheckpointStore,
)
from .subagent.delegator import BudgetSlice, create_subagent_tool
from .tools.registry import ToolRegistry
from .tools.scanner import DiscoveredSkill, ScanReport, scan_workspace_extensions
from .types import (
    ImagePart,
    ModelRuntimeProfile,
    RunResult,
    StreamEvent,
    ThinkingMode,
)


def _normalize_keys(api_key: str | Sequence[str] | None) -> list[str]:
    if api_key is None:
        return []
    if isinstance(api_key, str):
        return [k.strip() for k in api_key.split(",") if k.strip()]
    return [str(k).strip() for k in api_key if str(k).strip()]


def _coerce_endpoint(
    spec: str | RouteEndpoint | ModelAdapter | dict[str, Any],
    *,
    fallback_keys: Sequence[str] = (),
    base_url: str = "",
    catalog: LiveModelCatalog | None = None,
) -> RouteEndpoint:
    if isinstance(spec, RouteEndpoint):
        return spec
    if isinstance(spec, ModelAdapter):
        return RouteEndpoint(
            model=spec.profile.model,
            profile=spec.profile,
            adapter_override=spec,
        )
    if isinstance(spec, dict):
        return RouteEndpoint(
            model=str(spec["model"]),
            api_keys=_normalize_keys(spec.get("api_key") or spec.get("api_keys")),
            base_url=str(spec.get("base_url") or ""),
        )
    model_str = str(spec).strip()
    keys = list(fallback_keys)
    if not keys:
        env_k = resolve_env_api_key(model_str, base_url)
        if env_k:
            keys = [env_k]
    return RouteEndpoint(model=model_str, api_keys=keys, base_url=base_url)


class Agent:
    """One-line drop-in Agent powered by the full 8-box OneClick Harness runtime."""

    def __init__(
        self,
        model: str | RouteEndpoint | ModelAdapter | None = None,
        *,
        api_key: str | Sequence[str] | None = None,
        base_url: str = "",
        system_prompt: str = "You are a helpful, precise, and reliable AI assistant.",
        tools: Sequence[Any] = (),
        scan: str | Path | Sequence[str | Path] | None = None,
        auto_expose_unmarked: bool = False,
        mcp_servers: Sequence[MCPServerConfig] = (),
        fallbacks: Sequence[str | RouteEndpoint | ModelAdapter | dict[str, Any]] = (),
        hooks: Sequence[Hook] = (),
        subagent: bool = False,
        subagent_max_depth: int = 2,
        checkpoint: str | Path | CheckpointStore | None = None,
        artifacts: str | Path | ArtifactStore | None = None,
        memory: str | Path | MemoryBackend | FailOpenMemoryManager | None = None,
        budget_store: BudgetStore | None = None,
        budget_limit_usd: float | None = None,
        max_steps: int = 24,
        max_core_tools: int | None = None,
        max_tool_concurrency: int = 6,
        thinking: ThinkingMode = "default",
        commit_tool_name: str | None = None,
        catalog: LiveModelCatalog | None = None,
        key_health: KeyHealthRegistry | None = None,
    ) -> None:
        keys = _normalize_keys(api_key)
        resolved_model: str | RouteEndpoint | ModelAdapter
        if model is None:
            resolved_model = infer_default_model_from_key(keys[0] if keys else "")
        else:
            resolved_model = model

        self._catalog = catalog or global_model_catalog
        primary_ep = _coerce_endpoint(
            resolved_model, fallback_keys=keys, base_url=base_url, catalog=self._catalog
        )
        fallback_eps = [
            _coerce_endpoint(fb, catalog=self._catalog) for fb in fallbacks
        ]
        self._router = FailoverRouter(
            primary_ep,
            fallback_eps,
            health=key_health,
            catalog=self._catalog,
        )
        self._profile = self._router.primary_profile

        # Stores
        if isinstance(checkpoint, (str, Path)):
            cp_store: CheckpointStore = FileCheckpointStore(checkpoint)
        elif checkpoint is not None:
            cp_store = checkpoint
        else:
            cp_store = MemoryCheckpointStore()
        self._checkpointer = CheckpointManager(cp_store)

        if isinstance(artifacts, (str, Path)):
            self._artifact_store: ArtifactStore = FileArtifactStore(artifacts)
        elif artifacts is not None:
            self._artifact_store = artifacts
        else:
            self._artifact_store = MemoryArtifactStore()

        if isinstance(memory, FailOpenMemoryManager):
            self._memory = memory
        elif isinstance(memory, (str, Path)):
            self._memory = FailOpenMemoryManager(FileMemoryBackend(memory))
        elif memory is not None:
            self._memory = FailOpenMemoryManager(memory)
        else:
            self._memory = FailOpenMemoryManager(None)

        # Tool Registry (Frozen-Core + Deferred Catalog)
        core_cap = max_core_tools or self._profile.recommended_max_core_tools
        self._registry = ToolRegistry(max_core_tools=core_cap)
        self._registry.register_many(tools)

        # One-Click Workspace Scanner (`scan="./my_tools"`)
        self._mcp_configs: list[MCPServerConfig] = list(mcp_servers)
        self._skills: list[DiscoveredSkill] = []
        self._scan_report: ScanReport | None = None
        if scan is not None:
            scan_paths: list[str | Path] = (
                [scan] if isinstance(scan, (str, Path)) else list(scan)
            )
            self._scan_report = scan_workspace_extensions(
                scan_paths, auto_expose_unmarked=auto_expose_unmarked
            )
            for scanned_tool in self._scan_report.tools:
                self._registry.register(scanned_tool)
            self._mcp_configs.extend(self._scan_report.mcp_servers)
            self._skills.extend(self._scan_report.skills)

        self._mcp_clients: list[MCPClient] = []
        self._mcp_connected = False

        # Hooks (Built-in ApprovalGate + Anti-Loop Guard + user hooks)
        self._hooks = HookRegistry(
            [ApprovalGateHook(), DuplicateToolCallGuardHook(), *hooks]
        )

        # Optional Budgeted Scoped Subagent
        self._budget_slice = BudgetSlice(max_steps=max_steps, max_usd=budget_limit_usd)
        self._child_agents: dict[str, Agent] = {}
        self._subagent_enabled = subagent
        self._subagent_max_depth = subagent_max_depth
        if subagent:
            self._register_subagent_tool(current_depth=0)

        self._loop = HarnessLoop(
            router=self._router,
            registry=self._registry,
            hooks=self._hooks,
            checkpointer=self._checkpointer,
            artifact_store=self._artifact_store,
            memory_manager=self._memory,
            budget_store=budget_store,
            skills=self._skills,
            system_prompt=system_prompt,
            max_steps=max_steps,
            max_tool_concurrency=max_tool_concurrency,
            thinking_mode=thinking,
            commit_tool_name=commit_tool_name,
            budget_limit_usd=budget_limit_usd,
            child_resume_handler=self._resume_child_subagent,
        )

    def _register_subagent_tool(self, *, current_depth: int) -> None:
        async def _run_child(
            *,
            task: str,
            budget_slice: BudgetSlice,
            model_tier: Literal["economy", "primary"],
            allowed_tool_names: Sequence[str] | None,
            output_schema: type[BaseModel] | None,
            next_depth: int,
        ) -> RunResult:
            ep = (
                self._router.pick_economy_endpoint()
                if model_tier == "economy"
                else self._router._primary
            )
            child_tools = [
                t
                for t in self._registry.all_tools()
                if t.spec.source != "subagent"
                and (allowed_tool_names is None or t.spec.name in allowed_tool_names)
            ]
            child = Agent(
                ep,
                system_prompt=(
                    "You are a focused subagent executing a bounded sub-task inside an isolated "
                    "context. Return a concise, factual conclusion referencing any artifact IDs."
                ),
                tools=child_tools,
                checkpoint=self._checkpointer.store,
                artifacts=self._artifact_store,
                subagent=(next_depth < self._subagent_max_depth),
                subagent_max_depth=self._subagent_max_depth,
                max_steps=budget_slice.max_steps,
                budget_limit_usd=budget_slice.max_usd,
                catalog=self._catalog,
            )
            res = await child.run(task, stream=False, output_schema=output_schema)
            if res.interrupted and res.checkpoint_id:
                self._child_agents[res.checkpoint_id] = child
            budget_slice.used_steps = res.steps_executed
            budget_slice.used_usd = res.usage.estimated_cost_usd
            return res

        sub_tool = create_subagent_tool(
            run_child_fn=_run_child,
            parent_budget=self._budget_slice,
            max_depth=self._subagent_max_depth,
            current_depth=current_depth,
        )
        self._registry.register(sub_tool)

    async def _resume_child_subagent(
        self, child_checkpoint_id: str, approvals: dict[str, bool], reason: str
    ) -> RunResult:
        child = self._child_agents.get(child_checkpoint_id)
        if child is None:
            # Cross-process fallback: reconstruct lightweight child agent against same checkpointer
            child = Agent(
                self._router._primary,
                tools=[t for t in self._registry.all_tools() if t.spec.source != "subagent"],
                checkpoint=self._checkpointer.store,
                artifacts=self._artifact_store,
                catalog=self._catalog,
            )
        return await child.resume(child_checkpoint_id, approved=True, rejection_reason=reason)

    # ---------------- Introspection & Ergonomic Hook Decorators ----------------

    @property
    def profile(self) -> ModelRuntimeProfile:
        return self._profile

    @property
    def budget(self) -> AdaptiveContextBudget:
        return resolve_adaptive_budget(self._profile)

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def scan_report(self) -> ScanReport | None:
        return self._scan_report

    def before_tool(self, fn: Callable[[BeforeToolEvent], Any]) -> Callable[[BeforeToolEvent], Any]:
        self._hooks.add_before_tool(fn)
        return fn

    def after_tool(self, fn: Callable[[AfterToolEvent], Any]) -> Callable[[AfterToolEvent], Any]:
        self._hooks.add_after_tool(fn)
        return fn

    def before_model(self, fn: Callable[[BeforeModelEvent], Any]) -> Callable[[BeforeModelEvent], Any]:
        self._hooks.add_before_model(fn)
        return fn

    def after_model(self, fn: Callable[[AfterModelEvent], Any]) -> Callable[[AfterModelEvent], Any]:
        self._hooks.add_after_model(fn)
        return fn

    # ---------------- MCP & Catalog Lifecycle ----------------

    async def connect_mcp(self) -> int:
        """Connect all configured/scanned MCP servers into the Frozen-Core Deferred Catalog."""
        if self._mcp_connected or not self._mcp_configs:
            self._mcp_connected = True
            return 0
        count = 0
        for cfg in self._mcp_configs:
            client = MCPClient(cfg)
            self._mcp_clients.append(client)
            tools = await client.discover_tools()
            for t in tools:
                self._registry.register(t, force_deferred=cfg.deferred)
                count += 1
        self._mcp_connected = True
        self._loop._ensure_builtin_tools()
        return count

    async def close(self) -> None:
        for client in self._mcp_clients:
            await client.close()
        self._mcp_clients.clear()
        self._mcp_connected = False

    async def refresh_catalog(self, force: bool = False) -> bool:
        return await self._catalog.refresh(force=force)

    # ---------------- Execution APIs (Async / Sync / Streaming / Resume) ----------------

    async def run(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        user_id: str = "default",
        images: Sequence[ImagePart] = (),
        stream: bool = False,
        output_schema: type[BaseModel] | None = None,
    ) -> RunResult:
        if self._mcp_configs and not self._mcp_connected:
            await self.connect_mcp()
        return await self._loop.run(
            prompt,
            session_id=session_id,
            user_id=user_id,
            images=images,
            stream=stream,
            output_schema=output_schema,
            budget_slice=self._budget_slice,
        )

    def run_sync(self, prompt: str, **kwargs: Any) -> RunResult:
        return asyncio.run(self.run(prompt, **kwargs))

    async def stream(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        user_id: str = "default",
        images: Sequence[ImagePart] = (),
        output_schema: type[BaseModel] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if self._mcp_configs and not self._mcp_connected:
            await self.connect_mcp()
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()

        def _push(ev: StreamEvent) -> None:
            queue.put_nowait(ev)

        async def _worker() -> None:
            try:
                await self._loop.run(
                    prompt,
                    session_id=session_id,
                    user_id=user_id,
                    images=images,
                    stream=True,
                    output_schema=output_schema,
                    budget_slice=self._budget_slice,
                    emit=_push,
                )
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_worker())
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield ev
        finally:
            await task

    async def resume(
        self,
        checkpoint_id: str,
        *,
        approved: bool | None = None,
        approvals: dict[str, bool] | None = None,
        rejection_reason: str = "User rejected this action.",
        stream: bool = False,
        output_schema: type[BaseModel] | None = None,
    ) -> RunResult:
        return await self._loop.resume(
            checkpoint_id,
            approved=approved,
            approvals=approvals,
            rejection_reason=rejection_reason,
            stream=stream,
            output_schema=output_schema,
        )

    def resume_sync(self, checkpoint_id: str, **kwargs: Any) -> RunResult:
        return asyncio.run(self.resume(checkpoint_id, **kwargs))


def create_agent(model: str | RouteEndpoint | ModelAdapter | None = None, **kwargs: Any) -> Agent:
    """Functional alias for `Agent(...)`."""
    return Agent(model, **kwargs)
