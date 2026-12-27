"""Core Harness Execution Loop: Read/Write Concurrency, Idempotent Interrupt/Resume, & Self-Healing."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from .checkpoint import CheckpointManager, ToolCallState, TurnCheckpoint
from .context.artifacts import maybe_offload_tool_output, slice_artifact_content
from .context.engine import (
    build_adaptive_context_messages,
    build_compaction_prompt_messages,
    compute_cache_plan,
    prune_in_loop_tool_messages,
    resolve_adaptive_budget,
    should_trigger_compaction,
)
from .guard import (
    append_harness_steering_note,
    has_dsml_markup,
    parse_leaked_dsml_tool_calls,
    resolve_step_tool_policy,
    strip_leaked_internal_markup,
)
from .hooks import (
    AfterModelEvent,
    AfterToolEvent,
    BeforeModelEvent,
    BeforeToolEvent,
    HookContext,
    HookRegistry,
)
from .router.failover import FailoverRouter
from .stores.memory import (
    ArtifactStore,
    BudgetStore,
    FailOpenMemoryManager,
    MemoryArtifactStore,
)
from .subagent.delegator import BudgetSlice, SubagentInterruptBubble
from .tools.registry import RegisteredTool, ToolRegistry
from .tools.scanner import DiscoveredSkill, format_skills_index
from .types import (
    CanonicalMessage,
    CompactedSummary,
    ImagePart,
    InterruptRequest,
    ModelRuntimeProfile,
    RunResult,
    SessionFact,
    StreamEvent,
    ThinkingMode,
    ToolCall,
    ToolExecutionResult,
    ToolSpec,
    TurnRecord,
)

EventEmitter = Callable[[StreamEvent], None]


class HarnessLoop:
    """Single clean agent loop unifying all 8 architectural subsystems."""

    def __init__(
        self,
        *,
        router: FailoverRouter,
        registry: ToolRegistry,
        hooks: HookRegistry,
        checkpointer: CheckpointManager,
        artifact_store: ArtifactStore | None = None,
        memory_manager: FailOpenMemoryManager | None = None,
        budget_store: BudgetStore | None = None,
        skills: Sequence[DiscoveredSkill] = (),
        system_prompt: str = "",
        max_steps: int = 24,
        max_tool_concurrency: int = 6,
        thinking_mode: ThinkingMode = "default",
        commit_tool_name: str | None = None,
        budget_limit_usd: float | None = None,
        max_concurrency: int = 4,
        max_rpm: int = 60,
        child_resume_handler: Callable[[str, dict[str, bool], str], Any] | None = None,
    ) -> None:
        self._router = router
        self._registry = registry
        self._hooks = hooks
        self._checkpointer = checkpointer
        self._artifacts: ArtifactStore = artifact_store or MemoryArtifactStore()
        self._memory = memory_manager or FailOpenMemoryManager()
        self._budget_store = budget_store
        self._skills: dict[str, DiscoveredSkill] = {s.name: s for s in skills}
        self._system_prompt = system_prompt
        self._max_steps = max(1, max_steps)
        self._tool_sem = asyncio.Semaphore(max(1, max_tool_concurrency))
        self._thinking_mode = thinking_mode
        self._commit_tool_name = commit_tool_name
        self._budget_limit_usd = budget_limit_usd
        self._max_concurrency = max_concurrency
        self._max_rpm = max_rpm
        self._child_resume_handler = child_resume_handler
        self._archived_turns_by_session: dict[str, list[TurnRecord]] = {}

        self._ensure_builtin_tools()

    def _ensure_builtin_tools(self) -> None:
        # 1. Precision Artifact Slicer (`read_artifact`)
        if self._registry.get("read_artifact") is None:
            async def _read_artifact(args: dict[str, Any]) -> str:
                aid = str(args.get("artifact_id") or "").strip()
                art = await self._artifacts.get(aid)
                if art is None:
                    return f"Artifact '{aid}' not found."
                return slice_artifact_content(
                    art,
                    offset=int(args.get("offset") or 0),
                    limit=int(args.get("limit") or 60),
                    json_path=args.get("json_path"),
                    grep=args.get("grep"),
                )

            self._registry.register(
                RegisteredTool(
                    spec=ToolSpec(
                        name="read_artifact",
                        description=(
                            "Inspect a specific slice of an offloaded bulky tool output by line range "
                            "(offset/limit), regex `grep`, or `json_path` without bloating context."
                        ),
                        parameters={
                            "type": "object",
                            "properties": {
                                "artifact_id": {"type": "string"},
                                "offset": {"type": "integer", "default": 0},
                                "limit": {"type": "integer", "default": 60},
                                "json_path": {"type": "string"},
                                "grep": {"type": "string"},
                            },
                            "required": ["artifact_id"],
                        },
                        concurrency="parallel",
                        deferred=False,
                        source="builtin",
                    ),
                    executor=_read_artifact,
                )
            )

        # 2. Frozen-Core Deferred Discovery (`search_tools` + `call_deferred_tool`)
        if self._registry.deferred_specs():
            if self._registry.get("search_tools") is None:
                async def _search_tools(args: dict[str, Any]) -> str:
                    query = str(args.get("query") or "")
                    limit = int(args.get("limit") or 8)
                    hits = self._registry.search_deferred(query, limit=limit)
                    if not hits:
                        return "No deferred tools matched that query."
                    payload = [
                        {
                            "name": s.name,
                            "description": s.description,
                            "parameters": s.parameters,
                            "approval_required": s.approval_required,
                            "server": s.server_name,
                        }
                        for s in hits
                    ]
                    return json.dumps(
                        {
                            "matches": payload,
                            "usage_hint": "Invoke any matched tool via `call_deferred_tool(tool_name=..., arguments={...})`.",
                        },
                        ensure_ascii=False,
                    )

                self._registry.register(
                    RegisteredTool(
                        spec=ToolSpec(
                            name="search_tools",
                            description=(
                                "Search the deferred tool & MCP catalog by keyword. Returns full "
                                "JSON schemas into the tail tool_result without breaking Prompt Cache."
                            ),
                            parameters={
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "limit": {"type": "integer", "default": 8},
                                },
                                "required": ["query"],
                            },
                            concurrency="parallel",
                            deferred=False,
                            source="builtin",
                        ),
                        executor=_search_tools,
                    )
                )

            if self._registry.get("call_deferred_tool") is None:
                async def _call_deferred_placeholder(args: dict[str, Any]) -> str:
                    # Unwrapped & dispatched inside `_execute_batch` so Hooks/Interrupts run on the real target!
                    return "Dispatched via deferred runtime."

                self._registry.register(
                    RegisteredTool(
                        spec=ToolSpec(
                            name="call_deferred_tool",
                            description=(
                                "Invoke a deferred/MCP tool discovered via `search_tools`. "
                                "Arguments are validated against the target tool's JSON Schema."
                            ),
                            parameters={
                                "type": "object",
                                "properties": {
                                    "tool_name": {"type": "string"},
                                    "arguments": {"type": "object", "default": {}},
                                },
                                "required": ["tool_name"],
                            },
                            concurrency="serial",
                            deferred=False,
                            source="builtin",
                        ),
                        executor=_call_deferred_placeholder,
                    )
                )

        # 3. Progressive-Disclosure Skill Loader (`load_skill`)
        if self._skills and self._registry.get("load_skill") is None:
            async def _load_skill(args: dict[str, Any]) -> str:
                name = str(args.get("name") or "").strip()
                skill = self._skills.get(name)
                if not skill:
                    return f"Skill '{name}' not found. Available: {', '.join(self._skills.keys())}"
                return f"# Skill: {skill.name}\n\n{skill.body}"

            self._registry.register(
                RegisteredTool(
                    spec=ToolSpec(
                        name="load_skill",
                        description="Load the full instructions for a skill listed in <available_skills>.",
                        parameters={
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                            "required": ["name"],
                        },
                        concurrency="parallel",
                        deferred=False,
                        source="builtin",
                    ),
                    executor=_load_skill,
                )
            )

        # 4. Archived Turn Verbatim Recall (`read_archived_turn`)
        if self._registry.get("read_archived_turn") is None:
            async def _read_archived_turn(args: dict[str, Any]) -> str:
                sid = str(args.get("_session_id") or "")
                indices = args.get("turn_indices") or []
                turns = self._archived_turns_by_session.get(sid, [])
                by_idx = {t.turn_index: t for t in turns}
                out: list[str] = []
                for raw_i in indices[:4]:
                    try:
                        ti = int(raw_i)
                    except Exception:
                        continue
                    t = by_idx.get(ti)
                    if t:
                        out.append(
                            f"Turn {t.turn_index}:\nUser: {t.user_prompt}\nAssistant: {t.assistant_reply}"
                        )
                return "\n\n".join(out) if out else "Requested turn indices not found in archive."

            self._registry.register(
                RegisteredTool(
                    spec=ToolSpec(
                        name="read_archived_turn",
                        description="Read verbatim messages from archived earlier turns listed in <archived_turn_index>.",
                        parameters={
                            "type": "object",
                            "properties": {
                                "turn_indices": {
                                    "type": "array",
                                    "items": {"type": "integer"},
                                }
                            },
                            "required": ["turn_indices"],
                        },
                        concurrency="parallel",
                        deferred=False,
                        source="builtin",
                    ),
                    executor=_read_archived_turn,
                )
            )

    def _frozen_tool_specs(self, *, has_archived_turns: bool) -> list[ToolSpec]:
        """Frozen top-level tool array — NEVER mutates mid-session so Prompt Cache stays 100% intact."""
        specs = self._registry.core_specs()
        if not has_archived_turns:
            specs = [s for s in specs if s.name != "read_archived_turn"]
        return specs

    async def run(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        user_id: str = "default",
        images: Sequence[ImagePart] = (),
        stream: bool = True,
        output_schema: type[BaseModel] | None = None,
        budget_slice: BudgetSlice | None = None,
        emit: EventEmitter | None = None,
    ) -> RunResult:
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        prior_cp = await self._checkpointer.latest_for_session(sid)
        conversation = list(prior_cp.conversation) if prior_cp else []
        compacted = prior_cp.compacted_summary if prior_cp else None
        session_facts = list(prior_cp.session_facts) if prior_cp else []
        turn_index = (conversation[-1].turn_index + 1) if conversation else 1

        # Fail-open long-term memory recall (outages silently degrade to [])
        recalled_memory = await self._memory.safe_recall(user_id, prompt)

        profile = self._router.primary_profile
        skills_text = format_skills_index(list(self._skills.values()))

        # Ensure deferred built-ins are wired if MCP tools were connected after __init__
        self._ensure_builtin_tools()

        assembled = build_adaptive_context_messages(
            system_prompt=self._system_prompt,
            user_prompt=prompt,
            profile=profile,
            conversation=conversation,
            compacted_summary=compacted,
            session_facts=session_facts,
            user_memory=recalled_memory,
            skills_index_text=skills_text,
            images=images,
        )

        # Proactive Dual-Layer Rolling Compaction before crossing pricing cliff / rot ceiling
        if should_trigger_compaction(assembled):
            new_summary = await self._run_rolling_compaction(
                existing_summary=compacted,
                turns=assembled.turns_eligible_for_compaction,
                facts=session_facts,
                emit=emit,
            )
            if new_summary:
                compacted = new_summary
                assembled = build_adaptive_context_messages(
                    system_prompt=self._system_prompt,
                    user_prompt=prompt,
                    profile=profile,
                    conversation=conversation,
                    compacted_summary=compacted,
                    session_facts=session_facts,
                    user_memory=recalled_memory,
                    skills_index_text=skills_text,
                    images=images,
                )
            else:
                assembled = build_adaptive_context_messages(
                    system_prompt=self._system_prompt,
                    user_prompt=prompt,
                    profile=profile,
                    conversation=conversation,
                    compacted_summary=compacted,
                    session_facts=session_facts,
                    user_memory=recalled_memory,
                    skills_index_text=skills_text,
                    images=images,
                    fallback_archive_only=True,
                )

        self._archived_turns_by_session[sid] = list(assembled.archived_turns)

        cp = TurnCheckpoint(
            parent_checkpoint_id=prior_cp.checkpoint_id if prior_cp else None,
            session_id=sid,
            turn_index=turn_index,
            step=1,
            user_prompt=prompt,
            status="in_progress",
            messages=assembled.messages,
            compacted_summary=compacted,
            session_facts=session_facts,
            conversation=conversation,
        )

        return await self._drive_loop(
            cp=cp,
            requires_vision=bool(images),
            stream=stream,
            output_schema=output_schema,
            budget_slice=budget_slice,
            approved_call_ids=set(),
            rejected_reasons={},
            emit=emit,
        )

    async def resume(
        self,
        checkpoint_id: str,
        *,
        approved: bool | None = None,
        approvals: dict[str, bool] | None = None,
        rejection_reason: str = "User rejected this action.",
        stream: bool = True,
        output_schema: type[BaseModel] | None = None,
        emit: EventEmitter | None = None,
    ) -> RunResult:
        """Resume an interrupted checkpoint across process restarts with strict call_id idempotency."""
        cp = await self._checkpointer.load(checkpoint_id)
        if cp is None:
            return RunResult(
                text="",
                stop_reason="error",
                session_id="",
                error=f"Checkpoint '{checkpoint_id}' not found.",
            )

        approved_ids: set[str] = set()
        rejected_map: dict[str, str] = {}

        for item in cp.pending_batch:
            if item.status != "awaiting_approval":
                continue
            decision: bool | None = None
            if approvals and item.call_id in approvals:
                decision = approvals[item.call_id]
            elif approved is not None:
                decision = approved
            if decision is True:
                approved_ids.add(item.call_id)
            elif decision is False:
                rejected_map[item.call_id] = rejection_reason

        cp.status = "in_progress"
        return await self._drive_loop(
            cp=cp,
            requires_vision=False,
            stream=stream,
            output_schema=output_schema,
            budget_slice=None,
            approved_call_ids=approved_ids,
            rejected_reasons=rejected_map,
            emit=emit,
        )

    async def _drive_loop(
        self,
        *,
        cp: TurnCheckpoint,
        requires_vision: bool,
        stream: bool,
        output_schema: type[BaseModel] | None,
        budget_slice: BudgetSlice | None,
        approved_call_ids: set[str],
        rejected_reasons: dict[str, str],
        emit: EventEmitter | None,
    ) -> RunResult:
        def _emit(ev: StreamEvent) -> None:
            if emit:
                emit(ev)

        lease_id = ""
        soft_cap_degrade = False
        if self._budget_store is not None:
            lease = await self._budget_store.reserve(
                tenant_id=cp.session_id,
                estimated_usd=0.01,
                max_concurrency=self._max_concurrency,
                max_rpm=self._max_rpm,
                budget_limit_usd=self._budget_limit_usd,
            )
            if not lease.allowed:
                return RunResult(
                    text="",
                    stop_reason="budget_exceeded",
                    session_id=cp.session_id,
                    checkpoint_id=cp.checkpoint_id,
                    error=lease.reason,
                )
            lease_id = lease.lease_id
            soft_cap_degrade = lease.soft_cap_degrade

        all_tool_results: list[ToolExecutionResult] = []
        active_profile = self._router.primary_profile
        effective_max_steps = (
            min(self._max_steps, budget_slice.max_steps) if budget_slice else self._max_steps
        )
        effective_usd_cap = (
            budget_slice.max_usd if budget_slice and budget_slice.max_usd is not None else self._budget_limit_usd
        )
        overflow_recovered = False
        has_committed = False
        final_text = ""

        hook_ctx = HookContext(
            session_id=cp.session_id, step=cp.step, profile=active_profile
        )
        await self._hooks.emit_before_invocation(hook_ctx, cp.user_prompt)

        try:
            # Step 0: If resuming a pending interrupted batch, finish it idempotently BEFORE next model step!
            if cp.pending_batch:
                batch_done, batch_results, pending_interrupts = await self._execute_pending_batch(
                    cp=cp,
                    hook_ctx=hook_ctx,
                    approved_call_ids=approved_call_ids,
                    rejected_reasons=rejected_reasons,
                    emit=_emit,
                )
                all_tool_results.extend(batch_results)
                if not batch_done:
                    cp.status = "interrupted"
                    cp_id = await self._checkpointer.save(cp)
                    _emit(
                        StreamEvent(
                            type="interrupt",
                            step=cp.step,
                            data={"checkpoint_id": cp_id, "count": len(pending_interrupts)},
                        )
                    )
                    return RunResult(
                        text="",
                        stop_reason="interrupt",
                        session_id=cp.session_id,
                        checkpoint_id=cp_id,
                        steps_executed=cp.step,
                        usage=cp.usage,
                        tool_results=all_tool_results,
                        interrupts=pending_interrupts,
                        model_used=active_profile.model,
                        provider_used=active_profile.provider,
                    )
                # Batch fully completed -> flush all tool results in exact order & clear batch
                for st in cp.pending_batch:
                    assert st.result is not None
                    cp.messages.append(
                        CanonicalMessage(
                            role="tool",
                            tool_call_id=st.call_id,
                            name=st.tool_name,
                            content=st.result.content,
                            pruned_stub=st.result.pruned_stub,
                            artifact_id=st.result.artifact_id,
                        )
                    )
                    if st.result.artifact_id:
                        cp.artifact_refs.append(st.result.artifact_id)
                cp.pending_batch = []
                cp.step += 1

            while cp.step <= effective_max_steps:
                if budget_slice:
                    budget_slice.used_steps = cp.step
                    budget_slice.used_usd = cp.usage.estimated_cost_usd
                if effective_usd_cap is not None and cp.usage.estimated_cost_usd >= effective_usd_cap:
                    cp.status = "completed"
                    cp_id = await self._checkpointer.save(cp)
                    return RunResult(
                        text=final_text,
                        stop_reason="budget_exceeded",
                        session_id=cp.session_id,
                        checkpoint_id=cp_id,
                        steps_executed=cp.step - 1,
                        usage=cp.usage,
                        tool_results=all_tool_results,
                        model_used=active_profile.model,
                        provider_used=active_profile.provider,
                    )

                budget = resolve_adaptive_budget(active_profile)
                include_all_r = active_profile.reasoning_replay_policy == "verbatim_multi_turn"
                prune_in_loop_tool_messages(
                    cp.messages,
                    high_water_tokens=budget.tool_prune_watermark,
                    extra_overhead_tokens=1_600,
                    include_all_reasoning=include_all_r,
                )

                has_archived = bool(self._archived_turns_by_session.get(cp.session_id))
                frozen_tools = self._frozen_tool_specs(has_archived_turns=has_archived)
                policy = resolve_step_tool_policy(
                    step=cp.step,
                    max_steps=effective_max_steps,
                    all_tools=frozen_tools,
                    has_committed=has_committed,
                    tool_trace_count=len(all_tool_results),
                    commit_tool_name=self._commit_tool_name,
                )
                if policy.inject_converge_hint:
                    append_harness_steering_note(
                        cp.messages,
                        f"(Convergence phase: finalize with `{self._commit_tool_name}` or return the final answer directly.)",
                    )

                hook_ctx.step = cp.step
                hook_ctx.profile = active_profile
                await self._hooks.emit_before_model(
                    BeforeModelEvent(ctx=hook_ctx, messages=cp.messages, tools=policy.tools)
                )

                _emit(StreamEvent(type="stage", step=cp.step, message=f"step_{cp.step}"))

                def _cache_plan_for(
                    prof: ModelRuntimeProfile, _tools: list[ToolSpec] = policy.tools
                ) -> Any:
                    non_def = [i for i, t in enumerate(_tools) if not t.deferred]
                    return compute_cache_plan(
                        prof,
                        estimated_prefix_tokens=2_000,
                        step=cp.step,
                        turn_count=len(cp.conversation),
                        session_id=cp.session_id,
                        last_non_deferred_tool_index=non_def[-1] if non_def else None,
                    )

                step_resp, used_profile = await self._router.complete(
                    messages=cp.messages,
                    tools=policy.tools,
                    tool_choice=policy.tool_choice,
                    stream=stream,
                    thinking_mode=self._thinking_mode,
                    cache_plan_builder=_cache_plan_for,
                    soft_cap_degrade=soft_cap_degrade,
                    requires_vision=requires_vision,
                    on_token=lambda d: _emit(StreamEvent(type="token", step=cp.step, delta=d)),
                    on_thinking=lambda d: _emit(StreamEvent(type="thinking", step=cp.step, delta=d)),
                    on_failover=lambda info: _emit(StreamEvent(type="failover", step=cp.step, data=info)),
                )
                active_profile = used_profile
                hook_ctx.profile = used_profile
                await self._hooks.emit_after_model(
                    AfterModelEvent(ctx=hook_ctx, response=step_resp)
                )

                if not step_resp.ok or step_resp.message is None:
                    # Emergency HTTP 400/413 overflow recovery: emergency prune + compact + retry once
                    if step_resp.context_overflow and not overflow_recovered:
                        overflow_recovered = True
                        pruned_cnt, _ = prune_in_loop_tool_messages(
                            cp.messages, high_water_tokens=0, keep_recent_tools=1
                        )
                        if pruned_cnt > 0:
                            continue
                    cp_id = await self._checkpointer.save(cp)
                    _emit(StreamEvent(type="error", step=cp.step, message=step_resp.error or "Model error"))
                    return RunResult(
                        text="",
                        stop_reason="error",
                        session_id=cp.session_id,
                        checkpoint_id=cp_id,
                        steps_executed=cp.step,
                        usage=cp.usage,
                        tool_results=all_tool_results,
                        model_used=used_profile.model,
                        provider_used=used_profile.provider,
                        error=step_resp.error,
                    )

                cp.usage.add(step_resp.usage)
                if budget_slice:
                    budget_slice.used_usd = cp.usage.estimated_cost_usd

                msg = step_resp.message
                calls = list(msg.tool_calls)
                text_content = msg.content.strip() if isinstance(msg.content, str) else ""
                markup_source = step_resp.captured_markup or text_content

                # Deterministic DSML Rescue
                if not calls and has_dsml_markup(markup_source):
                    rescued = parse_leaked_dsml_tool_calls(markup_source)
                    if rescued:
                        calls = rescued
                        msg.tool_calls = rescued

                # Completion branch (no tool calls)
                if not calls:
                    sanitized = strip_leaked_internal_markup(text_content)
                    if not sanitized and has_dsml_markup(markup_source) and cp.step < effective_max_steps:
                        if step_resp.streamed_tokens > 0:
                            _emit(StreamEvent(type="token_reset", step=cp.step))
                        append_harness_steering_note(
                            cp.messages,
                            "Steering: do not output raw DSML or XML tags. Invoke tools natively or answer directly in plain text.",
                        )
                        cp.step += 1
                        continue

                    final_text = sanitized
                    cp.messages.append(
                        CanonicalMessage(
                            role="assistant",
                            content=final_text,
                            source_provider=used_profile.provider,
                        )
                    )
                    cp.conversation.append(
                        TurnRecord(
                            turn_index=cp.turn_index,
                            user_prompt=cp.user_prompt,
                            assistant_reply=final_text,
                            headline=cp.user_prompt.replace("\n", " ")[:48],
                            tool_summaries=[
                                f"{r.tool_name}:{r.status}" for r in all_tool_results[:6]
                            ],
                        )
                    )
                    cp.status = "completed"
                    cp_id = await self._checkpointer.save(cp)

                    structured = self._parse_structured_output(final_text, output_schema)
                    await self._hooks.emit_after_invocation(hook_ctx, final_text)
                    _emit(StreamEvent(type="done", step=cp.step, message=final_text))
                    return RunResult(
                        text=final_text,
                        stop_reason="completed",
                        session_id=cp.session_id,
                        checkpoint_id=cp_id,
                        steps_executed=cp.step,
                        usage=cp.usage,
                        tool_results=all_tool_results,
                        model_used=used_profile.model,
                        provider_used=used_profile.provider,
                        structured_output=structured,
                    )

                # Tool-call branch: clear pre-tool preamble tokens if streamed
                if step_resp.streamed_tokens > 0:
                    _emit(StreamEvent(type="token_reset", step=cp.step))

                cp.messages.append(
                    CanonicalMessage(
                        role="assistant",
                        content=strip_leaked_internal_markup(text_content) or None,
                        tool_calls=calls,
                        reasoning_content=msg.reasoning_content,
                        reasoning_signature=msg.reasoning_signature,
                        reasoning_details=msg.reasoning_details,
                        source_provider=used_profile.provider,
                    )
                )

                # Initialize call_id-granular pending transaction batch
                cp.pending_batch = [
                    ToolCallState(
                        call_id=c.id,
                        tool_name=c.name,
                        arguments=c.arguments,
                        raw_arguments=c.raw_arguments,
                        status="pending",
                    )
                    for c in calls
                ]

                batch_done, batch_results, pending_interrupts = await self._execute_pending_batch(
                    cp=cp,
                    hook_ctx=hook_ctx,
                    approved_call_ids=set(),
                    rejected_reasons={},
                    emit=_emit,
                )
                all_tool_results.extend(batch_results)
                if any(r.tool_name == self._commit_tool_name and r.status == "ok" for r in batch_results):
                    has_committed = True

                if not batch_done:
                    cp.status = "interrupted"
                    cp_id = await self._checkpointer.save(cp)
                    _emit(
                        StreamEvent(
                            type="interrupt",
                            step=cp.step,
                            data={"checkpoint_id": cp_id, "count": len(pending_interrupts)},
                        )
                    )
                    return RunResult(
                        text="",
                        stop_reason="interrupt",
                        session_id=cp.session_id,
                        checkpoint_id=cp_id,
                        steps_executed=cp.step,
                        usage=cp.usage,
                        tool_results=all_tool_results,
                        interrupts=pending_interrupts,
                        model_used=used_profile.model,
                        provider_used=used_profile.provider,
                    )

                for st in cp.pending_batch:
                    assert st.result is not None
                    cp.messages.append(
                        CanonicalMessage(
                            role="tool",
                            tool_call_id=st.call_id,
                            name=st.tool_name,
                            content=st.result.content,
                            pruned_stub=st.result.pruned_stub,
                            artifact_id=st.result.artifact_id,
                        )
                    )
                    if st.result.artifact_id:
                        cp.artifact_refs.append(st.result.artifact_id)
                cp.pending_batch = []

                # Save incremental crash-recovery checkpoint after every completed tool step!
                await self._checkpointer.save(cp)

                # Final synthesis pass if we just hit max_steps
                if cp.step == effective_max_steps:
                    synth_policy = resolve_step_tool_policy(
                        step=effective_max_steps + 1,
                        max_steps=effective_max_steps,
                        all_tools=frozen_tools,
                    )
                    append_harness_steering_note(
                        cp.messages,
                        "(Tool phase ended. Summarize all verified tool results concisely in plain text without calling tools.)",
                    )
                    synth_resp, used_profile = await self._router.complete(
                        messages=cp.messages,
                        tools=synth_policy.tools,
                        tool_choice=synth_policy.tool_choice,
                        stream=stream,
                        thinking_mode=self._thinking_mode,
                        on_token=lambda d: _emit(StreamEvent(type="token", step=cp.step + 1, delta=d)),
                    )
                    if synth_resp.ok and synth_resp.message and isinstance(synth_resp.message.content, str):
                        cp.usage.add(synth_resp.usage)
                        final_text = strip_leaked_internal_markup(synth_resp.message.content)
                    cp.status = "completed"
                    cp_id = await self._checkpointer.save(cp)
                    return RunResult(
                        text=final_text,
                        stop_reason="max_steps",
                        session_id=cp.session_id,
                        checkpoint_id=cp_id,
                        steps_executed=cp.step,
                        usage=cp.usage,
                        tool_results=all_tool_results,
                        model_used=used_profile.model,
                        provider_used=used_profile.provider,
                    )

                cp.step += 1

            cp_id = await self._checkpointer.save(cp)
            return RunResult(
                text=final_text,
                stop_reason="max_steps",
                session_id=cp.session_id,
                checkpoint_id=cp_id,
                steps_executed=cp.step - 1,
                usage=cp.usage,
                tool_results=all_tool_results,
                model_used=active_profile.model,
                provider_used=active_profile.provider,
            )
        finally:
            if self._budget_store is not None and lease_id:
                await self._budget_store.settle(lease_id, cp.usage.estimated_cost_usd)

    async def _execute_pending_batch(
        self,
        *,
        cp: TurnCheckpoint,
        hook_ctx: HookContext,
        approved_call_ids: set[str],
        rejected_reasons: dict[str, str],
        emit: EventEmitter,
    ) -> tuple[bool, list[ToolExecutionResult], list[InterruptRequest]]:
        """Execute a pending tool batch with read/write concurrency & strict call_id idempotency."""
        executed_results: list[ToolExecutionResult] = []
        pending_interrupts: list[InterruptRequest] = []
        parallel_tasks: list[tuple[ToolCallState, RegisteredTool, ToolCall]] = []
        serial_tasks: list[tuple[ToolCallState, RegisteredTool, ToolCall]] = []

        for st in cp.pending_batch:
            # 1. Already completed in a previous run before interrupt/crash -> SKIP! (Zero duplicate side-effects!)
            if st.status == "completed" and st.result is not None:
                continue

            # 2. Explicitly rejected by human upon resume -> feed clean rejection back to LLM
            if st.call_id in rejected_reasons:
                reason = rejected_reasons[st.call_id]
                st.status = "completed"
                st.result = ToolExecutionResult(
                    call_id=st.call_id,
                    tool_name=st.tool_name,
                    status="rejected",
                    content=f"[Action rejected by human approver]: {reason}",
                    pruned_stub=f"[{st.tool_name} rejected]",
                )
                executed_results.append(st.result)
                continue

            # 3. Nested Subagent interrupt resume!
            if (
                st.status == "awaiting_approval"
                and st.child_checkpoint_id
                and st.call_id in approved_call_ids
                and self._child_resume_handler is not None
            ):
                child_res: RunResult = await self._child_resume_handler(
                    st.child_checkpoint_id, {st.call_id: True}, ""
                )
                if child_res.interrupted and child_res.checkpoint_id:
                    st.child_checkpoint_id = child_res.checkpoint_id
                    pending_interrupts.extend(child_res.interrupts)
                    continue
                payload_str = json.dumps(
                    {
                        "status": child_res.stop_reason,
                        "summary": child_res.text,
                        "model_used": child_res.model_used,
                    },
                    ensure_ascii=False,
                )
                st.status = "completed"
                st.result = ToolExecutionResult(
                    call_id=st.call_id,
                    tool_name=st.tool_name,
                    status="ok",
                    content=payload_str,
                    pruned_stub=f"[{st.tool_name} resumed ok]",
                )
                executed_results.append(st.result)
                continue

            # 4. Unwrap `call_deferred_tool` so deferred MCP tools pass through the EXACT same Hooks & ApprovalGate!
            effective_name = st.tool_name
            effective_args = dict(st.arguments)
            if st.tool_name == "call_deferred_tool":
                effective_name = str(st.arguments.get("tool_name") or "").strip()
                raw_inner = st.arguments.get("arguments")
                effective_args = raw_inner if isinstance(raw_inner, dict) else {}

            reg_tool = self._registry.get(effective_name)
            if reg_tool is None:
                st.status = "completed"
                st.result = ToolExecutionResult(
                    call_id=st.call_id,
                    tool_name=st.tool_name,
                    status="error",
                    content=f"Unknown tool '{effective_name}'. Call `search_tools` to find deferred tools.",
                    pruned_stub=f"[{effective_name} not found]",
                )
                executed_results.append(st.result)
                continue

            # Inject session_id for internal `read_archived_turn`
            if effective_name == "read_archived_turn":
                effective_args["_session_id"] = cp.session_id

            tc_for_hook = ToolCall(
                id=st.call_id,
                name=effective_name,
                arguments=effective_args,
                raw_arguments=json.dumps(effective_args, ensure_ascii=False),
            )
            verdict = await self._hooks.evaluate_before_tool(
                BeforeToolEvent(
                    ctx=hook_ctx,
                    call=tc_for_hook,
                    spec=reg_tool.spec,
                    approved_call_ids=approved_call_ids,
                )
            )
            if verdict.action == "guide":
                st.status = "completed"
                st.result = ToolExecutionResult(
                    call_id=st.call_id,
                    tool_name=st.tool_name,
                    status="guided",
                    content=f"[Harness Steering]: {verdict.feedback}",
                    pruned_stub=f"[{effective_name} guided]",
                )
                executed_results.append(st.result)
                emit(
                    StreamEvent(
                        type="steering",
                        step=cp.step,
                        call_id=st.call_id,
                        tool_name=effective_name,
                        message=verdict.feedback,
                    )
                )
                continue

            if verdict.action == "interrupt":
                req = InterruptRequest(
                    interrupt_id=f"int_{uuid.uuid4().hex[:10]}",
                    call_id=st.call_id,
                    tool_name=effective_name,
                    arguments=tc_for_hook.arguments,
                    reason=verdict.reason,
                    payload=verdict.payload,
                    call_path=[st.call_id],
                )
                st.status = "awaiting_approval"
                st.interrupt = req
                pending_interrupts.append(req)
                continue

            # Proceed -> schedule into parallel read pool or serial write queue
            if reg_tool.spec.concurrency == "parallel":
                parallel_tasks.append((st, reg_tool, tc_for_hook))
            else:
                serial_tasks.append((st, reg_tool, tc_for_hook))

        async def _run_one(
            st: ToolCallState, reg_tool: RegisteredTool, tc: ToolCall
        ) -> None:
            emit(
                StreamEvent(
                    type="tool_start",
                    step=cp.step,
                    call_id=st.call_id,
                    tool_name=tc.name,
                )
            )
            t0 = time.perf_counter()
            async with self._tool_sem:
                try:
                    raw_out, explicit_stub = await asyncio.wait_for(
                        reg_tool.execute(tc.arguments),
                        timeout=reg_tool.spec.timeout_seconds,
                    )
                    inline, stub, art_id = await maybe_offload_tool_output(
                        tool_name=tc.name,
                        content=raw_out,
                        max_inline_tokens=reg_tool.spec.max_inline_tokens,
                        artifact_store=self._artifacts,
                        explicit_stub=explicit_stub,
                    )
                    res = ToolExecutionResult(
                        call_id=st.call_id,
                        tool_name=st.tool_name,
                        status="ok",
                        content=inline,
                        pruned_stub=stub,
                        artifact_id=art_id,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                    )
                    st.status = "completed"
                    st.result = res
                    executed_results.append(res)
                    await self._hooks.emit_after_tool(
                        AfterToolEvent(ctx=hook_ctx, call=tc, result=res)
                    )
                    emit(
                        StreamEvent(
                            type="tool_result",
                            step=cp.step,
                            call_id=st.call_id,
                            tool_name=tc.name,
                            status="ok",
                        )
                    )
                except SubagentInterruptBubble as bubble:
                    st.status = "awaiting_approval"
                    st.child_checkpoint_id = bubble.child_checkpoint_id
                    for child_int in bubble.interrupts:
                        bubbled = child_int.model_copy(
                            update={"call_path": [st.call_id, *child_int.call_path]}
                        )
                        st.interrupt = bubbled
                        pending_interrupts.append(bubbled)
                except Exception as exc:
                    res = ToolExecutionResult(
                        call_id=st.call_id,
                        tool_name=st.tool_name,
                        status="error",
                        content=f"Tool '{tc.name}' error: {exc}",
                        pruned_stub=f"[{tc.name} error]",
                        elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                    )
                    st.status = "completed"
                    st.result = res
                    executed_results.append(res)
                    emit(
                        StreamEvent(
                            type="tool_result",
                            step=cp.step,
                            call_id=st.call_id,
                            tool_name=tc.name,
                            status="error",
                        )
                    )

        # Execute all parallelizable read tools concurrently first
        if parallel_tasks:
            await asyncio.gather(*(_run_one(st, rt, tc) for st, rt, tc in parallel_tasks))

        # Execute write/serial tools strictly in order
        for st, rt, tc in serial_tasks:
            await _run_one(st, rt, tc)

        all_done = all(st.status == "completed" for st in cp.pending_batch) and not pending_interrupts
        return all_done, executed_results, pending_interrupts

    async def _run_rolling_compaction(
        self,
        *,
        existing_summary: CompactedSummary | None,
        turns: Sequence[TurnRecord],
        facts: Sequence[SessionFact],
        emit: EventEmitter | None,
    ) -> CompactedSummary | None:
        if not turns:
            return existing_summary
        prompt_msgs = build_compaction_prompt_messages(
            existing_summary=existing_summary,
            turns_to_compact=turns,
            session_facts=facts,
        )
        if emit:
            emit(StreamEvent(type="compaction", message=f"Compacting {len(turns)} earlier turns"))
        resp, _ = await self._router.complete(
            messages=prompt_msgs,
            tools=(),
            stream=False,
            thinking_mode="off",
        )
        if resp.ok and resp.message and isinstance(resp.message.content, str) and resp.message.content.strip():
            return CompactedSummary(
                covered_up_to_turn=turns[-1].turn_index,
                summary=resp.message.content.strip(),
            )
        return None

    def _parse_structured_output(
        self, text: str, schema: type[BaseModel] | None
    ) -> BaseModel | None:
        if schema is None or not text:
            return None
        try:
            raw = text.strip()
            if raw.startswith("```"):
                raw = raw.strip("`").lstrip("json").strip()
            return schema.model_validate_json(raw)
        except Exception:
            return None
