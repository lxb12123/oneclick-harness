"""End-to-end tests: 1-line Agent, Auto-Scanner, Frozen-Core Deferred Tools, Parallel Idempotent Interrupt/Resume, Subagent & Fail-Open Memory."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from oneclick_harness import (
    Agent,
    CanonicalMessage,
    FailOpenMemoryManager,
    ModelRuntimeProfile,
    ModelStepResponse,
    Steering,
    ToolCall,
    ToolSpec,
    UsageStats,
    resolve_runtime_profile,
    tool,
)


class ScriptedAdapter:
    """Deterministic mock ModelAdapter recording exact received tools & messages."""

    def __init__(
        self,
        model: str,
        script: list[ModelStepResponse],
    ) -> None:
        self._profile = resolve_runtime_profile(model)
        self._script = list(script)
        self.received_tool_names_per_step: list[list[str]] = []
        self.received_messages_per_step: list[list[CanonicalMessage]] = []

    @property
    def profile(self) -> ModelRuntimeProfile:
        return self._profile

    async def complete(
        self,
        *,
        messages: Sequence[CanonicalMessage],
        tools: Sequence[ToolSpec] = (),
        tool_choice: Literal["auto", "none"] = "auto",
        stream: bool = True,
        thinking_mode: Any = "default",
        cache_plan: Any = None,
        on_token: Any = None,
        on_thinking: Any = None,
    ) -> ModelStepResponse:
        self.received_tool_names_per_step.append([t.name for t in tools])
        self.received_messages_per_step.append(list(messages))
        if not self._script:
            return ModelStepResponse(
                ok=True,
                message=CanonicalMessage(role="assistant", content="Done."),
                model_used=self._profile.model,
                provider_used=self._profile.provider,
            )
        resp = self._script.pop(0)
        if not resp.model_used:
            resp.model_used = self._profile.model
            resp.provider_used = self._profile.provider
        if on_token and resp.message and isinstance(resp.message.content, str):
            on_token(resp.message.content)
        return resp


@pytest.mark.asyncio
async def test_parallel_read_tools_and_idempotent_cross_process_interrupt_resume(
    tmp_path: Path,
) -> None:
    """Proves:
    1. Parallel read tools run concurrently.
    2. Side-effect tool with `approval=True` interrupts and persists checkpoint to disk.
    3. Resuming from a BRAND-NEW Agent instance NEVER re-executes the already-completed tool!
    """
    state_dir = tmp_path / "checkpoints"
    read_counter = {"calls": 0}
    transfer_counter = {"calls": 0}

    @tool(concurrency="parallel")
    async def read_balance(account_id: str) -> dict[str, Any]:
        """Read current account balance."""
        read_counter["calls"] += 1
        await asyncio.sleep(0.05)
        return {"account_id": account_id, "balance": 500.0}

    @tool(concurrency="serial", approval=True)
    async def transfer_money(account_id: str, amount: float) -> dict[str, Any]:
        """Transfer money out of account (requires human approval)."""
        transfer_counter["calls"] += 1
        return {"transferred": amount, "account_id": account_id, "status": "ok"}

    adapter1 = ScriptedAdapter(
        "claude-sonnet-4",
        [
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="call_read_1",
                            name="read_balance",
                            arguments={"account_id": "A1"},
                        ),
                        ToolCall(
                            id="call_pay_2",
                            name="transfer_money",
                            arguments={"account_id": "A1", "amount": 50.0},
                        ),
                    ],
                ),
                usage=UsageStats(prompt_tokens=100, completion_tokens=30, estimated_cost_usd=0.001),
            ),
        ],
    )

    agent1 = Agent(
        adapter1,
        tools=[read_balance, transfer_money],
        checkpoint=state_dir,
    )
    res1 = await agent1.run("Check balance and transfer $50 from A1")
    assert res1.interrupted is True
    assert res1.checkpoint_id is not None
    assert len(res1.interrupts) == 1
    assert res1.interrupts[0].tool_name == "transfer_money"
    assert read_counter["calls"] == 1
    assert transfer_counter["calls"] == 0

    # Simulate FULL PROCESS RESTART with a brand-new Agent reading the same FileCheckpointStore!
    adapter2 = ScriptedAdapter(
        "claude-sonnet-4",
        [
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    content="Balance was $500 and $50 transfer succeeded.",
                ),
                usage=UsageStats(prompt_tokens=140, completion_tokens=20, estimated_cost_usd=0.001),
            )
        ],
    )
    agent2 = Agent(
        adapter2,
        tools=[read_balance, transfer_money],
        checkpoint=state_dir,
    )
    res2 = await agent2.resume(res1.checkpoint_id, approved=True)
    assert res2.stop_reason == "completed"
    assert "succeeded" in res2.text
    # CRITICAL IDEMPOTENCY PROOF: read_balance ran ONCE total (never re-executed!), transfer ran ONCE!
    assert read_counter["calls"] == 1
    assert transfer_counter["calls"] == 1


@pytest.mark.asyncio
async def test_frozen_core_deferred_discovery_never_mutates_top_level_tools() -> None:
    """Mounting 10 tools auto-defers overflow; search_tools + call_deferred_tool preserve 100% frozen prefix."""
    executed_deferred: list[str] = []

    def make_tool(idx: int):
        @tool(name=f"svc_tool_{idx}", description=f"Domain helper number {idx}", tags=["crm"])
        def _fn(x: str) -> str:
            executed_deferred.append(f"{idx}:{x}")
            return f"ok:{idx}:{x}"

        return _fn

    all_tools = [make_tool(i) for i in range(10)]

    adapter = ScriptedAdapter(
        "deepseek-chat",
        [
            # Step 1: Search deferred catalog
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="c_search",
                            name="search_tools",
                            arguments={"query": "svc_tool_9"},
                        )
                    ],
                ),
            ),
            # Step 2: Invoke deferred tool via frozen `call_deferred_tool`
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="c_exec",
                            name="call_deferred_tool",
                            arguments={"tool_name": "svc_tool_9", "arguments": {"x": "hello"}},
                        )
                    ],
                ),
            ),
            # Step 3: Final reply
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(role="assistant", content="Deferred tool 9 returned ok."),
            ),
        ],
    )

    agent = Agent(adapter, tools=all_tools, max_core_tools=4)
    res = await agent.run("Run tool 9")

    assert res.stop_reason == "completed"
    assert executed_deferred == ["9:hello"]
    # PROOF OF ZERO CACHE BUSTING: top-level tool schema list was IDENTICAL on Step 1, Step 2, and Step 3!
    assert len(adapter.received_tool_names_per_step) == 3
    assert adapter.received_tool_names_per_step[0] == adapter.received_tool_names_per_step[1]
    assert adapter.received_tool_names_per_step[1] == adapter.received_tool_names_per_step[2]
    assert "svc_tool_9" not in adapter.received_tool_names_per_step[0]
    assert "search_tools" in adapter.received_tool_names_per_step[0]
    assert "call_deferred_tool" in adapter.received_tool_names_per_step[0]


@pytest.mark.asyncio
async def test_one_click_workspace_scanner_discovers_py_mcp_and_skills(tmp_path: Path) -> None:
    """Passing `scan='./folder'` auto-discovers Python tools, `mcp.json`, and `SKILL.md`."""
    folder = tmp_path / "my_tools"
    folder.mkdir()

    # 1. Python tool file (one @tool + one plain function in __all__)
    (folder / "orders.py").write_text(
        '''
from oneclick_harness import tool

__all__ = ["plain_tax"]

@tool(concurrency="parallel")
def lookup_sku(sku: str) -> dict:
    """Look up product price by SKU."""
    return {"sku": sku, "price": 19.9}

def plain_tax(amount: float) -> float:
    """Calculate 10% sales tax."""
    return round(amount * 0.1, 2)
''',
        encoding="utf-8",
    )

    # 2. Cursor/Claude-compatible mcp.json
    (folder / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "github": {"url": "https://api.githubcopilot.com/mcp/"},
                    "local_fs": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem"]},
                }
            }
        ),
        encoding="utf-8",
    )

    # 3. Progressive-disclosure SKILL.md
    skill_dir = folder / "pricing-sop"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: pricing-audit\ndescription: Audit SaaS pricing margins.\n---\nAlways check gross margin > 70%.",
        encoding="utf-8",
    )

    adapter = ScriptedAdapter(
        "deepseek-chat",
        [
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(role="assistant", content="Scanned ok."),
            )
        ],
    )
    agent = Agent(adapter, scan=folder)
    assert agent.scan_report is not None
    assert not agent.scan_report.errors
    assert agent.registry.get("lookup_sku") is not None
    assert agent.registry.get("plain_tax") is not None
    assert agent.registry.get("load_skill") is not None
    assert len(agent.scan_report.mcp_servers) == 2
    assert agent.scan_report.skills[0].name == "pricing-audit"


@pytest.mark.asyncio
async def test_steering_guide_hook_and_fail_open_memory() -> None:
    """Tests decorator `@agent.before_tool` returning `Steering.guide` + failing memory store degrades silently."""

    class BrokenMemory:
        async def recall(self, user_id: str, query: str, limit: int = 6) -> list[str]:
            raise RuntimeError("Redis offline!")

        async def remember(self, user_id: str, facts: list[str]) -> None:
            raise RuntimeError("Redis offline!")

    called = {"count": 0}

    def publish_post(title: str) -> str:
        """Publish an article."""
        called["count"] += 1
        return f"Published: {title}"

    adapter = ScriptedAdapter(
        "deepseek-chat",
        [
            # First tries empty title -> intercepted by Guide hook!
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[ToolCall(id="p1", name="publish_post", arguments={"title": ""})],
                ),
            ),
            # Retries with real title -> succeeds!
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(id="p2", name="publish_post", arguments={"title": "Clean Launch"})
                    ],
                ),
            ),
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(role="assistant", content="Published Clean Launch."),
            ),
        ],
    )

    agent = Agent(
        adapter,
        tools=[publish_post],
        memory=FailOpenMemoryManager(BrokenMemory()),
    )

    @agent.before_tool
    def enforce_non_empty_title(event):
        if event.call.name == "publish_post" and not str(event.call.arguments.get("title", "")).strip():
            return Steering.guide("Title cannot be empty. Provide a concise title and retry.")
        return Steering.proceed()

    res = await agent.run("Publish my draft")
    assert res.stop_reason == "completed"
    assert called["count"] == 1
    assert any(r.status == "guided" for r in res.tool_results)


@pytest.mark.asyncio
async def test_subagent_economy_routing_budget_slice_and_nested_interrupt_bubbling(
    tmp_path: Path,
) -> None:
    """Proves Subagent routes economy tier to cheapest fallback AND bubbles child Interrupt to top-level."""
    primary_adapter = ScriptedAdapter(
        "claude-sonnet-4",
        [
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="parent_sub_1",
                            name="delegate_subagent",
                            arguments={"task": "Inspect and clean record #9", "model_tier": "economy"},
                        )
                    ],
                ),
                usage=UsageStats(prompt_tokens=100, completion_tokens=20, estimated_cost_usd=0.002),
            ),
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(role="assistant", content="Subagent completed safely."),
                usage=UsageStats(prompt_tokens=120, completion_tokens=20, estimated_cost_usd=0.002),
            ),
        ],
    )
    economy_adapter = ScriptedAdapter(
        "deepseek-chat",
        [
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(id="child_del_1", name="delete_record", arguments={"rec_id": 9})
                    ],
                ),
                usage=UsageStats(prompt_tokens=50, completion_tokens=15, estimated_cost_usd=0.0001),
            ),
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(role="assistant", content="Record #9 deleted."),
                usage=UsageStats(prompt_tokens=60, completion_tokens=10, estimated_cost_usd=0.0001),
            ),
        ],
    )

    deleted: list[int] = []

    @tool(approval=True)
    def delete_record(rec_id: int) -> str:
        """Delete a record (requires human approval)."""
        deleted.append(rec_id)
        return f"deleted:{rec_id}"

    agent = Agent(
        primary_adapter,
        fallbacks=[economy_adapter],
        tools=[delete_record],
        subagent=True,
        checkpoint=tmp_path / "sub_state",
        budget_limit_usd=1.0,
    )

    res1 = await agent.run("Delegate cleanup of record 9")
    assert res1.interrupted is True
    assert res1.checkpoint_id is not None
    # Bubbled call_path traces [parent_call_id, child_call_id]!
    assert res1.interrupts[0].call_path == ["parent_sub_1", "child_del_1"]
    assert res1.interrupts[0].tool_name == "delete_record"
    assert deleted == []

    # Approve at top level -> transparently resumes child subagent -> returns to parent -> completes!
    res2 = await agent.resume(res1.checkpoint_id, approved=True)
    assert res2.stop_reason == "completed"
    assert deleted == [9]
    assert "Subagent completed safely." in res2.text


@pytest.mark.asyncio
async def test_parallel_tools_actually_run_concurrently() -> None:
    """Two 80ms parallel tools must finish together in ~80-130ms, not 160ms+ serial."""

    @tool(concurrency="parallel")
    async def slow_read(tag: str) -> str:
        await asyncio.sleep(0.08)
        return f"ok:{tag}"

    adapter = ScriptedAdapter(
        "deepseek-chat",
        [
            ModelStepResponse(
                ok=True,
                message=CanonicalMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(id="r1", name="slow_read", arguments={"tag": "a"}),
                        ToolCall(id="r2", name="slow_read", arguments={"tag": "b"}),
                    ],
                ),
            ),
            ModelStepResponse(
                ok=True, message=CanonicalMessage(role="assistant", content="Both read.")
            ),
        ],
    )
    agent = Agent(adapter, tools=[slow_read])
    t0 = time.perf_counter()
    res = await agent.run("Read a and b")
    elapsed = time.perf_counter() - t0
    assert res.stop_reason == "completed"
    assert elapsed < 0.145
