"""Tests for Real Stdio MCPClient JSON-RPC 2.0, Duck-Typed Foreign Tools, and OpenAISDKAdapter HTTP 400 Self-Healing."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from oneclick_harness import (
    Agent,
    CanonicalMessage,
    MCPClient,
    MCPServerConfig,
    OpenAISDKAdapter,
    resolve_runtime_profile,
)


class ForeignArgs(BaseModel):
    city: str


class MockLangChainTool:
    """Duck-typed LangChain BaseTool-style object (zero langchain dependency required)."""

    name = "weather_lookup"
    description = "Get weather for a city."
    args_schema = ForeignArgs

    async def ainvoke(self, payload: dict[str, Any]) -> str:
        return f"Sunny in {payload['city']}"


@pytest.mark.asyncio
async def test_foreign_duck_typed_tool_plugs_directly_into_agent() -> None:
    tool_obj = MockLangChainTool()
    agent = Agent("deepseek-chat", api_key="sk-test", tools=[tool_obj])
    reg = agent.registry.get("weather_lookup")
    assert reg is not None
    assert "city" in reg.spec.parameters.get("properties", {})
    out, _ = await reg.execute({"city": "Tokyo"})
    assert out == "Sunny in Tokyo"


@pytest.mark.asyncio
async def test_real_stdio_mcp_client_handshake_discover_and_call(tmp_path: Path) -> None:
    """Spawns a real local Python JSON-RPC 2.0 stdio MCP server and verifies end-to-end discovery + execution."""
    server_script = tmp_path / "mini_mcp_server.py"
    server_script.write_text(
        '''
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    req_id = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}}
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": "ping_host",
                        "description": "Ping a remote host.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"host": {"type": "string"}},
                            "required": ["host"],
                        },
                    }
                ]
            },
        }
    elif method == "tools/call":
        args = req.get("params", {}).get("arguments", {})
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": f"pong:{args.get('host')}"}]},
        }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
''',
        encoding="utf-8",
    )

    cfg = MCPServerConfig(
        name="netops",
        transport="stdio",
        command=sys.executable,
        args=[str(server_script)],
        deferred=True,
    )
    client = MCPClient(cfg)
    try:
        tools = await client.discover_tools()
        assert len(tools) == 1
        assert tools[0].spec.name == "netops.ping_host"
        assert tools[0].spec.deferred is True
        out, _ = await tools[0].execute({"host": "latentstack.si"})
        assert out == "pong:latentstack.si"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_openai_sdk_adapter_automatic_400_self_healing() -> None:
    """Proves OpenAISDKAdapter automatically heals temperature & thinking 400 rejections without caller intervention."""

    class FakeAPIStatusError(Exception):
        def __init__(self, status_code: int, message: str) -> None:
            super().__init__(message)
            self.status_code = status_code

    seen_payloads: list[dict[str, Any]] = []

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            seen_payloads.append(kwargs)
            if len(seen_payloads) == 1:
                raise FakeAPIStatusError(400, "Unsupported parameter: temperature is forbidden")
            if len(seen_payloads) == 2:
                raise FakeAPIStatusError(400, "Unknown field: thinking not supported")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Recovered cleanly!",
                            tool_calls=None,
                            model_extra={},
                        )
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=20,
                    completion_tokens=5,
                    model_extra={},
                    prompt_tokens_details=None,
                    completion_tokens_details=None,
                ),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    prof = resolve_runtime_profile("deepseek-chat")
    adapter = OpenAISDKAdapter(prof, api_key="sk-test", client=fake_client)

    res = await adapter.complete(
        messages=[CanonicalMessage(role="user", content="Hi")],
        stream=False,
        thinking_mode="off",
    )
    assert res.ok is True
    assert res.message is not None
    assert res.message.content == "Recovered cleanly!"
    assert len(seen_payloads) == 3
    # Attempt 1 sent temperature; Attempt 2 omitted temperature; Attempt 3 omitted thinking extra_body!
    assert "temperature" in seen_payloads[0]
    assert "temperature" not in seen_payloads[1]
    assert "extra_body" in seen_payloads[1]
    assert "extra_body" not in seen_payloads[2]
