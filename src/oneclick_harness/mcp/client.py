"""Native JSON-RPC 2.0 MCPClient (Streamable HTTP + stdio) wired directly into Deferred Catalog."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..tools.registry import RegisteredTool
from ..types import ToolSpec


@dataclass
class MCPServerConfig:
    name: str
    transport: str = "http"  # "http" | "stdio"
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 30.0
    deferred: bool = True  # Deferred by default -> ZERO context bloat & ZERO cache busting!


class MCPClient:
    """Lightweight async JSON-RPC 2.0 MCP client supporting Streamable HTTP and stdio."""

    def __init__(self, config: MCPServerConfig) -> None:
        self._config = config
        self._req_id = 0
        self._proc: asyncio.subprocess.Process | None = None
        self._stdio_lock = asyncio.Lock()
        self._initialized = False

    @property
    def config(self) -> MCPServerConfig:
        return self._config

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        if self._config.transport == "http":
            if not self._config.url:
                raise ValueError(f"MCP HTTP server '{self._config.name}' missing url")
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                **self._config.headers,
            }
            async with httpx.AsyncClient(timeout=self._config.timeout_seconds) as client:
                resp = await client.post(self._config.url, json=payload, headers=headers)
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "")
                if "text/event-stream" in ctype:
                    data = self._parse_sse_rpc_response(resp.text)
                else:
                    data = resp.json()
                if "error" in data and data["error"] is not None:
                    raise RuntimeError(f"MCP error ({self._config.name}): {data['error']}")
                return data.get("result")

        # stdio transport (newline-delimited JSON-RPC 2.0)
        async with self._stdio_lock:
            proc = await self._ensure_stdio_process()
            assert proc.stdin is not None and proc.stdout is not None
            line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            proc.stdin.write(line)
            await proc.stdin.drain()
            raw = await asyncio.wait_for(
                proc.stdout.readline(), timeout=self._config.timeout_seconds
            )
            if not raw:
                raise RuntimeError(f"MCP stdio server '{self._config.name}' closed unexpectedly")
            data = json.loads(raw.decode("utf-8"))
            if "error" in data and data["error"] is not None:
                raise RuntimeError(f"MCP error ({self._config.name}): {data['error']}")
            return data.get("result")

    def _parse_sse_rpc_response(self, raw_sse: str) -> dict[str, Any]:
        for line in raw_sse.splitlines():
            if line.startswith("data:"):
                body = line[5:].strip()
                if body:
                    try:
                        parsed = json.loads(body)
                        if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                            return parsed
                    except json.JSONDecodeError:
                        continue
        return {}

    async def _ensure_stdio_process(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc
        if not self._config.command:
            raise ValueError(f"MCP stdio server '{self._config.name}' missing command")
        import os

        env = {**os.environ, **self._config.env}
        self._proc = await asyncio.create_subprocess_exec(
            self._config.command,
            *self._config.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        return self._proc

    async def connect(self) -> None:
        if self._initialized:
            return
        await self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "oneclick-harness", "version": "0.1.0"},
            },
        )
        self._initialized = True

    async def discover_tools(self) -> list[RegisteredTool]:
        """Connect, list MCP tools, and wrap each as a deferred `RegisteredTool`."""
        await self.connect()
        res = await self._rpc("tools/list", {})
        raw_tools = res.get("tools", []) if isinstance(res, dict) else []
        registered: list[RegisteredTool] = []

        for item in raw_tools:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            raw_name = str(item["name"])
            namespaced = f"{self._config.name}.{raw_name}"
            desc = str(item.get("description") or f"MCP tool {namespaced}")
            schema = item.get("inputSchema") or {"type": "object", "properties": {}}

            async def _exec(args: dict[str, Any], _tool_name: str = raw_name) -> Any:
                call_res = await self._rpc(
                    "tools/call", {"name": _tool_name, "arguments": args}
                )
                if isinstance(call_res, dict) and isinstance(call_res.get("content"), list):
                    texts = [
                        c.get("text", "")
                        for c in call_res["content"]
                        if isinstance(c, dict) and c.get("type") == "text"
                    ]
                    if texts:
                        return "\n".join(texts)
                return call_res

            registered.append(
                RegisteredTool(
                    spec=ToolSpec(
                        name=namespaced,
                        description=desc,
                        parameters=schema,
                        concurrency="parallel",
                        deferred=self._config.deferred,
                        timeout_seconds=self._config.timeout_seconds,
                        source="mcp",
                        server_name=self._config.name,
                        tags=["mcp", self._config.name],
                    ),
                    executor=_exec,
                )
            )
        return registered

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except Exception:
                self._proc.kill()
        self._proc = None
        self._initialized = False
