"""Zero-Friction Tool Decorator, Foreign Tool Adapter & Frozen-Core Deferred Tool Registry.

Key breakthroughs:
1. Developers pass plain Python functions (no boilerplate!), `@tool`-decorated functions,
   or foreign tool objects (LangChain / FastMCP duck types) straight into `Agent(tools=[...])`.
2. **Frozen Core + Ephemeral Dispatch (Zero Cache-Busting MCP Scaling)**:
   - Top-level `tools` array stays 100% FROZEN across all turns (<= `max_core_tools` +
     `search_tools` + `call_deferred_tool`).
   - Bulk MCP tools sit in the Deferred Catalog; `search_tools` returns matching schemas
     into the tail `tool_result` (Append-Only!), and `call_deferred_tool` validates and
     executes them through the exact same Hooks & Interrupt pipeline — ZERO prefix mutation!
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, Field, create_model

from ..types import ToolConcurrency, ToolSpec

_TOOL_META_ATTR = "__oneclick_tool_meta__"


@dataclass
class RegisteredTool:
    spec: ToolSpec
    executor: Callable[[dict[str, Any]], Any]
    validator_model: type[BaseModel] | None = None
    stub_builder: Callable[[dict[str, Any], Any], str] | None = None

    async def execute(self, arguments: dict[str, Any]) -> tuple[str, str | None]:
        validated = arguments
        if self.validator_model is not None:
            model_obj = self.validator_model.model_validate(arguments)
            validated = model_obj.model_dump()

        res = self.executor(validated)
        if inspect.isawaitable(res):
            res = await res

        if isinstance(res, str):
            text = res
        else:
            try:
                text = json.dumps(res, ensure_ascii=False, default=str)
            except Exception:
                text = str(res)

        stub: str | None = None
        if self.stub_builder is not None:
            try:
                stub = self.stub_builder(validated, res)
            except Exception:
                stub = None
        return text, stub


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    concurrency: ToolConcurrency = "serial",
    approval: bool = False,
    deferred: bool = False,
    max_inline_tokens: int = 1_500,
    timeout_seconds: float = 60.0,
    stub: Callable[[dict[str, Any], Any], str] | None = None,
    tags: Sequence[str] = (),
) -> Any:
    """Ergonomic decorator turning any sync/async Python function into a Harness tool."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        meta = {
            "name": name or func.__name__,
            "description": description or inspect.getdoc(func) or f"Execute {func.__name__}",
            "concurrency": concurrency,
            "approval": approval,
            "deferred": deferred,
            "max_inline_tokens": max_inline_tokens,
            "timeout_seconds": timeout_seconds,
            "stub": stub,
            "tags": list(tags),
        }
        setattr(func, _TOOL_META_ATTR, meta)
        return func

    if fn is not None:
        return decorator(fn)
    return decorator


def is_decorated_tool(obj: Any) -> bool:
    return hasattr(obj, _TOOL_META_ATTR)


def _build_pydantic_validator_for_fn(
    func: Callable[..., Any], tool_name: str
) -> tuple[type[BaseModel], dict[str, Any]]:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    fields: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls") or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        ann = hints.get(pname, Any)
        if param.default is inspect.Parameter.empty:
            fields[pname] = (ann, ...)
        else:
            fields[pname] = (ann, Field(default=param.default))

    model_cls = create_model(f"{tool_name}_Args", **fields)
    schema = model_cls.model_json_schema()
    schema.pop("title", None)
    return model_cls, schema


def adapt_to_registered_tool(
    obj: Any,
    *,
    force_deferred: bool = False,
) -> RegisteredTool:
    """Accepts RegisteredTool, @tool function, plain Python function, or LangChain/FastMCP tool."""
    if isinstance(obj, RegisteredTool):
        if force_deferred and not obj.spec.deferred:
            obj.spec.deferred = True
        return obj

    # Duck-typed foreign tool support (LangChain BaseTool / CrewAI / FastMCP-like objects)
    if (
        not inspect.isfunction(obj)
        and not inspect.ismethod(obj)
        and hasattr(obj, "name")
        and hasattr(obj, "description")
        and (hasattr(obj, "ainvoke") or hasattr(obj, "invoke") or hasattr(obj, "run"))
    ):
        t_name = str(obj.name)
        t_desc = str(obj.description)
        params: dict[str, Any] = {"type": "object", "properties": {}}
        args_schema = getattr(obj, "args_schema", None)
        validator: type[BaseModel] | None = None
        if isinstance(args_schema, type) and issubclass(args_schema, BaseModel):
            validator = args_schema
            params = args_schema.model_json_schema()
            params.pop("title", None)
        elif isinstance(args_schema, dict):
            params = args_schema

        async def _foreign_exec(kwargs: dict[str, Any]) -> Any:
            if hasattr(obj, "ainvoke"):
                return await obj.ainvoke(kwargs)
            if hasattr(obj, "invoke"):
                return await asyncio.to_thread(obj.invoke, kwargs)
            return await asyncio.to_thread(obj.run, **kwargs)

        return RegisteredTool(
            spec=ToolSpec(
                name=t_name,
                description=t_desc,
                parameters=params,
                deferred=force_deferred,
                source="local",
            ),
            executor=_foreign_exec,
            validator_model=validator,
        )

    # Regular function or callable object
    func = obj if callable(obj) else None
    if func is None:
        raise TypeError(f"Unsupported tool object: {obj!r}")
    if not inspect.isfunction(func) and not inspect.ismethod(func):
        func = func.__call__

    meta = getattr(obj, _TOOL_META_ATTR, None) or getattr(func, _TOOL_META_ATTR, None) or {}
    t_name = meta.get("name") or getattr(obj, "__name__", func.__name__)
    t_desc = meta.get("description") or inspect.getdoc(obj) or f"Execute {t_name}"
    validator, schema = _build_pydantic_validator_for_fn(func, t_name)
    is_coro = inspect.iscoroutinefunction(func)

    async def _fn_exec(kwargs: dict[str, Any]) -> Any:
        if is_coro:
            return await func(**kwargs)
        return await asyncio.to_thread(func, **kwargs)

    spec = ToolSpec(
        name=t_name,
        description=t_desc,
        parameters=schema,
        concurrency=meta.get("concurrency", "serial"),
        approval_required=bool(meta.get("approval", False)),
        deferred=bool(meta.get("deferred", False)) or force_deferred,
        max_inline_tokens=int(meta.get("max_inline_tokens", 1_500)),
        timeout_seconds=float(meta.get("timeout_seconds", 60.0)),
        source="local",
        tags=list(meta.get("tags", [])),
    )
    return RegisteredTool(
        spec=spec,
        executor=_fn_exec,
        validator_model=validator,
        stub_builder=meta.get("stub"),
    )


class ToolRegistry:
    """Frozen-Core + Deferred-Catalog Tool Registry (Zero Prefix-Cache Invalidation!)."""

    def __init__(self, max_core_tools: int = 7) -> None:
        self._max_core_tools = max(1, max_core_tools)
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool_obj: Any, *, force_deferred: bool = False) -> RegisteredTool:
        reg = adapt_to_registered_tool(tool_obj, force_deferred=force_deferred)
        # Auto-defer excess non-builtin tools beyond `max_core_tools` to prevent context bloat!
        if (
            not reg.spec.deferred
            and reg.spec.source != "builtin"
            and self.non_builtin_core_count >= self._max_core_tools
        ):
            reg.spec.deferred = True
        self._tools[reg.spec.name] = reg
        return reg

    def register_many(
        self, tools: Sequence[Any], *, force_deferred: bool = False
    ) -> list[RegisteredTool]:
        return [self.register(t, force_deferred=force_deferred) for t in tools]

    @property
    def non_builtin_core_count(self) -> int:
        return sum(
            1
            for t in self._tools.values()
            if not t.spec.deferred and t.spec.source != "builtin"
        )

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def all_tools(self) -> list[RegisteredTool]:
        return list(self._tools.values())

    def core_specs(self) -> list[ToolSpec]:
        """Frozen top-level tool surface sent in every request — never mutates mid-session!"""
        return [t.spec for t in self._tools.values() if not t.spec.deferred]

    def deferred_specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values() if t.spec.deferred]

    def search_deferred(self, query: str, limit: int = 8) -> list[ToolSpec]:
        """BM25-lite lexical scorer over deferred tool names, descriptions, servers, and tags."""
        deferred = self.deferred_specs()
        if not deferred:
            return []
        q = (query or "").strip().lower()
        if not q:
            return deferred[:limit]
        tokens = [tok for tok in re.split(r"[\s,./:_-]+", q) if tok]

        scored: list[tuple[int, ToolSpec]] = []
        for spec in deferred:
            haystack = " ".join(
                [
                    spec.name.lower(),
                    spec.description.lower(),
                    (spec.server_name or "").lower(),
                    " ".join(t.lower() for t in spec.tags),
                ]
            )
            score = 0
            if q in spec.name.lower():
                score += 10
            for tok in tokens:
                if tok in spec.name.lower():
                    score += 5
                elif tok in haystack:
                    score += 2
            if score > 0:
                scored.append((score, spec))

        scored.sort(key=lambda x: (-x[0], x[1].name))
        return [spec for _, spec in scored[: max(1, limit)]]
