"""One-Click Auto-Scanner (`scan="./my_tools"`).

Developers simply drop their Python tool files, Cursor/Claude-compatible `mcp.json`,
and/or progressive-disclosure `SKILL.md` files into a folder and pass `scan="./folder"`.
OneClick Harness recursively discovers, validates, and mounts everything automatically.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..mcp.client import MCPServerConfig
from ..tools.registry import RegisteredTool, adapt_to_registered_tool, is_decorated_tool


@dataclass
class DiscoveredSkill:
    name: str
    description: str
    path: Path
    body: str


@dataclass
class ScanReport:
    tools: list[RegisteredTool] = field(default_factory=list)
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    skills: list[DiscoveredSkill] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


_FRONTMATTER_RE = re.compile(r"^---\s*\n([\s\S]*?)\n---\s*\n([\s\S]*)$")


def _parse_skill_md(path: Path) -> DiscoveredSkill:
    raw = path.read_text(encoding="utf-8")
    name = path.parent.name if path.name.lower() == "skill.md" else path.stem
    description = ""
    body = raw.strip()

    m = _FRONTMATTER_RE.match(raw)
    if m:
        fm, rest = m.group(1), m.group(2)
        body = rest.strip()
        for line in fm.splitlines():
            if ":" not in line:
                continue
            k, _, v = line.partition(":")
            k = k.strip().lower()
            v = v.strip().strip("\"'")
            if k == "name" and v:
                name = v
            elif k == "description" and v:
                description = v

    if not description:
        first_line = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), name)
        description = first_line[:160]

    return DiscoveredSkill(name=name, description=description, path=path, body=body)


def _parse_mcp_json(path: Path) -> list[MCPServerConfig]:
    data = json.loads(path.read_text(encoding="utf-8"))
    servers_obj = data.get("mcpServers") or data.get("servers") or {}
    if not isinstance(servers_obj, dict):
        return []
    out: list[MCPServerConfig] = []
    for name, cfg in servers_obj.items():
        if not isinstance(cfg, dict):
            continue
        if cfg.get("disabled") is True:
            continue
        url = cfg.get("url")
        cmd = cfg.get("command")
        if url:
            out.append(
                MCPServerConfig(
                    name=str(name),
                    transport="http",
                    url=str(url),
                    headers=dict(cfg.get("headers") or {}),
                    timeout_seconds=float(cfg.get("timeout", 30.0)),
                    deferred=bool(cfg.get("deferred", True)),
                )
            )
        elif cmd:
            out.append(
                MCPServerConfig(
                    name=str(name),
                    transport="stdio",
                    command=str(cmd),
                    args=[str(a) for a in (cfg.get("args") or [])],
                    env={str(k): str(v) for k, v in (cfg.get("env") or {}).items()},
                    timeout_seconds=float(cfg.get("timeout", 30.0)),
                    deferred=bool(cfg.get("deferred", True)),
                )
            )
    return out


def _scan_python_module(
    py_path: Path, *, auto_expose_unmarked: bool = False
) -> list[RegisteredTool]:
    mod_name = f"_oneclick_scanned_{py_path.stem}_{abs(hash(str(py_path.resolve()))) & 0xFFFF:x}"
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:
        return []
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    found: list[RegisteredTool] = []
    explicit_all = getattr(module, "__all__", None)

    for attr_name, obj in vars(module).items():
        if attr_name.startswith("_"):
            continue
        if isinstance(obj, RegisteredTool):
            found.append(obj)
            continue
        if is_decorated_tool(obj):
            found.append(adapt_to_registered_tool(obj))
            continue
        # Only expose undecorated functions defined in this exact file when listed in `__all__`
        # or explicitly enabled via `auto_expose_unmarked=True`
        if (
            inspect.isfunction(obj)
            and getattr(obj, "__module__", None) == mod_name
            and (
                (isinstance(explicit_all, (list, tuple)) and attr_name in explicit_all)
                or auto_expose_unmarked
            )
        ):
            found.append(adapt_to_registered_tool(obj))

    return found


def scan_workspace_extensions(
    paths: str | Path | list[str | Path],
    *,
    auto_expose_unmarked: bool = False,
) -> ScanReport:
    """Recursively scan folder(s) for Python tools, `mcp.json` servers, and `SKILL.md` skills."""
    report = ScanReport()
    raw_list = [paths] if isinstance(paths, (str, Path)) else list(paths)

    for item in raw_list:
        root = Path(item).expanduser().resolve()
        if not root.exists():
            report.errors.append(f"Scan path does not exist: {root}")
            continue

        candidates: list[Path] = [root] if root.is_file() else sorted(root.rglob("*"))
        for p in candidates:
            if any(part.startswith((".", "__pycache__")) for part in p.relative_to(root.parent).parts):
                continue
            if not p.is_file():
                continue

            fname_lower = p.name.lower()
            try:
                if fname_lower == "mcp.json" or fname_lower.endswith(".mcp.json"):
                    report.mcp_servers.extend(_parse_mcp_json(p))
                elif fname_lower == "skill.md" or fname_lower.endswith(".skill.md"):
                    report.skills.append(_parse_skill_md(p))
                elif p.suffix == ".py" and not p.name.startswith(("_", "test_")):
                    report.tools.extend(
                        _scan_python_module(p, auto_expose_unmarked=auto_expose_unmarked)
                    )
            except Exception as exc:
                report.errors.append(f"{p.name}: {exc}")

    return report


def format_skills_index(skills: list[DiscoveredSkill]) -> str:
    if not skills:
        return ""
    lines = [f"- {s.name}: {s.description}" for s in skills]
    return (
        "<available_skills>\n"
        "Call `load_skill(name='...')` when a task matches one of these specialized skills:\n"
        + "\n".join(lines)
        + "\n</available_skills>"
    )
