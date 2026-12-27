"""Artifact-First Bulky Tool Output Offloader & Precision Slicing Recall (`read_artifact`).

Beats naive whole-blob `retrieve_context` offloading:
- Oversized tool results (> `max_inline_tokens`) are stashed into `ArtifactStore` BEFORE entering
  the active prompt, replaced by a structural preview (JSON keys/counts/samples or numbered text head+tail)
  plus `artifact_id`.
- `read_artifact(artifact_id, offset, limit, json_path, grep)` lets the LLM retrieve ONLY the exact
  lines, regex matches, or JSONPath branch it needs without re-bloating the context window.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from ..stores.memory import ArtifactStore, StoredArtifact


def estimate_string_tokens(text: str) -> int:
    """Fast CJK-aware token estimator (<0.1ms): CJK ~1.0 tok/char, ASCII/JSON ~0.30 tok/char."""
    if not text:
        return 0
    cjk = 0
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            cjk += 1
    other = len(text) - cjk
    return max(1, int(cjk + other * 0.30 + 0.9999))


def build_smart_preview(content: str, max_preview_chars: int = 1_200) -> tuple[str, str]:
    """Generate a structure-preserving preview and detect content type (`json` vs `text`)."""
    stripped = content.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                key_summary = []
                for k, v in list(parsed.items())[:25]:
                    if isinstance(v, list):
                        key_summary.append(f"{k}: list[{len(v)}]")
                    elif isinstance(v, dict):
                        key_summary.append(f"{k}: dict({len(v)} keys)")
                    elif isinstance(v, str):
                        key_summary.append(f"{k}: str({len(v)} chars)")
                    else:
                        key_summary.append(f"{k}: {v!r}")
                preview = (
                    f"JSON object ({len(parsed)} top-level keys): "
                    + ", ".join(key_summary)
                )
                return preview[:max_preview_chars], "json"
            if isinstance(parsed, list):
                head = json.dumps(parsed[0], ensure_ascii=False)[:350] if parsed else ""
                tail = (
                    json.dumps(parsed[-1], ensure_ascii=False)[:350]
                    if len(parsed) > 1
                    else ""
                )
                preview = (
                    f"JSON array ({len(parsed)} items)\n"
                    f"  first[0]: {head}\n"
                    + (f"  last[{len(parsed) - 1}]: {tail}" if tail else "")
                )
                return preview[:max_preview_chars], "json"
        except Exception:
            pass

    lines = content.splitlines()
    total_lines = len(lines)
    if total_lines <= 12:
        return content[:max_preview_chars], "text"
    head_lines = [f"{i + 1}: {ln[:160]}" for i, ln in enumerate(lines[:6])]
    tail_start = max(6, total_lines - 4)
    tail_lines = [f"{i + 1}: {ln[:160]}" for i, ln in enumerate(lines[tail_start:], start=tail_start)]
    preview = (
        f"Text ({total_lines} lines, {len(content)} chars)\n"
        + "\n".join(head_lines)
        + f"\n  ... ({tail_start - 6} lines omitted) ...\n"
        + "\n".join(tail_lines)
    )
    return preview[:max_preview_chars], "text"


async def maybe_offload_tool_output(
    *,
    tool_name: str,
    content: str,
    max_inline_tokens: int,
    artifact_store: ArtifactStore,
    explicit_stub: str | None = None,
) -> tuple[str, str, str | None]:
    """Returns `(inline_content, deterministic_stub, artifact_id_or_none)`."""
    tokens = estimate_string_tokens(content)
    if tokens <= max_inline_tokens:
        stub = explicit_stub or f"[{tool_name} ok | {len(content)} chars]"
        return content, stub, None

    artifact_id = f"art_{uuid.uuid4().hex[:10]}"
    preview, ctype = build_smart_preview(content)
    await artifact_store.put(
        StoredArtifact(
            artifact_id=artifact_id,
            tool_name=tool_name,
            content=content,
            content_type=ctype,
            char_count=len(content),
            estimated_tokens=tokens,
        )
    )
    inline = (
        f"[Artifact Offloaded: id={artifact_id} | tool={tool_name} | "
        f"~{tokens} tokens ({ctype})]\n"
        f"{preview}\n\n"
        f"Use `read_artifact(artifact_id='{artifact_id}', offset=0, limit=50, "
        f"json_path=..., grep=...)` to inspect specific slices without overflowing context."
    )
    stub = explicit_stub or (
        f"[{tool_name} offloaded -> artifact_id={artifact_id} (~{tokens} tokens, {ctype})]"
    )
    return inline, stub, artifact_id


_PATH_TOKEN_RE = re.compile(r"([^\.\[\]]+)|\[(\d*)(?::(\d*))?\]")


def _extract_json_path(obj: Any, path: str) -> Any:
    """Lightweight JSONPath evaluator supporting `a.b[0].c` and list slices `items[0:10]`."""
    curr = obj
    cleaned = path.strip()
    if cleaned.startswith("$"):
        cleaned = cleaned[1:].lstrip(".")
    if not cleaned:
        return curr

    for m in _PATH_TOKEN_RE.finditer(cleaned):
        key, idx_start, idx_end = m.group(1), m.group(2), m.group(3)
        if key is not None:
            if isinstance(curr, dict) and key in curr:
                curr = curr[key]
            else:
                raise KeyError(f"Key '{key}' not found in path '{path}'")
        else:
            if not isinstance(curr, list):
                raise TypeError(f"Expected list before bracket in path '{path}'")
            if idx_end is not None:
                start = int(idx_start) if idx_start else None
                end = int(idx_end) if idx_end else None
                curr = curr[start:end]
            else:
                curr = curr[int(idx_start)]
    return curr


def slice_artifact_content(
    artifact: StoredArtifact,
    *,
    offset: int = 0,
    limit: int = 60,
    json_path: str | None = None,
    grep: str | None = None,
    max_chars: int = 6_000,
) -> str:
    """Precision reader returning only the requested JSONPath, regex matches, or line window."""
    if json_path:
        try:
            parsed = json.loads(artifact.content)
            extracted = _extract_json_path(parsed, json_path)
            rendered = json.dumps(extracted, ensure_ascii=False, indent=2)
            if len(rendered) > max_chars:
                return (
                    f"[artifact={artifact.artifact_id} json_path={json_path} truncated to {max_chars} chars]\n"
                    + rendered[:max_chars]
                    + "\n... (narrow json_path further)"
                )
            return f"[artifact={artifact.artifact_id} json_path={json_path}]\n{rendered}"
        except Exception as exc:
            return f"[read_artifact error for json_path='{json_path}']: {exc}"

    lines = artifact.content.splitlines()
    if grep:
        try:
            pattern = re.compile(grep, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(grep), re.IGNORECASE)
        hits = [
            f"{idx + 1}: {ln}"
            for idx, ln in enumerate(lines)
            if pattern.search(ln)
        ]
        safe_limit = max(1, min(limit, 200))
        sliced = hits[max(0, offset) : max(0, offset) + safe_limit]
        body = "\n".join(sliced)
        return (
            f"[artifact={artifact.artifact_id} grep='{grep}' matches={len(hits)} "
            f"showing={len(sliced)}]\n{body[:max_chars]}"
        )

    safe_offset = max(0, offset)
    safe_limit = max(1, min(limit, 200))
    window = [
        f"{idx + 1}: {ln}"
        for idx, ln in enumerate(lines[safe_offset : safe_offset + safe_limit], start=safe_offset)
    ]
    body = "\n".join(window)
    return (
        f"[artifact={artifact.artifact_id} lines={safe_offset + 1}..{safe_offset + len(window)} "
        f"of {len(lines)}]\n{body[:max_chars]}"
    )
