"""PreToolUse command hook for Qwen Code: repair date-slash URLs in tool input.

Qwen Code runs the hook with the event as JSON on stdin. Sources come from the
session transcript (``transcript_path``): tool results and system records are
trusted, text the user typed is untrusted, the model's own records are never
sources. When the tool input changes, the hook prints
``hookSpecificOutput.updatedInput`` with the whole repaired input; Qwen Code
then validates and permission-checks the replacement like the original, so
the hook never approves anything. Any error leaves the call untouched.

Configure in ``~/.qwen/settings.json``::

    {"hooks": {"PreToolUse": [{"matcher": ".*", "hooks": [
        {"type": "command", "command": "url-date-slash-restore-hook"}]}]}}

``URL_DATE_SLASH_RESTORE_LOG`` and ``URL_DATE_SLASH_RESTORE_DISABLE`` work as
in the proxy.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Iterable, List

from .matcher import SourceIndex, repair_value

MAX_TRANSCRIPT_BYTES = 64 * 1024 * 1024


def _disabled() -> bool:
    return os.environ.get("URL_DATE_SLASH_RESTORE_DISABLE", "").lower() in {"1", "true", "yes", "on"}


def _strings(value: Any, depth: int = 0) -> Iterable[str]:
    if isinstance(value, str):
        if "http" in value:
            yield value
    elif depth < 32 and isinstance(value, dict):
        for v in value.values():
            yield from _strings(v, depth + 1)
    elif depth < 32 and isinstance(value, list):
        for v in value:
            yield from _strings(v, depth + 1)


_TRUSTED_KINDS = ("tool_result", "system")
_TRUSTED_ROLES = ("system", "developer", "tool")


def _is_tool_output(part: Any) -> bool:
    """A part of a user-role record that carries a tool result, not typed text."""
    return isinstance(part, dict) and ("functionResponse" in part or part.get("type") == "tool_result")


def index_transcript(lines: Iterable[str]) -> SourceIndex:
    index = SourceIndex()
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        kind = rec.get("type")
        message = rec.get("message")
        role = message.get("role") if isinstance(message, dict) else None
        if kind == "assistant" or role in ("model", "assistant"):
            continue
        if kind == "user" or (kind is None and role == "user"):
            # Typed text is untrusted; only tool-result parts inside it are trusted.
            parts = message
            if isinstance(message, dict):
                parts = message.get("parts") if message.get("parts") is not None else message.get("content")
            if isinstance(parts, list):
                for part in parts:
                    trusted = _is_tool_output(part)
                    for s in _strings(part):
                        index.add_text(s, trusted=trusted)
            else:
                for s in _strings(parts):
                    index.add_text(s, trusted=False)
            continue
        if kind in _TRUSTED_KINDS or (kind is None and role in _TRUSTED_ROLES):
            for s in _strings([message, rec.get("toolCallResult")]):
                index.add_text(s, trusted=True)
        # Any other record kind (summaries, checkpoints, errors...) is not a source.
    return index


def _read_lines(path: str) -> List[str]:
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size > MAX_TRANSCRIPT_BYTES:
            f.seek(size - MAX_TRANSCRIPT_BYTES)
            f.readline()  # drop the partial first line
        return f.read().decode("utf-8", "replace").splitlines()


def _log(events: List[dict], tool: Any) -> None:
    path = os.environ.get("URL_DATE_SLASH_RESTORE_LOG")
    if not path or not events:
        return
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        with open(path, "a", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps({"ts": ts, "api": "qwen-code-hook", "where": "tool_args", "tool": tool, **e},
                                   ensure_ascii=False) + "\n")
    except OSError:
        pass


def handle(event: dict) -> dict:
    """Return the hook output for one event ({} when nothing changes)."""
    if _disabled() or event.get("hook_event_name") != "PreToolUse":
        return {}
    tool_input = event.get("tool_input")
    path = event.get("transcript_path")
    if not isinstance(tool_input, dict) or not isinstance(path, str) or not path:
        return {}
    index = index_transcript(_read_lines(path))
    fixed, events = repair_value(tool_input, index)
    _log(events, event.get("tool_name"))
    if fixed is tool_input:
        return {}
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "updatedInput": fixed}}


def main() -> None:
    try:
        # Read bytes: Qwen Code writes UTF-8, and json.loads detects the encoding
        # itself, whatever the console code page is (cp1252/GBK on Windows).
        raw = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        out = handle(json.loads(raw))
    except Exception:  # noqa: BLE001 - a broken hook must never block the tool call
        out = {}
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
