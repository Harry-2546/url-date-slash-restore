"""Repair Anthropic Messages API responses (plain and streamed) against their request.

The same rules as the Chat Completions adapter, on the Messages wire format
(``POST /v1/messages``, as served by Anthropic-compatible endpoints of vLLM,
llama.cpp and others). No network code here.

Sources:

- ``system`` (string or text blocks): trusted.
- ``tool_result`` blocks in user messages: trusted. This is where tool
  output lives in this format.
- Server tool results inside assistant messages (block types ending in
  ``_tool_result``, e.g. ``web_search_tool_result``): trusted. They are
  tool output, not text the model wrote.
- Every other user block (text, documents, ...): an untrusted source.
- Everything else the assistant wrote is never indexed.

Repaired: ``text`` blocks and the ``input`` of ``tool_use``,
``server_tool_use`` and ``mcp_tool_use`` blocks. Thinking blocks are left alone (their signature
covers the text).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .matcher import SourceIndex, repair_value
from .openai_compat import _MAX_MESSAGE_CHARS, _fix, _Holder, _text

_TOOL_USE = ("tool_use", "server_tool_use", "mcp_tool_use")


def _add(idx: SourceIndex, content: Any, trusted: bool) -> None:
    t = _text(content)[:_MAX_MESSAGE_CHARS]
    if "http" in t:
        idx.add_text(t, trusted=trusted)


def index_anthropic_request(payload: Dict[str, Any], index: Optional[SourceIndex] = None) -> SourceIndex:
    """Index the URLs in the sources of a Messages API request."""
    idx = index if index is not None else SourceIndex()
    if not isinstance(payload, dict):
        return idx
    if payload.get("system"):
        _add(idx, payload["system"], True)
    for m in payload.get("messages") or ():
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role == "user":
            if not isinstance(content, list):
                _add(idx, content, False)
                continue
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    _add(idx, b.get("content"), True)
                else:
                    _add(idx, b, False)
        elif role == "assistant" and isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and str(b.get("type", "")).endswith("_tool_result"):
                    _add(idx, b.get("content"), True)
    return idx


def _fix_input(block: Dict[str, Any], idx: SourceIndex, events: List[dict]) -> None:
    if "input" not in block:
        return
    fixed, ev = repair_value(block["input"], idx)
    if ev:
        block["input"] = fixed
        name = block.get("name")
        for e in ev:
            events.append({"where": "tool_args", **({"tool": name} if name else {}), **e})


def repair_message(resp: Dict[str, Any], idx: SourceIndex) -> List[dict]:
    """Repair a non-streamed Messages API response IN PLACE; return events."""
    events: List[dict] = []
    if not idx.exact or not isinstance(resp, dict):
        return events
    for b in resp.get("content") or ():
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text" and "text" in b:
            b["text"] = _fix(b["text"], idx, "content", events)
        elif b.get("type") in _TOOL_USE:
            _fix_input(b, idx, events)
    return events


class AnthropicStreamRepairer:
    """Repair a streamed Messages API response event by event.

    Call :meth:`event` with each parsed ``data:`` object. It returns the list
    of objects to send, in order: usually just the (modified) object itself,
    but before a ``content_block_stop`` (or ``message_delta``,
    ``message_stop`` or ``error``, if a block was never stopped) it first returns a
    ``content_block_delta`` carrying the text that was still held back. The
    SSE event name of every object is its ``type``. At the end of the stream
    call :meth:`finish` and send what it returns.

    Text and tool-input JSON pass straight through; only a URL still being
    written is held, and released, repaired, when a character ends it or the
    block stops (a run longer than HOLD_MAX is released unrepaired).
    """

    def __init__(self, idx: SourceIndex) -> None:
        self.idx = idx
        self.events: List[dict] = []
        self._blocks: Dict[Any, Tuple[str, _Holder]] = {}  # index -> ("text" | "json", holder)

    def _feed(self, kind: str, h: _Holder, s: str) -> str:
        where = "content" if kind == "text" else "tool_args"
        safe, raw = h.feed(s)
        if raw:
            self.events.append({"where": where, "kind": "hold_overflow", "chars": len(raw)})
        return (_fix(safe, self.idx, where, self.events) if safe else safe) + raw

    def _flush(self, i: Any) -> List[Dict[str, Any]]:
        kind, h = self._blocks.pop(i, (None, None))
        if h is None:
            return []
        where = "content" if kind == "text" else "tool_args"
        tail = h.flush()
        tail = _fix(tail, self.idx, where, self.events) if tail else tail
        if not tail:
            return []
        delta = ({"type": "text_delta", "text": tail} if kind == "text"
                 else {"type": "input_json_delta", "partial_json": tail})
        return [{"type": "content_block_delta", "index": i, "delta": delta}]

    def _flush_all(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for i in sorted(self._blocks, key=str):
            out += self._flush(i)
        return out

    def event(self, obj: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.idx.exact or not isinstance(obj, dict):
            return [obj]
        t = obj.get("type")
        i = obj.get("index")
        if t == "content_block_start":
            cb = obj.get("content_block")
            if isinstance(cb, dict):
                if cb.get("type") == "text":
                    self._blocks[i] = ("text", _Holder())
                    if isinstance(cb.get("text"), str) and cb["text"]:
                        cb["text"] = self._feed("text", self._blocks[i][1], cb["text"])
                elif cb.get("type") in _TOOL_USE:
                    self._blocks[i] = ("json", _Holder())
                    if cb.get("input"):
                        _fix_input(cb, self.idx, self.events)
        elif t == "content_block_delta":
            d = obj.get("delta")
            if isinstance(d, dict):
                if d.get("type") == "text_delta" and isinstance(d.get("text"), str) and d["text"]:
                    kind, h = self._blocks.setdefault(i, ("text", _Holder()))
                    if kind == "text":
                        d["text"] = self._feed(kind, h, d["text"])
                elif (d.get("type") == "input_json_delta" and isinstance(d.get("partial_json"), str)
                      and d["partial_json"]):
                    kind, h = self._blocks.setdefault(i, ("json", _Holder()))
                    if kind == "json":
                        d["partial_json"] = self._feed(kind, h, d["partial_json"])
        elif t == "content_block_stop":
            return self._flush(i) + [obj]
        elif t in ("message_delta", "message_stop", "error"):
            # held text is real output: send it before the stream moves on or fails
            return self._flush_all() + [obj]
        return [obj]

    def finish(self) -> List[Dict[str, Any]]:
        """Deltas for whatever is still held (the stream ended early)."""
        return self._flush_all()
