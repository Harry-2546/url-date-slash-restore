"""Repair OpenAI Responses API responses (plain and streamed) against their request.

The same rules as the Chat Completions adapter, on the Responses wire format
(``POST /v1/responses``, as served by vLLM, SGLang, llama.cpp and others, and
the only format Codex CLI speaks). No network code here.

Sources:

- ``instructions``: trusted.
- ``input`` items of role ``system`` or ``developer``: trusted.
- Tool output items (types ending in ``_output``, such as
  ``function_call_output`` and ``custom_tool_call_output``, and the
  ``output`` of ``mcp_call`` items): trusted.
- ``input`` as a plain string, and items of role ``user``: untrusted.
- Everything the assistant wrote (messages, calls, reasoning) is never
  indexed.

Only what the request carries is indexed. A request that continues an earlier
one with ``previous_response_id`` does not repeat the earlier turns, so their
URLs are not sources (clients that send the full ``input``, as Codex does,
are not affected).

Repaired: ``output_text`` parts of messages, the ``arguments`` of
``function_call`` and ``mcp_call`` items, the ``input`` of
``custom_tool_call`` items (freeform tools such as Codex's ``apply_patch``),
the ``code`` of ``code_interpreter_call`` items, and the ``action.command``
of ``local_shell_call`` items. Reasoning and
``url_citation`` annotations are left alone.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .matcher import SourceIndex, repair_value
from .openai_compat import _MAX_MESSAGE_CHARS, _fix, _Holder, _text

_TRUSTED_ROLES = {"system": True, "developer": True, "user": False}


def _add(idx: SourceIndex, content: Any, trusted: bool) -> None:
    t = _text(content)[:_MAX_MESSAGE_CHARS]
    if "http" in t:
        idx.add_text(t, trusted=trusted)


def index_responses_request(payload: Dict[str, Any], index: Optional[SourceIndex] = None) -> SourceIndex:
    """Index the URLs in the sources of a Responses API request."""
    idx = index if index is not None else SourceIndex()
    if not isinstance(payload, dict):
        return idx
    if payload.get("instructions"):
        _add(idx, payload["instructions"], True)
    inp = payload.get("input")
    if isinstance(inp, str):
        _add(idx, inp, False)
        return idx
    for item in inp or ():
        if not isinstance(item, dict):
            continue
        t = str(item.get("type") or "message")
        if t == "message":
            role = item.get("role")
            if role in _TRUSTED_ROLES:
                _add(idx, item.get("content"), _TRUSTED_ROLES[role])
        elif t.endswith("_output"):
            _add(idx, item.get("output"), True)
        elif t == "mcp_call" and item.get("output"):
            _add(idx, item["output"], True)
    return idx


def _fix_item(item: Any, idx: SourceIndex, events: List[dict]) -> None:
    """Repair one output item IN PLACE."""
    if not isinstance(item, dict):
        return
    t = item.get("type")
    name = item.get("name")
    tool = {"tool": name} if name else {}
    if t == "message":
        for part in item.get("content") or ():
            if isinstance(part, dict) and part.get("type") == "output_text" and "text" in part:
                part["text"] = _fix(part["text"], idx, "content", events)
    elif t in ("function_call", "mcp_call") and "arguments" in item:
        ev: List[dict] = []
        item["arguments"] = _fix(item["arguments"], idx, "tool_args", ev)
        events.extend({**tool, **e} for e in ev)
    elif t == "custom_tool_call" and "input" in item:
        ev = []
        item["input"] = _fix(item["input"], idx, "tool_args", ev)
        events.extend({**tool, **e} for e in ev)
    elif t == "code_interpreter_call" and "code" in item:
        item["code"] = _fix(item["code"], idx, "tool_args", events)
    elif t == "local_shell_call" and isinstance(item.get("action"), dict) and "command" in item["action"]:
        fixed, ev = repair_value(item["action"]["command"], idx)
        if ev:
            item["action"]["command"] = fixed
            events.extend({"where": "tool_args", **e} for e in ev)


def repair_response(resp: Dict[str, Any], idx: SourceIndex) -> List[dict]:
    """Repair a non-streamed Responses API ``response`` object IN PLACE; return events."""
    events: List[dict] = []
    if not idx.exact or not isinstance(resp, dict):
        return events
    for item in resp.get("output") or ():
        _fix_item(item, idx, events)
    return events


# delta event type -> (kind, delta field, done event type, done field)
_DELTAS = {
    "response.output_text.delta": ("content", "delta", "response.output_text.done", "text"),
    "response.function_call_arguments.delta": ("tool_args", "delta",
                                               "response.function_call_arguments.done", "arguments"),
    "response.custom_tool_call_input.delta": ("tool_args", "delta",
                                              "response.custom_tool_call_input.done", "input"),
    "response.mcp_call_arguments.delta": ("tool_args", "delta", "response.mcp_call_arguments.done", "arguments"),
    "response.code_interpreter_call_code.delta": ("tool_args", "delta",
                                                  "response.code_interpreter_call_code.done", "code"),
}
_DONES = {v[2]: (k, v[0], v[3]) for k, v in _DELTAS.items()}
_TERMINAL = ("response.completed", "response.incomplete", "response.failed")
_ADDRESS = ("item_id", "output_index", "content_index")


class ResponsesStreamRepairer:
    """Repair a streamed Responses API response event by event.

    Call :meth:`event` with each parsed ``data:`` object. It returns the list
    of objects to send, in order. Usually that is just the (modified) object
    itself, but before a ``*.done`` event (or ``response.output_item.done``,
    ``response.completed``, ``response.incomplete``, ``response.failed`` or
    ``error``, if no ``*.done`` came) it first returns one ``*.delta`` event
    carrying the text that was still held back. The SSE event name of every
    object is its ``type``. At the end of the stream call :meth:`finish` and
    send what it returns.

    The ``*.done`` events, ``response.output_item.done`` items and the final
    ``response`` object repeat the whole text, and are repaired the same way,
    so they spell what the deltas spelled. When an event is inserted, the
    ``sequence_number`` of every later event is shifted by one, so the
    numbers stay consecutive. A decision is logged once per stream even
    though the done events repeat it.
    """

    def __init__(self, idx: SourceIndex) -> None:
        self.idx = idx
        self.events: List[dict] = []
        self._seen: set = set()
        # (output_index, content_index or None) -> (delta type, address fields, holder)
        self._open: Dict[Tuple[Any, Any], Tuple[str, Dict[str, Any], _Holder]] = {}
        self._names: Dict[Any, str] = {}  # output_index -> tool name, from output_item.added
        self._shift = 0
        self._last_seq: Optional[int] = None

    def _log(self, ev: List[dict]) -> None:
        for e in ev:
            key = tuple(sorted((k, str(v)) for k, v in e.items()))
            if key not in self._seen:
                self._seen.add(key)
                self.events.append(e)

    def _rep(self, s: str, where: str, oi: Any = None) -> str:
        ev: List[dict] = []
        out = _fix(s, self.idx, where, ev) if s else s
        name = self._names.get(oi) if where == "tool_args" else None
        self._log([{"tool": name, **e} for e in ev] if name else ev)
        return out

    def _feed(self, h: _Holder, s: str, where: str, oi: Any) -> str:
        safe, raw = h.feed(s)
        if raw:
            self._log([{"where": where, "kind": "hold_overflow", "chars": len(raw)}])
        return self._rep(safe, where, oi) + raw

    def _flush(self, key: Tuple[Any, Any]) -> List[Dict[str, Any]]:
        entry = self._open.pop(key, None)
        if entry is None:
            return []
        dtype, addr, h = entry
        tail = self._rep(h.flush(), _DELTAS[dtype][0], key[0])
        if not tail:
            return []
        out: Dict[str, Any] = {"type": dtype, **addr, "delta": tail}
        if dtype == "response.output_text.delta":
            out["logprobs"] = []
        return [out]

    def _flush_where(self, pred) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for key in sorted((k for k in self._open if pred(k)), key=str):
            out += self._flush(key)
        return out

    def _number(self, objs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Give inserted events (all but the last) consecutive sequence numbers.

        Only when the stream numbers its events; otherwise nothing is added.
        """
        last = objs[-1]
        seq = last.get("sequence_number")
        if isinstance(seq, int) and not isinstance(seq, bool):
            base = seq + self._shift
            for k, o in enumerate(objs[:-1]):
                o["sequence_number"] = base + k
            self._shift += len(objs) - 1
            last["sequence_number"] = seq + self._shift
            self._last_seq = last["sequence_number"]
        return objs

    def event(self, obj: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.idx.exact or not isinstance(obj, dict):
            return [obj]
        t = obj.get("type")
        key = (obj.get("output_index"), obj.get("content_index"))
        pre: List[Dict[str, Any]] = []
        if t in _DELTAS:
            d = obj.get("delta")
            if isinstance(d, str) and d:
                entry = self._open.get(key)
                if entry is None or entry[0] != t:
                    pre = self._flush(key)
                    addr = {k: obj[k] for k in _ADDRESS if k in obj}
                    entry = self._open[key] = (t, addr, _Holder())
                obj["delta"] = self._feed(entry[2], d, _DELTAS[t][0], key[0])
        elif t in _DONES:
            _, where, field = _DONES[t]
            pre = self._flush(key)
            if isinstance(obj.get(field), str):
                obj[field] = self._rep(obj[field], where, key[0])
        elif t == "response.content_part.done":
            pre = self._flush(key)
            part = obj.get("part")
            if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                part["text"] = self._rep(part["text"], "content")
        elif t in ("response.output_item.added", "response.output_item.done"):
            item = obj.get("item")
            if isinstance(item, dict) and item.get("name"):
                self._names[obj.get("output_index")] = item["name"]
            if t == "response.output_item.done":
                oi = obj.get("output_index")
                pre = self._flush_where(lambda k: k[0] == oi)
            ev: List[dict] = []
            _fix_item(obj.get("item"), self.idx, ev)
            self._log(ev)
        elif t in _TERMINAL or t == "error":
            pre = self._flush_where(lambda k: True)
            r = obj.get("response")
            if isinstance(r, dict):
                ev = []
                for item in r.get("output") or ():
                    _fix_item(item, self.idx, ev)
                self._log(ev)
        return self._number(pre + [obj])

    def finish(self) -> List[Dict[str, Any]]:
        """Deltas for whatever is still held (the stream ended early)."""
        out = self._flush_where(lambda k: True)
        if out and self._last_seq is not None:
            for o in out:
                self._last_seq += 1
                o["sequence_number"] = self._last_seq
        return out
