"""Repair OpenAI Chat Completions responses (plain and streamed) against their request.

No network code here: these functions take and return the JSON objects of the
OpenAI wire format, so any proxy, SDK wrapper or gateway can call them.

Sources are the URLs in the request's non-assistant messages. Tool results
and system/developer prompts are trusted; user text is an untrusted source
(a pasted link may itself be the broken spelling), see matcher.py for what
that changes. Assistant messages are never indexed: an earlier broken reply
would otherwise become a "source" and shield the same broken URL from
repair. Because every chat request carries the whole conversation, the index
is rebuilt per request and nothing is stored.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .matcher import _CONT_RE, URL_RE, SourceIndex, _cut_inside, repair

# role -> trusted
SOURCE_ROLES = {"system": True, "developer": True, "tool": True, "function": True, "user": False}
_MAX_MESSAGE_CHARS = 2_000_000


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(content)


def index_messages(messages: Iterable[Any], index: Optional[SourceIndex] = None) -> SourceIndex:
    """Index the URLs in the source messages of a chat request."""
    idx = index if index is not None else SourceIndex()
    for m in messages or ():
        if isinstance(m, dict) and m.get("role") in SOURCE_ROLES:
            t = _text(m.get("content"))[:_MAX_MESSAGE_CHARS]
            if "http" in t:
                idx.add_text(t, trusted=SOURCE_ROLES[m["role"]])
    return idx


def _fix(text: Any, idx: SourceIndex, where: str, events: List[dict]) -> Any:
    if not isinstance(text, str) or "http" not in text:
        return text
    fixed, ev = repair(text, idx)
    for e in ev:
        events.append({"where": where, **e})
    return fixed


def repair_completion(resp: Dict[str, Any], idx: SourceIndex) -> List[dict]:
    """Repair a non-streamed chat.completion object IN PLACE; return events.

    Touches choices[].message.content, .tool_calls[].function.arguments and
    the legacy .function_call.arguments. Arguments are repaired as raw text:
    a URL inside a JSON string ends at the closing quote or a backslash
    escape, so the JSON formatting is preserved byte for byte. Reasoning
    fields are left alone. A choice whose content was repaired has its
    ``logprobs`` set to None: the token list no longer spells the content.
    """
    events: List[dict] = []
    if not idx.exact:
        return events
    for ch in resp.get("choices") or ():
        msg = ch.get("message") if isinstance(ch, dict) else None
        if not isinstance(msg, dict):
            continue
        before = len(events)
        if "content" in msg:
            msg["content"] = _fix(msg["content"], idx, "content", events)
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and "arguments" in fn:
                fn["arguments"] = _fix(fn["arguments"], idx, "tool_args", events)
        fc = msg.get("function_call")
        if isinstance(fc, dict) and "arguments" in fc:
            fc["arguments"] = _fix(fc["arguments"], idx, "tool_args", events)
        if ch.get("logprobs") and any(e["kind"] == "repaired" and e["where"] == "content"
                                      for e in events[before:]):
            ch["logprobs"] = None
    return events


_PREFIXES = ("https://", "http://")


def _safe_cut(buf: str) -> int:
    """Length of the prefix of *buf* that can be released now.

    Holds back a URL that runs to the end of the buffer (more of it may still
    arrive) and a trailing fragment that could be the start of one ("ht",
    "https:/"). Everything before that cannot change any more.
    """
    # Start of the run at the end of buf that a continuation could cover,
    # found once so many cut URLs in one chunk stay linear.
    run = len(buf)
    while run and _CONT_RE.match(buf, run - 1, run).end() == run:
        run -= 1
    for m in URL_RE.finditer(buf):
        if m.end() == len(buf) or (
                m.end() >= run and _cut_inside(m.group(0), buf, m.end())):
            # A URL still being written, or one cut at its own ")", "]", "}" or
            # at an ideograph whose rest is still arriving: repair() compares
            # that rest with the source's, and a partial rest can equal a
            # shorter source's. The rest may contain further URLs (adjacent
            # Markdown links), so the earliest such URL is held, not the last.
            # Chinese text glued onto a link is held until the next space or
            # punctuation.
            return m.start()
    for k in range(min(len(buf), 8), 0, -1):
        tail = buf[-k:]
        if any(p.startswith(tail) for p in _PREFIXES):
            return len(buf) - k
    return len(buf)


# Longest URL run held back while it is still being written. Real URLs are far
# shorter; past this the run is released as written (unrepaired) so a model
# emitting an endless URL-like run cannot stall the stream or grow memory.
HOLD_MAX = 8192


class _Holder:
    """Delays just enough streamed text that every URL is seen whole."""

    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = ""

    def feed(self, s: str) -> Tuple[str, str]:
        """Add *s*; return (text safe to repair, text to release unrepaired)."""
        self.buf += s
        cut = _safe_cut(self.buf)
        out, self.buf = self.buf[:cut], self.buf[cut:]
        if len(self.buf) > HOLD_MAX:
            raw, self.buf = self.buf, ""
            return out, raw
        return out, ""

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out


class TextStreamRepairer:
    """Repair one stream of plain text deltas (any framework's streamed reply).

    ``feed(delta)`` returns the text that can be forwarded now (repaired),
    holding back only a URL that is still being written; ``flush()`` returns
    the rest when the stream ends. Decisions collect in ``events``.
    """

    def __init__(self, idx: SourceIndex, where: str = "content") -> None:
        self.idx = idx
        self.where = where
        self.events: List[dict] = []
        self._h = _Holder()

    def feed(self, s: str) -> str:
        """If this raises, the held text is as it was before the call."""
        if not s or not self.idx.exact:
            return s
        prev = self._h.buf
        try:
            safe, raw = self._h.feed(s)
            out = _fix(safe, self.idx, self.where, self.events) + raw
        except Exception:
            self._h.buf = prev
            raise
        if raw:
            self.events.append({"where": self.where, "kind": "hold_overflow", "chars": len(raw)})
        return out

    def flush(self, repair: bool = True) -> str:
        """Release what is held; ``repair=False`` returns it as written (for error
        paths). If this raises, the text stays held."""
        held = self._h.buf
        out = _fix(held, self.idx, self.where, self.events) if repair else held
        self._h.buf = ""
        return out


class StreamRepairer:
    """Repair a streamed chat completion chunk by chunk.

    Call :meth:`chunk` with each parsed ``data:`` object and forward what it
    returns; call :meth:`finish` when ``[DONE]`` (or the end of the stream)
    arrives and forward the chunk it returns, if any, before ``[DONE]``.

    Text that cannot be part of a URL passes straight through. Only a URL
    still being written (and a trailing "http"-like fragment) is held, and it
    is released, repaired, as soon as a character ends it, or when the
    choice finishes (a run longer than HOLD_MAX is released unrepaired).
    Content, tool-call arguments and legacy function_call arguments are
    handled the same way, per choice and per call. Chunks are modified in
    place. ``logprobs`` pass through untouched: with text held back they no
    longer line up chunk by chunk with the content, and a repaired URL is not
    what the tokens spell.
    """

    def __init__(self, idx: SourceIndex) -> None:
        self.idx = idx
        self.events: List[dict] = []
        self._content: Dict[int, _Holder] = {}
        self._args: Dict[Tuple[int, Any], _Holder] = {}  # (choice, tool index or "fc")
        self._finished: set = set()
        self._template: Dict[str, Any] = {"object": "chat.completion.chunk"}

    def _rep(self, s: str, where: str) -> str:
        return _fix(s, self.idx, where, self.events) if s else s

    def _feed(self, h: _Holder, s: str, where: str) -> str:
        safe, raw = h.feed(s)
        if raw:
            self.events.append({"where": where, "kind": "hold_overflow", "chars": len(raw)})
        return self._rep(safe, where) + raw

    def _flush_choice(self, i: int, delta: Dict[str, Any]) -> None:
        h = self._content.pop(i, None)
        tail = self._rep(h.flush(), "content") if h else ""
        if tail:
            delta["content"] = (delta.get("content") or "") + tail
        for (ci, j) in sorted((k for k in self._args if k[0] == i), key=lambda k: str(k[1])):
            tail = self._rep(self._args.pop((ci, j)).flush(), "tool_args")
            if not tail:
                continue
            if j == "fc":
                fc = delta.setdefault("function_call", {})
                fc["arguments"] = (fc.get("arguments") or "") + tail
                continue
            calls = delta.setdefault("tool_calls", [])
            for tc in calls:
                if isinstance(tc, dict) and tc.get("index", 0) == j:
                    fn = tc.setdefault("function", {})
                    fn["arguments"] = (fn.get("arguments") or "") + tail
                    break
            else:
                calls.append({"index": j, "function": {"arguments": tail}})

    def chunk(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        if not self.idx.exact or not isinstance(obj, dict):
            return obj
        self._template.update({k: obj[k] for k in ("id", "object", "created", "model", "system_fingerprint")
                               if k in obj})
        for ch in obj.get("choices") or ():
            if not isinstance(ch, dict):
                continue
            i = ch.get("index", 0)
            delta = ch.get("delta")
            if isinstance(delta, dict):
                c = delta.get("content")
                if isinstance(c, str) and c:
                    delta["content"] = self._feed(self._content.setdefault(i, _Holder()), c, "content")
                for tc in delta.get("tool_calls") or ():
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    a = fn.get("arguments") if isinstance(fn, dict) else None
                    if isinstance(a, str) and a:
                        h = self._args.setdefault((i, tc.get("index", 0)), _Holder())
                        fn["arguments"] = self._feed(h, a, "tool_args")
                fc = delta.get("function_call")
                a = fc.get("arguments") if isinstance(fc, dict) else None
                if isinstance(a, str) and a:
                    fc["arguments"] = self._feed(self._args.setdefault((i, "fc"), _Holder()), a, "tool_args")
            if ch.get("finish_reason"):
                if not isinstance(delta, dict):
                    delta = ch["delta"] = {}
                self._flush_choice(i, delta)
                self._finished.add(i)
        return obj

    def finish(self) -> Optional[Dict[str, Any]]:
        """A chunk with whatever is still held (stream ended without finish_reason), else None."""
        pending = sorted({i for i in self._content} | {i for i, _ in self._args})
        if not pending:
            return None
        choices = []
        for i in pending:
            delta: Dict[str, Any] = {}
            self._flush_choice(i, delta)
            if delta:
                choices.append({"index": i, "delta": delta, "finish_reason": None})
        if not choices:
            return None
        out = dict(self._template)
        out["choices"] = choices
        return out
