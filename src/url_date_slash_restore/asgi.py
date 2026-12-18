"""ASGI middleware that repairs date-slash URL rewrites inside the model server.

For servers that accept ASGI middleware, such as vLLM's OpenAI-compatible
server (FastAPI)::

    vllm serve Qwen/Qwen4-35B-A3B --middleware url_date_slash_restore.asgi.URLDateSlashRestoreMiddleware

It repairs the same routes as the proxy, plain and streamed: POST
``.../chat/completions``, ``.../v1/responses`` and ``.../v1/messages``. The
request body is read once to collect the source URLs and replayed to the app;
every other request passes straight through. ``URL_DATE_SLASH_RESTORE_LOG``
and ``URL_DATE_SLASH_RESTORE_DISABLE`` work as in the proxy. No dependency
beyond the standard library.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .anthropic_compat import AnthropicStreamRepairer, index_anthropic_request, repair_message
from .openai_compat import StreamRepairer, index_messages, repair_completion
from .responses_compat import ResponsesStreamRepairer, index_responses_request, repair_response

logger = logging.getLogger("url_date_slash_restore.asgi")
NL = b"\n"
_INDEX = {"chat": lambda p: index_messages(p["messages"]), "responses": index_responses_request,
          "anthropic": index_anthropic_request}
_REPAIR = {"chat": repair_completion, "responses": repair_response, "anthropic": repair_message}


def _disabled() -> bool:
    return os.environ.get("URL_DATE_SLASH_RESTORE_DISABLE", "").lower() in {"1", "true", "yes", "on"}


def api_for(method: str, path: str) -> Optional[str]:
    """Same routing as the proxy: "chat", "responses", "anthropic", or None."""
    if method != "POST":
        return None
    path = path.rstrip("/")
    if path.endswith("/chat/completions"):
        return "chat"
    if path.endswith("/v1/responses"):
        return "responses"
    if path.endswith("/v1/messages"):
        return "anthropic"
    return None


def _log(events: List[dict], **extra: Any) -> None:
    if not events:
        return
    for e in events:
        logger.info("%s %s -> %s", e.get("kind"), e.get("from", e.get("url")), e.get("to", ""))
    path = os.environ.get("URL_DATE_SLASH_RESTORE_LOG")
    if not path:
        return
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    try:
        with open(path, "a", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps({"ts": ts, **extra, **e}, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write %s", path, exc_info=True)


class _Lines:
    """Split an SSE byte stream into lines (without the newline)."""

    def __init__(self) -> None:
        self.buf = b""

    def feed(self, data: bytes) -> List[bytes]:
        self.buf += data
        *lines, self.buf = self.buf.split(NL)
        return [ln.rstrip(b"\r") for ln in lines]

    def rest(self) -> List[bytes]:
        out = [self.buf.rstrip(b"\r")] if self.buf else []
        self.buf = b""
        return out


class ChatSSE:
    """Chat Completions SSE, line by line (mirrors proxy._stream)."""

    def __init__(self, idx) -> None:
        self.rep = StreamRepairer(idx)
        self.lines = _Lines()
        self.done = False
        self.at_boundary = True

    def _data(self, obj: Dict[str, Any]) -> bytes:
        return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + NL

    def _tail(self) -> bytes:
        tail = self.rep.finish()
        if tail is None:
            return b""
        return (b"" if self.at_boundary else NL) + self._data(tail) + NL

    def _line(self, line: bytes) -> bytes:
        if not line.startswith(b"data:"):
            self.at_boundary = not line
            return line + NL
        data = line[5:].strip()
        if data == b"[DONE]":
            out = self._tail()
            self.done = True
            self.at_boundary = False
            return out + line + NL
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            self.at_boundary = False
            return line + NL
        self.at_boundary = False
        return self._data(self.rep.chunk(obj))

    def feed(self, data: bytes) -> bytes:
        return b"".join(self._line(ln) for ln in self.lines.feed(data))

    def close(self) -> bytes:
        out = b"".join(self._line(ln) for ln in self.lines.rest())
        if not self.done:
            out += self._tail()
        return out

    @property
    def events(self) -> List[dict]:
        return self.rep.events


class EventSSE:
    """Anthropic / Responses SSE, event by event (mirrors proxy._stream_events)."""

    def __init__(self, rep) -> None:
        self.rep = rep
        self.lines = _Lines()
        self.pending: List[bytes] = []

    @staticmethod
    def _event_bytes(obj: Dict[str, Any]) -> bytes:
        name = str(obj.get("type", "message")).encode("utf-8")
        return b"event: " + name + NL + b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + NL + NL

    def _event(self, lines: List[bytes], terminated: bool) -> bytes:
        data_at = [k for k, ln in enumerate(lines) if ln.startswith(b"data:")]
        out = b""
        if len(data_at) == 1:
            try:
                obj = json.loads(lines[data_at[0]][5:].strip())
            except (ValueError, UnicodeDecodeError):
                obj = None
            objs = self.rep.event(obj) if isinstance(obj, dict) else None
            if objs:
                out += b"".join(self._event_bytes(extra) for extra in objs[:-1])
                lines = list(lines)
                lines[data_at[0]] = b"data: " + json.dumps(objs[-1], ensure_ascii=False).encode("utf-8")
        return out + b"".join(ln + NL for ln in lines) + (NL if terminated else b"")

    def feed(self, data: bytes) -> bytes:
        out = b""
        for line in self.lines.feed(data):
            if line:
                self.pending.append(line)
            else:
                out += self._event(self.pending, True)
                self.pending = []
        return out

    def close(self) -> bytes:
        out = b""
        for line in self.lines.rest():  # same framing as feed(): a blank line ends an event
            if line:
                self.pending.append(line)
            else:
                out += self._event(self.pending, True)
                self.pending = []
        terminated = True
        if self.pending:
            out += self._event(self.pending, False)
            terminated = False
            self.pending = []
        tail = self.rep.finish()
        if tail:
            out += (b"" if terminated else NL) + b"".join(self._event_bytes(o) for o in tail)
        return out

    @property
    def events(self) -> List[dict]:
        return self.rep.events


Scope = Dict[str, Any]
Message = Dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


class URLDateSlashRestoreMiddleware:
    """Pure ASGI middleware; add with ``app.add_middleware(...)`` or vLLM's ``--middleware``."""

    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        api = None
        if scope.get("type") == "http" and not _disabled():
            api = api_for(scope.get("method", ""), scope.get("path", ""))
        if api is None:
            await self.app(scope, receive, send)
            return

        chunks: List[bytes] = []
        while True:
            msg = await receive()
            if msg["type"] != "http.request":  # client went away before the body arrived
                await self.app(scope, _replay([msg], receive), send)
                return
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        body = b"".join(chunks)
        replay = _replay([{"type": "http.request", "body": body, "more_body": False}], receive)

        idx = None
        payload: Any = None
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            payload = None
        if isinstance(payload, dict):
            ok = isinstance(payload.get("input"), (str, list)) if api == "responses" \
                else isinstance(payload.get("messages"), list)
            if ok:
                try:
                    idx = _INDEX[api](payload)
                except Exception:  # noqa: BLE001 - never break a request over indexing
                    logger.warning("could not index request", exc_info=True)
        if idx is None or not idx.exact:
            await self.app(scope, replay, send)
            return
        responder = _Responder(send, api, idx, payload.get("model"))
        try:
            await self.app(scope, replay, responder.send)
        finally:
            responder.flush_log()  # also when the client went away mid-stream


def _replay(first: List[Message], receive: Receive) -> Receive:
    queue = list(first)

    async def _receive() -> Message:
        if queue:
            return queue.pop(0)
        return await receive()

    return _receive


class _Responder:
    def __init__(self, send: Send, api: str, idx, model: Any) -> None:
        self._send, self.api, self.idx, self.model = send, api, idx, model
        self.mode = "pass"
        self.start: Optional[Message] = None
        self.buf: List[bytes] = []
        self.sse: Any = None
        self.logged = False

    def flush_log(self) -> None:
        if self.sse is not None and not self.logged:
            self.logged = True
            _log(self.sse.events, api=self.api, stream=True)

    async def send(self, msg: Message) -> None:
        kind = msg.get("type")
        if kind == "http.response.start":
            headers = [(bytes(k), bytes(v)) for k, v in msg.get("headers", ())]  # may be a one-shot iterable
            msg = {**msg, "headers": headers}
            status = msg.get("status", 200)
            ctype = next((v for k, v in headers if k.lower() == b"content-type"), b"").decode("latin-1").lower()
            encoded = any(k.lower() == b"content-encoding" for k, _ in headers)
            if not 200 <= status < 300 or status == 204 or encoded:
                self.mode = "pass"
            elif "text/event-stream" in ctype:
                self.mode = "sse"
                self.sse = ChatSSE(self.idx) if self.api == "chat" else EventSSE(
                    AnthropicStreamRepairer(self.idx) if self.api == "anthropic" else ResponsesStreamRepairer(self.idx))
                msg = {**msg, "headers": [(k, v) for k, v in headers if k.lower() != b"content-length"]}
            elif "json" in ctype:
                self.mode = "json"
                self.start = msg
                return  # held until the body is complete, so Content-Length can be fixed
            await self._send(msg)
            return
        if kind != "http.response.body" or self.mode == "pass":
            await self._send(msg)
            return
        body = msg.get("body", b"")
        more = msg.get("more_body", False)
        if self.mode == "sse":
            out = self.sse.feed(body)
            if not more:
                out += self.sse.close()
                self.flush_log()
            if out or not more:
                await self._send({"type": "http.response.body", "body": out, "more_body": more})
            return
        self.buf.append(body)
        if more:
            return
        raw = b"".join(self.buf)
        out = raw
        try:
            data = json.loads(raw)
            events = _REPAIR[self.api](data, self.idx) if isinstance(data, dict) else []
            _log(events, api=self.api, model=self.model, stream=False)
            if any(e["kind"] == "repaired" for e in events):
                out = json.dumps(data, ensure_ascii=False).encode("utf-8")
        except (ValueError, UnicodeDecodeError):
            pass
        start = self.start or {"type": "http.response.start", "status": 200, "headers": []}
        headers = [(k, v) for k, v in start.get("headers", []) if k.lower() not in (b"content-length", b"transfer-encoding")]
        headers.append((b"content-length", str(len(out)).encode("latin-1")))
        await self._send({**start, "headers": headers})
        await self._send({"type": "http.response.body", "body": out, "more_body": False})
