"""Reverse proxy for OpenAI- and Anthropic-style APIs that repairs date-slash URL rewrites.

    agent ──> url-date-slash-restore-proxy ──> vLLM / SGLang / llama.cpp / any /v1 server

POST .../chat/completions (OpenAI Chat Completions), POST .../responses
(OpenAI Responses) and POST .../messages (Anthropic Messages) are repaired,
plain and streamed: the URLs in the request are the sources, and the
response's text and tool-call arguments are restored against them. Every other request is passed through
untouched. Nothing is stored between requests.

Run:  url-date-slash-restore-proxy --upstream http://127.0.0.1:8000 --port 8040
Then point the agent's base_url at http://127.0.0.1:8040/v1 instead.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, web

from .anthropic_compat import AnthropicStreamRepairer, index_anthropic_request, repair_message
from .openai_compat import StreamRepairer, index_messages, repair_completion
from .responses_compat import ResponsesStreamRepairer, index_responses_request, repair_response

logger = logging.getLogger("url_date_slash_restore.proxy")
_CLIENT = web.AppKey("client", ClientSession)
NL = b"\n"

# Hop-by-hop headers (RFC 9110 7.6.1) plus the ones aiohttp recomputes.
_DROP_REQ = {"host", "content-length", "connection", "keep-alive", "proxy-connection", "te", "trailer",
             "transfer-encoding", "upgrade", "accept-encoding"}
_DROP_RESP = {"content-length", "connection", "keep-alive", "transfer-encoding", "content-encoding",
              "proxy-connection", "trailer", "upgrade"}


def _disabled() -> bool:
    return os.environ.get("URL_DATE_SLASH_RESTORE_DISABLE", "").lower() in {"1", "true", "yes", "on"}


class _Log:
    def __init__(self, path: Optional[str]) -> None:
        self.path = Path(path) if path else None

    def write(self, events: List[dict], **extra: Any) -> None:
        if not events:
            return
        for e in events:
            logger.info("%s %s -> %s", e.get("kind"), e.get("from", e.get("url")), e.get("to", ""))
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            ts = datetime.datetime.now().isoformat(timespec="seconds")
            with self.path.open("a", encoding="utf-8") as f:
                for e in events:
                    f.write(json.dumps({"ts": ts, **extra, **e}, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("could not write %s", self.path, exc_info=True)


def _api(request: web.Request) -> Optional[str]:
    """"chat", "responses", "anthropic" for the APIs that are repaired, else None (pass through)."""
    if request.method != "POST":
        return None
    path = request.path.rstrip("/")
    if path.endswith("/chat/completions"):
        return "chat"
    # Not /v1/responses/{id}, /v1/responses/{id}/cancel or /v1/responses/input_tokens.
    if path.endswith("/v1/responses"):
        return "responses"
    # Anthropic clients always call {base}/v1/messages. Not /v1/messages/count_tokens,
    # nor other "*/messages" APIs such as OpenAI Assistants' /v1/threads/{id}/messages.
    if path.endswith("/v1/messages"):
        return "anthropic"
    return None


async def _sse_lines(resp):
    """Yield complete lines (bytes, without the newline) from an SSE body."""
    buf = b""
    async for chunk in resp.content.iter_any():
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for line in lines:
            yield line.rstrip(b"\r")
    if buf:
        yield buf.rstrip(b"\r")


def _upstream_url(upstream: str, path: str, path_qs: str) -> str:
    """Join the request onto --upstream, accepting it with or without its API prefix.

    ``--upstream http://host:13305/api/v1`` with a request for ``/api/v1/chat/completions``
    goes to ``/api/v1/chat/completions``, not ``/api/v1/api/v1/...``; a ``/v1`` upstream
    also accepts clients that call ``/v1/...`` on the proxy.
    """
    parts = urlsplit(upstream)
    origin = f"{parts.scheme}://{parts.netloc}"
    base_path = parts.path.rstrip("/")
    if base_path and (path == base_path or path.startswith(base_path + "/")):
        return origin + path_qs
    if base_path.endswith("/v1") and path.startswith("/v1/"):
        return origin + base_path[:-3] + path_qs
    return origin + base_path + path_qs


def make_app(upstream: str, log_path: Optional[str] = None) -> web.Application:
    upstream = upstream.rstrip("/")
    log = _Log(log_path)

    async def on_startup(app: web.Application) -> None:
        app[_CLIENT] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=30), auto_decompress=True)

    async def on_cleanup(app: web.Application) -> None:
        await app[_CLIENT].close()

    async def handle(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQ}
        url = _upstream_url(upstream, request.rel_url.path, request.rel_url.path_qs)

        payload: Optional[Dict[str, Any]] = None
        api = None if _disabled() else _api(request)
        if api is not None:
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                payload = None
            if not isinstance(payload, dict):
                payload = None
            elif api == "responses":
                if not isinstance(payload.get("input"), (str, list)):
                    payload = None
            elif not isinstance(payload.get("messages"), list):
                payload = None

        client: ClientSession = request.app[_CLIENT]
        upstream_resp = await client.request(request.method, url, data=body, headers=headers)
        try:
            resp_headers = {k: v for k, v in upstream_resp.headers.items() if k.lower() not in _DROP_RESP}
            ctype = upstream_resp.headers.get("Content-Type", "")
            idx = None
            if payload is not None:
                idx = _INDEX[api](payload)

            # Not a chat call, nothing to repair against, or an upstream error: pass through.
            if idx is None or not idx.exact or upstream_resp.status >= 400:
                out = web.StreamResponse(status=upstream_resp.status, reason=upstream_resp.reason,
                                         headers=resp_headers)
                await out.prepare(request)
                async for chunk in upstream_resp.content.iter_any():
                    await out.write(chunk)
                await out.write_eof()
                return out

            if "text/event-stream" in ctype:
                if api == "chat":
                    return await _stream(request, upstream_resp, resp_headers, idx, log)
                rep = AnthropicStreamRepairer(idx) if api == "anthropic" else ResponsesStreamRepairer(idx)
                return await _stream_events(request, upstream_resp, resp_headers, rep, log, api)

            raw = await upstream_resp.read()
            try:
                data = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                return web.Response(status=upstream_resp.status, body=raw, headers=resp_headers)
            events = _REPAIR[api](data, idx) if isinstance(data, dict) else []
            log.write(events, api=api, model=payload.get("model"), stream=False)
            if not any(e["kind"] == "repaired" for e in events):
                return web.Response(status=upstream_resp.status, body=raw, headers=resp_headers)
            return web.Response(status=upstream_resp.status, headers=resp_headers,
                                body=json.dumps(data, ensure_ascii=False).encode("utf-8"))
        finally:
            upstream_resp.release()

    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


async def _stream(request, upstream_resp, resp_headers, idx, log) -> web.StreamResponse:
    """Relay an SSE body line by line, repairing each ``data:`` JSON object.

    Every upstream line is forwarded in order, blank event separators included,
    so the event framing is unchanged; only the JSON on ``data:`` lines is
    rewritten. Held text that is released at the end goes out as one extra
    event just before ``data: [DONE]``. OpenAI-style streams put one JSON
    object on one ``data:`` line; multi-line data fields are not reassembled.
    """
    out = web.StreamResponse(status=upstream_resp.status, reason=upstream_resp.reason, headers=resp_headers)
    await out.prepare(request)
    rep = StreamRepairer(idx)

    def data_line(obj: Dict[str, Any]) -> bytes:
        return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + NL

    done = False
    at_boundary = True  # nothing of an unfinished event has been written yet

    def tail_event() -> bytes:
        """The held-back text as one complete event of its own, or b"" if nothing is held."""
        tail = rep.finish()
        if tail is None:
            return b""
        # close the event in progress first, so the tail never joins another event
        return (b"" if at_boundary else NL) + data_line(tail) + NL

    try:
        async for line in _sse_lines(upstream_resp):
            if not line.startswith(b"data:"):
                await out.write(line + NL)  # comments, event:/id:/retry:, blank separators
                at_boundary = not line
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                extra = tail_event()
                if extra:
                    await out.write(extra)
                    at_boundary = True
                await out.write(line + NL)
                at_boundary = False
                done = True
                continue
            try:
                obj = json.loads(data)
            except (ValueError, UnicodeDecodeError):
                await out.write(line + NL)
                at_boundary = False
                continue
            await out.write(data_line(rep.chunk(obj)))
            at_boundary = False
        if not done:
            extra = tail_event()
            if extra:
                await out.write(extra)
        await out.write_eof()
    except ConnectionResetError:  # the client went away; the caller still releases upstream
        logger.debug("client disconnected mid-stream")
    finally:
        log.write(rep.events, api="chat", stream=True)
    return out


async def _sse_events(resp):
    """Yield (lines, terminated) per SSE event: its lines without the blank separator."""
    lines: List[bytes] = []
    async for line in _sse_lines(resp):
        if line:
            lines.append(line)
            continue
        yield lines, True
        lines = []
    if lines:
        yield lines, False


async def _stream_events(request, upstream_resp, resp_headers, rep, log, api) -> web.StreamResponse:
    """Relay an Anthropic or Responses SSE body event by event, repairing each ``data:`` JSON object.

    These events carry their name on an ``event:`` line before the
    ``data:`` line, so a whole event is read before it is forwarded: held
    text has to go out as a delta event of its own before the event that
    closes the block (``content_block_stop``, ``response.output_text.done``,
    ...), not inside it. Other lines of an event (``event:``, ``id:``,
    comments) are kept in order; events whose data is not one JSON object
    pass through unchanged.
    """
    out = web.StreamResponse(status=upstream_resp.status, reason=upstream_resp.reason, headers=resp_headers)
    await out.prepare(request)

    def event_bytes(obj: Dict[str, Any]) -> bytes:
        name = str(obj.get("type", "message")).encode("utf-8")
        return b"event: " + name + NL + b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + NL + NL

    terminated = True
    try:
        async for lines, terminated in _sse_events(upstream_resp):
            data_at = [k for k, ln in enumerate(lines) if ln.startswith(b"data:")]
            objs = None
            if len(data_at) == 1:
                try:
                    obj = json.loads(lines[data_at[0]][5:].strip())
                except (ValueError, UnicodeDecodeError):
                    obj = None
                if isinstance(obj, dict):
                    objs = rep.event(obj)
            if objs:
                for extra in objs[:-1]:
                    await out.write(event_bytes(extra))
                lines = list(lines)
                lines[data_at[0]] = b"data: " + json.dumps(objs[-1], ensure_ascii=False).encode("utf-8")
            await out.write(b"".join(ln + NL for ln in lines) + (NL if terminated else b""))
        tail = rep.finish()
        if tail:
            await out.write((b"" if terminated else NL) + b"".join(event_bytes(o) for o in tail))
        await out.write_eof()
    except ConnectionResetError:
        logger.debug("client disconnected mid-stream")
    finally:
        log.write(rep.events, api=api, stream=True)
    return out


_INDEX = {"chat": lambda p: index_messages(p["messages"]), "responses": index_responses_request,
          "anthropic": index_anthropic_request}
_REPAIR = {"chat": repair_completion, "responses": repair_response, "anthropic": repair_message}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="url-date-slash-restore-proxy", description=__doc__.split("\n\n")[0])
    ap.add_argument("--upstream", required=True,
                    help="OpenAI- or Anthropic-compatible server, e.g. http://127.0.0.1:8000")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8040)
    ap.add_argument("--log", default=None, help="append one JSON line per decision to this file")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    web.run_app(make_app(a.upstream, a.log), host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main(sys.argv[1:])
