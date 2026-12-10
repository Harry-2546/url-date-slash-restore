"""OpenAI-compatible reverse proxy that repairs date-slash URL rewrites.

    agent ──> url-date-slash-restore-proxy ──> vLLM / SGLang / llama.cpp / any /v1 server

POST .../chat/completions is repaired (plain and streamed): the URLs in the
request's messages are the sources, and the response's content and tool-call
arguments are restored against them. Every other request is passed through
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

from aiohttp import ClientSession, ClientTimeout, web

from .openai_compat import StreamRepairer, index_messages, repair_completion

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


def _is_chat(request: web.Request) -> bool:
    return request.method == "POST" and request.path.rstrip("/").endswith("/chat/completions")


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
        url = upstream + request.rel_url.path_qs
        if upstream.endswith("/v1") and request.rel_url.path.startswith("/v1/"):
            url = upstream[:-3] + request.rel_url.path_qs  # accept both styles of --upstream

        payload: Optional[Dict[str, Any]] = None
        if _is_chat(request) and not _disabled():
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                payload = None
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                payload = None

        client: ClientSession = request.app[_CLIENT]
        upstream_resp = await client.request(request.method, url, data=body, headers=headers)
        try:
            resp_headers = {k: v for k, v in upstream_resp.headers.items() if k.lower() not in _DROP_RESP}
            ctype = upstream_resp.headers.get("Content-Type", "")
            idx = index_messages(payload["messages"]) if payload is not None else None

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
                return await _stream(request, upstream_resp, resp_headers, idx, log)

            raw = await upstream_resp.read()
            try:
                data = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                return web.Response(status=upstream_resp.status, body=raw, headers=resp_headers)
            events = repair_completion(data, idx) if isinstance(data, dict) else []
            log.write(events, model=payload.get("model"), stream=False)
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
        log.write(rep.events, stream=True)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="url-date-slash-restore-proxy", description=__doc__.split("\n\n")[0])
    ap.add_argument("--upstream", required=True, help="OpenAI-compatible server, e.g. http://127.0.0.1:8000")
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
