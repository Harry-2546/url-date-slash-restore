"""The ASGI middleware must produce the same bytes as the proxy for the same upstream bytes."""
import asyncio
import json
import random

import pytest
from aiohttp import ClientSession, web

from url_date_slash_restore.asgi import URLDateSlashRestoreMiddleware
from url_date_slash_restore.proxy import make_app

GOOD = "https://news.example.org/2026/12/09/48217"
BAD = "https://news.example.org/2026-12-09/48217"


def _sse(objs, named):
    out = b""
    for o in objs:
        if named:
            out += b"event: " + o["type"].encode() + b"\n"
        out += b"data: " + json.dumps(o).encode() + b"\n\n"
    return out


def _pieces(s, n):
    return [s[i:i + n] for i in range(0, len(s), n)]


def chat_stream():
    text = f"Fetching {BAD} now."
    args = json.dumps({"url": BAD})
    objs = [{"id": "c", "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]} for p in _pieces(text, 7)]
    objs += [{"id": "c", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": p}}]},
                                      "finish_reason": None}]} for p in _pieces(args, 5)]
    objs.append({"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    return _sse(objs, False) + b": keep-alive\n\n" + b"data: [DONE]\n\n"


def anthropic_stream():
    text = f"Fetching {BAD} now."
    args = json.dumps({"url": BAD})
    objs = [{"type": "message_start", "message": {"id": "m", "role": "assistant", "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}]
    objs += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": p}} for p in _pieces(text, 6)]
    objs += [{"type": "content_block_stop", "index": 0},
             {"type": "content_block_start", "index": 1,
              "content_block": {"type": "tool_use", "id": "t", "name": "fetch", "input": {}}}]
    objs += [{"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": p}}
             for p in _pieces(args, 4)]
    objs += [{"type": "content_block_stop", "index": 1},
             {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}, {"type": "message_stop"}]
    return _sse(objs, True)


def responses_stream():
    text = f"Fetching {BAD} now."
    msg = {"type": "message", "id": "msg", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    objs = [{"type": "response.created", "sequence_number": 0, "response": {"id": "r", "output": []}},
            {"type": "response.output_item.added", "output_index": 0,
             "item": {"type": "message", "id": "msg", "role": "assistant", "content": []}},
            {"type": "response.content_part.added", "output_index": 0, "content_index": 0,
             "part": {"type": "output_text", "text": ""}}]
    objs += [{"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg", "delta": p}
             for p in _pieces(text, 5)]
    objs += [{"type": "response.output_text.done", "output_index": 0, "content_index": 0, "item_id": "msg", "text": text},
             {"type": "response.content_part.done", "output_index": 0, "content_index": 0,
              "part": {"type": "output_text", "text": text}},
             {"type": "response.output_item.done", "output_index": 0, "item": msg},
             {"type": "response.completed", "response": {"id": "r", "output": [msg]}}]
    for i, o in enumerate(objs):
        o["sequence_number"] = i
    return _sse(objs, True)


CASES = {
    "chat": ("/v1/chat/completions", {"model": "m", "stream": True, "messages": [
        {"role": "tool", "tool_call_id": "x", "content": json.dumps({"url": GOOD})}]}, chat_stream),
    "anthropic": ("/v1/messages", {"model": "m", "stream": True, "max_tokens": 10, "messages": [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": GOOD}]}]}, anthropic_stream),
    "responses": ("/v1/responses", {"model": "m", "stream": True, "input": [
        {"type": "function_call_output", "call_id": "x", "output": GOOD}]}, responses_stream),
}


def _chunks(data, seed):
    rng = random.Random(seed)
    out, i = [], 0
    while i < len(data):
        n = rng.randint(1, 40)
        out.append(data[i:i + n])
        i += n
    return out


async def _via_proxy(path, payload, chunks, ctype):
    async def handler(request):
        await request.read()
        resp = web.StreamResponse(headers={"Content-Type": ctype})
        await resp.prepare(request)
        for c in chunks:
            await resp.write(c)
        await resp.write_eof()
        return resp

    up = web.Application()
    up.router.add_post(path, handler)
    up_runner = web.AppRunner(up)
    await up_runner.setup()
    up_site = web.TCPSite(up_runner, "127.0.0.1", 0)
    await up_site.start()
    port = up_site._server.sockets[0].getsockname()[1]
    px_runner = web.AppRunner(make_app(f"http://127.0.0.1:{port}"))
    await px_runner.setup()
    px_site = web.TCPSite(px_runner, "127.0.0.1", 0)
    await px_site.start()
    px_port = px_site._server.sockets[0].getsockname()[1]
    try:
        async with ClientSession() as s:
            async with s.post(f"http://127.0.0.1:{px_port}{path}", json=payload) as r:
                return await r.read()
    finally:
        await px_runner.cleanup()
        await up_runner.cleanup()


async def _via_asgi(path, payload, chunks, ctype):
    async def app(scope, receive, send):
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if not msg.get("more_body"):
                break
        assert json.loads(body) == payload  # the app still sees the request body
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", ctype.encode())]})
        for c in chunks:
            await send({"type": "http.response.body", "body": c, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    raw = json.dumps(payload).encode()
    incoming = [{"type": "http.request", "body": raw[:10], "more_body": True},
                {"type": "http.request", "body": raw[10:], "more_body": False}]
    out = []

    async def receive():
        return incoming.pop(0) if incoming else {"type": "http.disconnect"}

    async def send(msg):
        out.append(msg)

    await URLDateSlashRestoreMiddleware(app)({"type": "http", "method": "POST", "path": path}, receive, send)
    assert out[0]["type"] == "http.response.start"
    return b"".join(m.get("body", b"") for m in out[1:])


@pytest.mark.parametrize("api", sorted(CASES))
@pytest.mark.parametrize("seed", range(6))
def test_stream_matches_proxy(api, seed):
    path, payload, make = CASES[api]
    chunks = _chunks(make(), seed)
    proxied = asyncio.run(_via_proxy(path, payload, chunks, "text/event-stream"))
    wrapped = asyncio.run(_via_asgi(path, payload, chunks, "text/event-stream"))
    assert wrapped == proxied
    assert BAD.encode() not in wrapped and GOOD.encode() in wrapped


def test_plain_json_repaired_with_new_length():
    path, payload, _ = CASES["chat"]
    body = json.dumps({"id": "c", "choices": [{"index": 0, "finish_reason": "stop", "message": {
        "role": "assistant", "content": f"See {BAD}.", "tool_calls": [{"id": "t", "type": "function", "function": {
            "name": "fetch", "arguments": json.dumps({"url": BAD})}}]}}]}).encode()
    out = []

    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body[:20], "more_body": True})
        await send({"type": "http.response.body", "body": body[20:], "more_body": False})

    async def receive():
        return {"type": "http.request", "body": json.dumps(payload).encode(), "more_body": False}

    async def send(msg):
        out.append(msg)

    asyncio.run(URLDateSlashRestoreMiddleware(app)({"type": "http", "method": "POST", "path": path}, receive, send))
    data = json.loads(out[1]["body"])
    msg = data["choices"][0]["message"]
    assert msg["content"] == f"See {GOOD}."
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"url": GOOD}
    assert dict(out[0]["headers"])[b"content-length"] == str(len(out[1]["body"])).encode()


def test_other_routes_and_errors_pass_through():
    calls = []

    async def app(scope, receive, send):
        calls.append(scope["path"])
        await send({"type": "http.response.start", "status": 400, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": json.dumps({"error": BAD}).encode()})

    out = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(CASES["chat"][1]).encode()}

    async def send(msg):
        out.append(msg)

    mw = URLDateSlashRestoreMiddleware(app)
    asyncio.run(mw({"type": "http", "method": "GET", "path": "/v1/models"}, receive, send))
    asyncio.run(mw({"type": "http", "method": "POST", "path": "/v1/chat/completions"}, receive, send))
    assert calls == ["/v1/models", "/v1/chat/completions"]
    assert all(BAD.encode() in m["body"] for m in out if m["type"] == "http.response.body")


@pytest.mark.parametrize("api", sorted(CASES))
def test_trailing_bare_cr_matches_proxy(api):
    path, payload, make = CASES[api]
    data = make().rstrip(b"\n") + b"\r"
    chunks = _chunks(data, 99)
    assert asyncio.run(_via_asgi(path, payload, chunks, "text/event-stream")) == \
        asyncio.run(_via_proxy(path, payload, chunks, "text/event-stream"))


def _run(app, path="/v1/chat/completions"):
    out = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(CASES["chat"][1]).encode()}

    async def send(msg):
        out.append(msg)

    asyncio.run(URLDateSlashRestoreMiddleware(app)({"type": "http", "method": "POST", "path": path}, receive, send))
    return out


def test_mixed_case_content_type_and_generator_headers():
    body = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": BAD}}]}).encode()

    async def app(scope, receive, send):
        await receive()
        headers = ((k, v) for k, v in [(b"Content-Type", b"Application/JSON"), (b"X-Keep", b"1"),
                                        (b"Transfer-Encoding", b"chunked")])
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    out = _run(app)
    headers = dict(out[0]["headers"])
    assert headers[b"X-Keep"] == b"1"
    assert b"Transfer-Encoding" not in headers and b"transfer-encoding" not in headers
    assert json.loads(out[1]["body"])["choices"][0]["message"]["content"] == GOOD


def test_204_passes_through_untouched():
    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 204, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b""})

    out = _run(app)
    assert out[0]["status"] == 204 and b"content-length" not in dict(out[0]["headers"])


def test_stream_log_written_when_client_disconnects(tmp_path, monkeypatch):
    log = tmp_path / "repairs.jsonl"
    monkeypatch.setenv("URL_DATE_SLASH_RESTORE_LOG", str(log))
    data = chat_stream()

    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": data[: len(data) // 2 + 200], "more_body": True})
        raise OSError("client went away")

    with pytest.raises(OSError):
        _run(app)
    assert "repaired" in log.read_text(encoding="utf-8")
