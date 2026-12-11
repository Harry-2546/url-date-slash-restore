"""End-to-end for the Anthropic Messages route: fake upstream, proxy, real HTTP."""
import asyncio
import json

from aiohttp import ClientSession, web

from url_date_slash_restore.proxy import make_app

S, H = "/", "-"
SRC = "https://news.example.org/" + S.join(["2026", "12", "09"]) + "/48217"
BAD = "https://news.example.org/" + H.join(["2026", "12", "09"]) + "/48217"

PAYLOAD = {"model": "m", "max_tokens": 64, "messages": [
    {"role": "user", "content": "find it"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "search", "input": {}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                  "content": json.dumps({"link": SRC})}]},
]}


def _sse(name, obj):
    return b"event: " + name.encode() + b"\ndata: " + json.dumps(obj).encode() + b"\n\n"


def _upstream_app(seen, raw_stream=None):
    async def messages(request):
        body = await request.json()
        seen.append({"path": request.path, "body": body, "key": request.headers.get("x-api-key"),
                     "ver": request.headers.get("anthropic-version")})
        if body.get("model") == "boom":
            return web.json_response({"type": "error", "error": {"type": "invalid_request_error",
                                                                 "message": f"bad {BAD}"}}, status=400)
        if not body.get("stream"):
            return web.json_response({
                "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                "content": [{"type": "text", "text": f"Fetching {BAD} now."},
                            {"type": "tool_use", "id": "t2", "name": "fetch", "input": {"url": BAD}}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1}})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if raw_stream is not None:
            await resp.write(raw_stream)
            await resp.write_eof()
            return resp
        text = f"Fetching {BAD}"  # ends with the URL: its tail is released at content_block_stop
        args = json.dumps({"url": BAD})
        await resp.write(_sse("message_start", {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "m"}}))
        await resp.write(_sse("content_block_start", {"type": "content_block_start", "index": 0,
                                                      "content_block": {"type": "text", "text": ""}}))
        await resp.write(_sse("ping", {"type": "ping"}))
        for i in range(0, len(text), 7):
            await resp.write(_sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                          "delta": {"type": "text_delta", "text": text[i:i + 7]}}))
        await resp.write(_sse("content_block_stop", {"type": "content_block_stop", "index": 0}))
        await resp.write(_sse("content_block_start", {"type": "content_block_start", "index": 1,
                                                      "content_block": {"type": "tool_use", "id": "t2",
                                                                        "name": "fetch", "input": {}}}))
        for i in range(0, len(args), 5):
            await resp.write(_sse("content_block_delta", {"type": "content_block_delta", "index": 1,
                                                          "delta": {"type": "input_json_delta",
                                                                    "partial_json": args[i:i + 5]}}))
        await resp.write(_sse("content_block_stop", {"type": "content_block_stop", "index": 1}))
        await resp.write(_sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                                                "usage": {"output_tokens": 9}}))
        await resp.write(_sse("message_stop", {"type": "message_stop"}))
        await resp.write_eof()
        return resp

    async def count_tokens(request):
        await request.read()
        return web.json_response({"input_tokens": 3, "note": BAD})

    async def thread_message(request):
        await request.read()
        return web.json_response({"object": "thread.message", "content": [{"type": "text", "text": BAD}]})

    app = web.Application()
    app.router.add_post("/v1/messages", messages)
    app.router.add_post("/v1/messages/count_tokens", count_tokens)
    app.router.add_post("/v1/threads/{tid}/messages", thread_message)
    app.router.add_post("/v1/chats/{cid}/messages", thread_message)
    return app


async def _serve(app):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


async def _with_proxy(fn, log_path=None, raw_stream=None):
    seen = []
    up_runner, up_url = await _serve(_upstream_app(seen, raw_stream))
    px_runner, px_url = await _serve(make_app(up_url, log_path))
    try:
        async with ClientSession() as s:
            return await fn(s, px_url, seen)
    finally:
        await px_runner.cleanup()
        await up_runner.cleanup()


def _run(coro):
    return asyncio.run(coro)


def _parse_events(raw):
    out = []
    for e in raw.split("\n\n"):
        if not e.strip():
            continue
        lines = e.split("\n")
        names = [l[7:] for l in lines if l.startswith("event: ")]
        datas = [l[6:] for l in lines if l.startswith("data: ")]
        assert len(datas) <= 1, e
        out.append((names[0] if names else None, json.loads(datas[0]) if datas else None))
    return out


def test_plain_message_repaired(tmp_path):
    log = tmp_path / "log.jsonl"

    async def go(s, px, seen):
        async with s.post(px + "/v1/messages", json=PAYLOAD,
                          headers={"x-api-key": "k", "anthropic-version": "2023-06-01"}) as r:
            assert r.status == 200
            data = await r.json()
        assert data["content"][0]["text"] == f"Fetching {SRC} now."
        assert data["content"][1]["input"] == {"url": SRC}
        assert seen[0]["key"] == "k" and seen[0]["ver"] == "2023-06-01"
        assert seen[0]["body"] == PAYLOAD

    _run(_with_proxy(go, log_path=str(log)))
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert [(l["api"], l["where"], l["kind"]) for l in lines] == [
        ("anthropic", "content", "repaired"), ("anthropic", "tool_args", "repaired")]


def test_streamed_message_repaired_and_framed():
    async def go(s, px, seen):
        async with s.post(px + "/v1/messages", json={**PAYLOAD, "stream": True}) as r:
            assert r.status == 200
            raw = (await r.read()).decode()
        evs = _parse_events(raw)
        for name, obj in evs:
            assert name == obj["type"]  # every event keeps a matching name
        text = "".join(o["delta"]["text"] for _, o in evs
                       if o["type"] == "content_block_delta" and o["delta"]["type"] == "text_delta")
        js = "".join(o["delta"]["partial_json"] for _, o in evs
                     if o["type"] == "content_block_delta" and o["delta"]["type"] == "input_json_delta")
        assert text == f"Fetching {SRC}"
        assert json.loads(js) == {"url": SRC}
        order = [(o["type"], o.get("index")) for _, o in evs]
        stop0 = order.index(("content_block_stop", 0))
        assert order[stop0 - 1] == ("content_block_delta", 0)  # held tail sent before the stop
        assert order[-1] == ("message_stop", None)

    _run(_with_proxy(go))


def test_raw_stream_comments_ids_and_truncation():
    raw = (b": hello\n\n"
           b"event: content_block_start\nid: 7\ndata: " + json.dumps(
               {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}).encode()
           + b"\n\n"
           b"event: content_block_delta\ndata: " + json.dumps(
               {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"x {BAD}"}}).encode()
           + b"\n\nevent: weird\ndata: not json\n\n")  # stream cut before the block stops

    async def go(s, px, seen):
        async with s.post(px + "/v1/messages", json={**PAYLOAD, "stream": True}) as r:
            return (await r.read()).decode()

    out = _run(_with_proxy(go, raw_stream=raw))
    assert out.startswith(": hello\n\n")
    assert "event: content_block_start\nid: 7\ndata: " in out
    assert "event: weird\ndata: not json\n\n" in out
    assert "\n\n\n" not in out
    deltas = [json.loads(l[6:]) for l in out.split("\n") if l.startswith("data: {") and "text_delta" in l]
    assert "".join(d["delta"]["text"] for d in deltas) == f"x {SRC}"
    assert out.rstrip("\n").endswith(json.dumps(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": SRC}}))


def test_other_message_paths_and_errors_pass_through():
    async def go(s, px, seen):
        async with s.post(px + "/v1/messages/count_tokens", json=PAYLOAD) as r:
            assert (await r.json())["note"] == BAD
        async with s.post(px + "/v1/threads/abc/messages", json=PAYLOAD) as r:
            assert (await r.json())["content"][0]["text"] == BAD
        async with s.post(px + "/v1/chats/abc/messages", json=PAYLOAD) as r:  # some other */messages API
            assert (await r.json())["content"][0]["text"] == BAD
        async with s.post(px + "/v1/messages", json={**PAYLOAD, "model": "boom"}) as r:
            assert r.status == 400
            assert (await r.json())["error"]["message"] == f"bad {BAD}"

    _run(_with_proxy(go))


def test_disable_env_anthropic(monkeypatch):
    monkeypatch.setenv("URL_DATE_SLASH_RESTORE_DISABLE", "1")

    async def go(s, px, seen):
        async with s.post(px + "/v1/messages", json=PAYLOAD) as r:
            data = await r.json()
        assert data["content"][0]["text"] == f"Fetching {BAD} now."

    _run(_with_proxy(go))


def test_last_event_without_blank_line_kept_as_is():
    raw = (b"event: content_block_start\ndata: " + json.dumps(
               {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}).encode()
           + b"\n\nevent: content_block_delta\ndata: " + json.dumps(
               {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "plain"}}).encode())

    async def go(s, px, seen):
        async with s.post(px + "/v1/messages", json={**PAYLOAD, "stream": True}) as r:
            return (await r.read()).decode()

    out = _run(_with_proxy(go, raw_stream=raw))
    # nothing held or added: the last line only gets its line end, not a blank event separator
    assert out == raw.decode() + "\n"


def test_error_event_gets_held_text_first_and_nothing_after():
    err = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    raw = (b"event: content_block_start\ndata: " + json.dumps(
               {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}).encode()
           + b"\n\nevent: content_block_delta\ndata: " + json.dumps(
               {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"x {BAD}"}}).encode()
           + b"\n\nevent: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    async def go(s, px, seen):
        async with s.post(px + "/v1/messages", json={**PAYLOAD, "stream": True}) as r:
            return (await r.read()).decode()

    evs = _parse_events(_run(_with_proxy(go, raw_stream=raw)))
    assert evs[-1] == ("error", err)  # the error stays the last event
    assert evs[-2] == ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                               "delta": {"type": "text_delta", "text": SRC}})
