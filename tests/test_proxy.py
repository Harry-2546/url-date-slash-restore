"""End-to-end: a fake OpenAI upstream, the proxy in front of it, real HTTP in between."""
import asyncio
import json

from aiohttp import ClientSession, web

from url_date_slash_restore.proxy import make_app

S, H = "/", "-"
SRC = "https://news.example.org/" + S.join(["2026", "12", "09"]) + "/48217"
BAD = "https://news.example.org/" + H.join(["2026", "12", "09"]) + "/48217"


def _upstream_app(seen):
    async def chat(request):
        body = await request.json()
        seen.append({"path": request.path, "body": body, "auth": request.headers.get("Authorization")})
        if body.get("model") == "boom":
            return web.json_response({"error": {"message": f"bad {BAD}"}}, status=400)
        args = json.dumps({"url": BAD})
        if not body.get("stream"):
            return web.json_response({"id": "c", "object": "chat.completion", "choices": [{
                "index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": f"Fetching {BAD} now.",
                            "tool_calls": [{"id": "t", "type": "function",
                                            "function": {"name": "fetch", "arguments": args}}]}}]})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        if body.get("model") == "slow":  # keeps writing long after the client has gone
            for _ in range(60):
                chunk = {"id": "c", "choices": [{"index": 0, "delta": {"content": "word "}}]}
                try:
                    await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                except ConnectionResetError:
                    return resp
                await asyncio.sleep(0.02)
            await resp.write_eof()
            return resp
        text = f"Fetching {BAD} now."
        pieces = [text[i:i + 7] for i in range(0, len(text), 7)]
        for p in pieces:
            chunk = {"id": "c", "object": "chat.completion.chunk", "model": "m",
                     "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]}
            await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        for i in range(0, len(args), 5):
            chunk = {"id": "c", "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": args[i:i + 5]}}]}, "finish_reason": None}]}
            await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        await resp.write(b": keep-alive\n\n")
        await resp.write(b"data: " + json.dumps({"id": "c", "choices": [
            {"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}).encode() + b"\n\n")
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def models(request):
        return web.json_response({"data": [{"id": "m", "note": BAD}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/v1/models", models)
    return app


async def _serve(app):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def _run(coro):
    return asyncio.run(coro)


MESSAGES = [{"role": "user", "content": "find it"},
            {"role": "tool", "tool_call_id": "x", "content": json.dumps({"link": SRC})}]


async def _with_proxy(fn, upstream_suffix="", log_path=None):
    seen = []
    up_runner, up_url = await _serve(_upstream_app(seen))
    px_runner, px_url = await _serve(make_app(up_url + upstream_suffix, log_path))
    try:
        async with ClientSession() as s:
            return await fn(s, px_url, seen)
    finally:
        await px_runner.cleanup()
        await up_runner.cleanup()


def test_plain_completion_repaired(tmp_path):
    log = tmp_path / "log.jsonl"

    async def go(s, px, seen):
        async with s.post(px + "/v1/chat/completions", json={"model": "m", "messages": MESSAGES},
                          headers={"Authorization": "Bearer k"}) as r:
            assert r.status == 200
            data = await r.json()
        msg = data["choices"][0]["message"]
        assert msg["content"] == f"Fetching {SRC} now."
        assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"url": SRC}
        assert seen[0]["auth"] == "Bearer k"  # headers forwarded
        assert seen[0]["body"]["messages"] == MESSAGES  # request forwarded unchanged

    _run(_with_proxy(go, log_path=str(log)))
    kinds = [json.loads(l)["kind"] for l in log.read_text(encoding="utf-8").splitlines()]
    assert kinds == ["repaired", "repaired"]


def test_streamed_completion_repaired():
    async def go(s, px, seen):
        body = {"model": "m", "messages": MESSAGES, "stream": True}
        async with s.post(px + "/v1/chat/completions", json=body) as r:
            assert r.status == 200
            assert "text/event-stream" in r.headers["Content-Type"]
            raw = (await r.read()).decode()
        text, args, done = "", "", False
        for line in raw.split("\n"):
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                done = True
                continue
            for ch in json.loads(line[6:])["choices"]:
                d = ch.get("delta") or {}
                text += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    args += tc["function"].get("arguments") or ""
        assert done
        assert text == f"Fetching {SRC} now."
        assert json.loads(args) == {"url": SRC}
        assert ": keep-alive" in raw

    _run(_with_proxy(go))


def test_upstream_given_with_v1_suffix():
    async def go(s, px, seen):
        async with s.post(px + "/v1/chat/completions", json={"model": "m", "messages": MESSAGES}) as r:
            data = await r.json()
        assert seen[0]["path"] == "/v1/chat/completions"
        assert data["choices"][0]["message"]["content"] == f"Fetching {SRC} now."

    _run(_with_proxy(go, upstream_suffix="/v1"))


def test_other_paths_and_errors_pass_through():
    async def go(s, px, seen):
        async with s.get(px + "/v1/models") as r:
            assert (await r.json())["data"][0]["note"] == BAD
        async with s.post(px + "/v1/chat/completions", json={"model": "boom", "messages": MESSAGES}) as r:
            assert r.status == 400
            assert (await r.json())["error"]["message"] == f"bad {BAD}"

    _run(_with_proxy(go))


def test_no_sources_passes_through_verbatim():
    async def go(s, px, seen):
        msgs = [{"role": "user", "content": "hi"}]
        async with s.post(px + "/v1/chat/completions", json={"model": "m", "messages": msgs}) as r:
            data = await r.json()
        assert data["choices"][0]["message"]["content"] == f"Fetching {BAD} now."

    _run(_with_proxy(go))


def test_disable_env(monkeypatch):
    monkeypatch.setenv("URL_DATE_SLASH_RESTORE_DISABLE", "1")

    async def go(s, px, seen):
        async with s.post(px + "/v1/chat/completions", json={"model": "m", "messages": MESSAGES}) as r:
            data = await r.json()
        assert data["choices"][0]["message"]["content"] == f"Fetching {BAD} now."

    _run(_with_proxy(go))


def test_sse_framing_preserved():
    async def go(s, px, seen):
        body = {"model": "m", "messages": MESSAGES, "stream": True}
        async with s.post(px + "/v1/chat/completions", json=body) as r:
            raw = (await r.read()).decode()
        events = [e for e in raw.split("\n\n") if e.strip()]
        assert ": keep-alive" in events  # its own event, not glued to the next data line
        for e in events:
            lines = e.split("\n")
            assert sum(l.startswith("data:") for l in lines) <= 1, e
        assert events[-1] == "data: [DONE]"

    _run(_with_proxy(go))


def test_client_disconnect_mid_stream_is_quiet(caplog):
    import logging

    async def go(s, px, seen):
        body = {"model": "slow", "messages": MESSAGES, "stream": True}
        r = await s.post(px + "/v1/chat/completions", json=body)
        await r.content.readline()
        r.close()  # drop the connection mid-stream
        await asyncio.sleep(0.3)
        async with s.post(px + "/v1/chat/completions", json={"model": "m", "messages": MESSAGES}) as r2:
            assert r2.status == 200  # proxy still serving

    with caplog.at_level(logging.ERROR):
        _run(_with_proxy(go))
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], caplog.text


def _raw_upstream(body_bytes):
    async def chat(request):
        await request.read()
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(body_bytes)
        await resp.write_eof()
        return resp
    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    return app


async def _relay(body_bytes):
    up_runner, up_url = await _serve(_raw_upstream(body_bytes))
    px_runner, px_url = await _serve(make_app(up_url))
    try:
        async with ClientSession() as s:
            async with s.post(px_url + "/v1/chat/completions",
                              json={"model": "m", "messages": MESSAGES, "stream": True}) as r:
                return (await r.read()).decode()
    finally:
        await px_runner.cleanup()
        await up_runner.cleanup()


def _held_chunk():
    return b"data: " + json.dumps({"id": "c", "choices": [{"index": 0, "delta": {"content": f"see {BAD}"}}]}).encode()


def _events(raw):
    return [e for e in raw.split("\n\n") if e.strip()]


def test_tail_not_glued_when_done_shares_an_event():
    raw = _run(_relay(_held_chunk() + b"\ndata: [DONE]\n\n"))
    events = _events(raw)
    for e in events:
        assert sum(l.startswith("data:") for l in e.split("\n")) <= 1, e
    texts = [json.loads(l[6:])["choices"][0]["delta"].get("content", "")
             for e in events for l in e.split("\n") if l.startswith("data: {")]
    assert "".join(texts) == f"see {SRC}"
    assert all(not ("data: {" in e and e.count("data: {") > 1) for e in events)


def test_no_empty_event_when_stream_ends_without_done():
    raw = _run(_relay(_held_chunk() + b"\n\n"))
    assert "\n\n\n" not in raw
    texts = [json.loads(l[6:])["choices"][0]["delta"].get("content", "")
             for l in raw.split("\n") if l.startswith("data: {")]
    assert "".join(texts) == f"see {SRC}"


def test_upstream_url_join():
    from url_date_slash_restore.proxy import _upstream_url

    def join(upstream, path, qs=""):
        return _upstream_url(upstream.rstrip("/"), path, path + qs)

    # Bare host: the request path is appended as is.
    assert join("http://h:8000", "/v1/chat/completions") == "http://h:8000/v1/chat/completions"
    # /v1 upstream, client calls /v1/... or the bare route (both styles accepted).
    assert join("http://h:8000/v1", "/v1/chat/completions") == "http://h:8000/v1/chat/completions"
    assert join("http://h:8000/v1", "/v1/models") == "http://h:8000/v1/models"
    assert join("http://h:8000/v1", "/chat/completions") == "http://h:8000/v1/chat/completions"
    assert join("http://h:8000/v1", "/v1") == "http://h:8000/v1"
    assert join("http://h:8000/v1", "/v1beta/x") == "http://h:8000/v1/v1beta/x"
    # Lemonade-style /api/v1 upstream: no doubled prefix whichever base the client uses.
    assert join("http://h:13305/api/v1", "/api/v1/chat/completions") == "http://h:13305/api/v1/chat/completions"
    assert join("http://h:13305/api/v1/", "/api/v1/responses") == "http://h:13305/api/v1/responses"
    assert join("http://h:13305/api/v1", "/v1/chat/completions") == "http://h:13305/api/v1/chat/completions"
    assert join("http://h:13305/api/v1", "/chat/completions") == "http://h:13305/api/v1/chat/completions"
    # Deeper prefix, and a path that only shares a prefix string is not stripped.
    assert join("http://h/a/b/v1", "/a/b/v1/messages") == "http://h/a/b/v1/messages"
    assert join("http://h/api/v1", "/api/v10/x") == "http://h/api/v1/api/v10/x"
    # The request's query string is kept; a query on --upstream does not break the join.
    assert join("http://h/api/v1", "/api/v1/models", "?a=1") == "http://h/api/v1/models?a=1"
    assert join("http://h/api/v1?k=v", "/api/v1/models") == "http://h/api/v1/models"


def test_upstream_with_api_v1_prefix():
    """Lemonade-style server under /api/v1, --upstream given with that prefix."""
    async def go():
        seen = []
        up = web.Application()
        up.add_subapp("/api", _upstream_app(seen))  # serves /api/v1/chat/completions
        up_runner, up_url = await _serve(up)
        px_runner, px_url = await _serve(make_app(up_url + "/api/v1"))
        try:
            async with ClientSession() as s:
                for base in ("/api/v1", "/v1"):
                    async with s.post(px_url + base + "/chat/completions",
                                      json={"model": "m", "messages": MESSAGES}) as r:
                        assert r.status == 200, base
                        body = await r.json()
                    assert body["choices"][0]["message"]["content"] == f"Fetching {SRC} now."
            assert [x["path"] for x in seen] == ["/api/v1/chat/completions"] * 2
        finally:
            await px_runner.cleanup()
            await up_runner.cleanup()
    _run(go())
