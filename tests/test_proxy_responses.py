"""End-to-end for the Responses route: fake upstream, proxy, real HTTP."""
import asyncio
import json

from aiohttp import ClientSession, web

from url_date_slash_restore.proxy import make_app

S, H = "/", "-"
SRC = "https://news.example.org/" + S.join(["2026", "12", "09"]) + "/48217"
BAD = "https://news.example.org/" + H.join(["2026", "12", "09"]) + "/48217"

PAYLOAD = {"model": "m", "instructions": "agent", "input": [
    {"type": "message", "role": "user", "content": "find it"},
    {"type": "function_call", "call_id": "c1", "name": "search", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c1", "output": json.dumps({"link": SRC})},
]}


def _sse(obj):
    return b"event: " + obj["type"].encode() + b"\ndata: " + json.dumps(obj).encode() + b"\n\n"


def _upstream_app(seen):
    async def responses(request):
        body = await request.json()
        seen.append({"path": request.path, "body": body, "auth": request.headers.get("Authorization")})
        if body.get("model") == "boom":
            return web.json_response({"error": {"message": f"bad {BAD}"}}, status=400)
        text = f"Fetching {BAD}"
        args = json.dumps({"url": BAD})
        msg = {"id": "m", "type": "message", "role": "assistant",
               "content": [{"type": "output_text", "text": text, "annotations": []}]}
        call = {"id": "f", "type": "function_call", "call_id": "c2", "name": "fetch", "arguments": args}
        if not body.get("stream"):
            return web.json_response({"id": "r", "object": "response", "status": "completed",
                                      "output": [msg, call]})
        evs = [{"type": "response.created", "response": {"id": "r", "status": "in_progress", "output": []}},
               {"type": "response.output_item.added", "output_index": 0, "item": {**msg, "content": []}}]
        for i in range(0, len(text), 7):
            evs.append({"type": "response.output_text.delta", "item_id": "m", "output_index": 0,
                        "content_index": 0, "delta": text[i:i + 7], "logprobs": []})
        evs += [{"type": "response.output_text.done", "item_id": "m", "output_index": 0, "content_index": 0,
                 "text": text, "logprobs": []},
                {"type": "response.output_item.done", "output_index": 0, "item": msg},
                {"type": "response.output_item.added", "output_index": 1, "item": {**call, "arguments": ""}}]
        for i in range(0, len(args), 5):
            evs.append({"type": "response.function_call_arguments.delta", "item_id": "f", "output_index": 1,
                        "delta": args[i:i + 5]})
        evs += [{"type": "response.function_call_arguments.done", "item_id": "f", "output_index": 1,
                 "arguments": args},
                {"type": "response.output_item.done", "output_index": 1, "item": call},
                {"type": "response.completed", "response": {"id": "r", "status": "completed",
                                                            "output": [msg, call]}}]
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for k, e in enumerate(evs):
            await resp.write(_sse({**e, "sequence_number": k}))
        await resp.write_eof()
        return resp

    async def other(request):
        await request.read()
        return web.json_response({"id": "r", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": BAD}]}]})

    app = web.Application()
    app.router.add_post("/v1/responses", responses)
    app.router.add_post("/v1/responses/input_tokens", other)
    app.router.add_get("/v1/responses/{rid}", other)
    return app


async def _serve(app):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


async def _with_proxy(fn, log_path=None):
    seen = []
    up_runner, up_url = await _serve(_upstream_app(seen))
    px_runner, px_url = await _serve(make_app(up_url, log_path))
    try:
        async with ClientSession() as s:
            return await fn(s, px_url, seen)
    finally:
        await px_runner.cleanup()
        await up_runner.cleanup()


def _parse_events(raw):
    out = []
    for e in raw.split("\n\n"):
        if not e.strip():
            continue
        lines = e.split("\n")
        names = [l[7:] for l in lines if l.startswith("event: ")]
        datas = [l[6:] for l in lines if l.startswith("data: ")]
        assert len(names) == 1 and len(datas) == 1, e
        out.append((names[0], json.loads(datas[0])))
    return out


def test_plain_response_repaired(tmp_path):
    log = tmp_path / "log.jsonl"

    async def go(s, px, seen):
        async with s.post(px + "/v1/responses", json=PAYLOAD, headers={"Authorization": "Bearer k"}) as r:
            assert r.status == 200
            data = await r.json()
        assert data["output"][0]["content"][0]["text"] == f"Fetching {SRC}"
        assert json.loads(data["output"][1]["arguments"]) == {"url": SRC}
        assert seen[0]["auth"] == "Bearer k" and seen[0]["body"] == PAYLOAD

    asyncio.run(_with_proxy(go, log_path=str(log)))
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert [(l["api"], l["where"], l["kind"]) for l in lines] == [
        ("responses", "content", "repaired"), ("responses", "tool_args", "repaired")]


def test_streamed_response_repaired_and_framed(tmp_path):
    log = tmp_path / "log.jsonl"

    async def go(s, px, seen):
        async with s.post(px + "/v1/responses", json={**PAYLOAD, "stream": True}) as r:
            assert r.status == 200
            return (await r.read()).decode()

    evs = _parse_events(asyncio.run(_with_proxy(go, log_path=str(log))))
    assert all(name == o["type"] for name, o in evs)
    assert [o["sequence_number"] for _, o in evs] == list(range(len(evs)))
    text = "".join(o["delta"] for _, o in evs if o["type"] == "response.output_text.delta")
    js = "".join(o["delta"] for _, o in evs if o["type"] == "response.function_call_arguments.delta")
    assert text == f"Fetching {SRC}" and json.loads(js) == {"url": SRC}
    final = evs[-1][1]["response"]["output"]
    assert final[0]["content"][0]["text"] == f"Fetching {SRC}"
    assert json.loads(final[1]["arguments"]) == {"url": SRC}
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert [(l["api"], l["where"], l["kind"], l["stream"]) for l in lines] == [
        ("responses", "content", "repaired", True), ("responses", "tool_args", "repaired", True)]


def test_other_response_paths_and_errors_pass_through():
    async def go(s, px, seen):
        async with s.post(px + "/v1/responses/input_tokens", json=PAYLOAD) as r:
            assert (await r.json())["output"][0]["content"][0]["text"] == BAD
        async with s.get(px + "/v1/responses/r1") as r:
            assert (await r.json())["output"][0]["content"][0]["text"] == BAD
        async with s.post(px + "/v1/responses", json={**PAYLOAD, "model": "boom"}) as r:
            assert r.status == 400 and (await r.json())["error"]["message"] == f"bad {BAD}"
        async with s.post(px + "/v1/responses", json={"model": "m", "messages": []}) as r:
            # no "input": not a Responses request the proxy understands, passed through
            assert r.status == 200
            assert (await r.json())["output"][0]["content"][0]["text"] == f"Fetching {BAD}"

    asyncio.run(_with_proxy(go))
