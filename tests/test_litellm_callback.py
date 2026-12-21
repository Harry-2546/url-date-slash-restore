"""LiteLLM callback, on real LiteLLM response objects (skipped without litellm)."""
import asyncio
import json
import random

import pytest

pytest.importorskip("litellm")

from litellm.types.utils import ModelResponse, ModelResponseStream  # noqa: E402

from url_date_slash_restore.litellm_callback import handler  # noqa: E402

S, H = "/", "-"
SRC = "https://news.example.org/" + S.join(["2026", "12", "09"]) + "/48217"
BAD = "https://news.example.org/" + H.join(["2026", "12", "09"]) + "/48217"

DATA = {"model": "m", "messages": [
    {"role": "user", "content": "find it"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"link": SRC})},
]}


def test_plain_repaired_in_place(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    monkeypatch.setenv("URL_DATE_SLASH_RESTORE_LOG", str(log))
    r = ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": f"Fetching {BAD}",
        "tool_calls": [{"id": "c2", "type": "function",
                        "function": {"name": "fetch", "arguments": json.dumps({"url": BAD})}}]}}])
    out = asyncio.run(handler.async_post_call_success_hook(DATA, None, r))
    assert out is r
    assert r.choices[0].message.content == f"Fetching {SRC}"
    assert json.loads(r.choices[0].message.tool_calls[0].function.arguments) == {"url": SRC}
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert [(l["api"], l["where"], l["kind"], l["stream"]) for l in lines] == [
        ("litellm", "content", "repaired", False), ("litellm", "tool_args", "repaired", False)]


def test_plain_no_sources_untouched():
    r = ModelResponse(choices=[{"index": 0, "message": {"role": "assistant", "content": BAD}}])
    asyncio.run(handler.async_post_call_success_hook({"messages": [{"role": "user", "content": "hi"}]}, None, r))
    assert r.choices[0].message.content == BAD


def _chunks(text, args, rnd, finish=True):
    out = []
    i = 0
    while i < len(text):
        n = rnd.randint(1, 9)
        out.append({"choices": [{"index": 0, "delta": {"content": text[i:i + n]}}]})
        i += n
    out.append({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "c2", "type": "function", "function": {"name": "fetch", "arguments": ""}}]}}]})
    i = 0
    while i < len(args):
        n = rnd.randint(1, 9)
        out.append({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": args[i:i + n]}}]}}]})
        i += n
    if finish:
        out.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    return [ModelResponseStream(id="x", model="m", **c) for c in out]


async def _agen(items):
    for it in items:
        yield it


def _collect(items, data=DATA):
    async def go():
        return [c async for c in handler.async_post_call_streaming_iterator_hook(None, _agen(items), data)]
    return asyncio.run(go())


def _joined(chunks):
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    args = "".join((tc.function.arguments or "") for c in chunks if c.choices
                   for tc in (c.choices[0].delta.tool_calls or ()))
    return text, args


@pytest.mark.parametrize("seed", range(10))
def test_stream_repaired(seed):
    text, args = f"Fetching {BAD}", json.dumps({"url": BAD})
    out = _collect(_chunks(text, args, random.Random(seed)))
    t, a = _joined(out)
    assert t == f"Fetching {SRC}" and json.loads(a) == {"url": SRC}


def test_stream_without_finish_reason_gets_tail_chunk():
    text = f"Fetching {BAD}"
    items = _chunks(text, "", random.Random(0), finish=False)[:-1]  # text only, no tool call, no finish
    out = _collect(items)
    assert len(out) == len(items) + 1
    assert _joined(out)[0] == f"Fetching {SRC}"
    assert out[-1].id == "x"


def test_stream_no_sources_passthrough():
    items = _chunks(f"x {BAD}", "", random.Random(0))
    out = _collect(items, data={"messages": [{"role": "user", "content": "hi"}]})
    assert out == items and _joined(out)[0] == f"x {BAD}"


def test_stream_legacy_function_call_held_until_finish():
    items = [ModelResponseStream(id="x", model="m", choices=[{"index": 0, "delta": {
                 "function_call": {"name": "fetch", "arguments": BAD}}}]),
             ModelResponseStream(id="x", model="m", choices=[{"index": 0, "delta": {}, "finish_reason": "function_call"}])]
    out = _collect(items)
    args = "".join((c.choices[0].delta.function_call.arguments or "") for c in out
                   if c.choices and c.choices[0].delta.function_call)
    assert args == SRC


def test_stream_legacy_function_call_tail_chunk_without_finish():
    items = [ModelResponseStream(id="x", model="m", choices=[{"index": 0, "delta": {
        "function_call": {"name": "fetch", "arguments": BAD}}}])]
    out = _collect(items)
    assert len(out) == 2 and out[-1].choices[0].delta.function_call.arguments == SRC


def test_plain_content_repair_drops_logprobs():
    lp = {"content": [{"token": "Fetching", "logprob": -0.1, "bytes": None, "top_logprobs": []}]}
    r = ModelResponse(choices=[{"index": 0, "finish_reason": "stop", "logprobs": lp,
                                "message": {"role": "assistant", "content": f"Fetching {BAD}"}}])
    asyncio.run(handler.async_post_call_success_hook(DATA, None, r))
    assert r.choices[0].message.content == f"Fetching {SRC}"
    assert r.choices[0].logprobs is None  # the token list no longer spells the content


def test_plain_tool_args_repair_keeps_logprobs():
    lp = {"content": [{"token": "ok", "logprob": -0.1, "bytes": None, "top_logprobs": []}]}
    r = ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls", "logprobs": lp, "message": {
        "role": "assistant", "content": "ok",
        "tool_calls": [{"id": "c2", "type": "function",
                        "function": {"name": "fetch", "arguments": json.dumps({"url": BAD})}}]}}])
    asyncio.run(handler.async_post_call_success_hook(DATA, None, r))
    assert json.loads(r.choices[0].message.tool_calls[0].function.arguments) == {"url": SRC}
    assert r.choices[0].logprobs  # content untouched, so its logprobs still match
