"""Open WebUI filter (integrations/open-webui), called the way Open WebUI calls it."""
import asyncio
import importlib.util
import json
from pathlib import Path

S, H = "/", "-"
SRC = "https://news.example.org/" + S.join(["2026", "12", "09"]) + "/48217"
BAD = "https://news.example.org/" + H.join(["2026", "12", "09"]) + "/48217"
OTHER = "https://other.example.org/" + H.join(["2026", "12", "09"]) + "/1"

_PATH = Path(__file__).resolve().parents[1] / "integrations" / "open-webui" / "url_date_slash_restore_filter.py"


def _filter():
    spec = importlib.util.spec_from_file_location("owui_filter", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Filter()


def _outlet_body(reply_id, content, output=None, extra=()):
    reply = {"id": reply_id, "role": "assistant", "content": content}
    if output is not None:
        reply["output"] = output
    return {"model": "m", "chat_id": "c", "id": reply_id,
            "messages": [{"id": "u1", "role": "user", "content": "find the article"}, *extra, reply]}


def test_request_sources_repair_outlet_content_and_output():
    f = _filter()
    req = {"messages": [{"role": "system", "content": f"Context from web search: {SRC}"},
                        {"role": "user", "content": "find the article"}]}
    asyncio.run(f.request(req, __metadata__={"message_id": "a1"}))
    out = [{"type": "message", "content": [{"type": "output_text", "text": f"Read {BAD}"}]}]
    body = asyncio.run(f.outlet(_outlet_body("a1", f"Read {BAD}", out), __metadata__={"message_id": "a1"}))
    reply = body["messages"][-1]
    assert reply["content"] == f"Read {SRC}"
    assert reply["output"][0]["content"][0]["text"] == f"Read {SRC}"
    assert "a1" not in f._sources  # state is dropped once the reply is finished


def test_request_accumulates_over_tool_loop_calls():
    f = _filter()
    asyncio.run(f.request({"messages": [{"role": "user", "content": "go"}]}, __metadata__={"message_id": "a1"}))
    asyncio.run(f.request({"messages": [{"role": "user", "content": "go"},
                                        {"role": "tool", "tool_call_id": "t", "content": json.dumps({"u": SRC})}]},
                          __metadata__={"message_id": "a1"}))
    body = asyncio.run(f.outlet(_outlet_body("a1", BAD)))
    assert body["messages"][-1]["content"] == SRC


def test_outlet_alone_uses_saved_sources_and_tool_output():
    f = _filter()
    extra = [{"id": "a0", "role": "assistant", "content": "earlier",
              "output": [{"type": "function_call_output", "call_id": "t", "output": f"result {SRC}"}]}]
    body = asyncio.run(f.outlet(_outlet_body("a1", f"See {BAD}", extra=extra)))
    assert body["messages"][-1]["content"] == f"See {SRC}"
    body = asyncio.run(f.outlet(_outlet_body("a2", f"See {BAD}", extra=[
        {"id": "a0", "role": "assistant", "content": "x", "sources": [{"source": {"url": SRC}}]}])))
    assert body["messages"][-1]["content"] == f"See {SRC}"


def test_only_the_finished_reply_changes_and_no_source_no_change():
    f = _filter()
    asyncio.run(f.request({"messages": [{"role": "system", "content": SRC}]}, __metadata__={"message_id": "a2"}))
    extra = [{"id": "a1", "role": "assistant", "content": f"old {BAD}"}]
    body = asyncio.run(f.outlet(_outlet_body("a2", f"new {BAD} and {OTHER}", extra=extra)))
    assert body["messages"][1]["content"] == f"old {BAD}"
    assert body["messages"][-1]["content"] == f"new {SRC} and {OTHER}"
    plain = asyncio.run(_filter().outlet(_outlet_body("a3", f"x {BAD}")))
    assert plain["messages"][-1]["content"] == f"x {BAD}"


def test_user_link_repaired_only_back_to_slashes():
    f = _filter()
    body = {"id": "a1", "messages": [{"id": "u", "role": "user", "content": f"open {SRC}"},
                                     {"id": "a1", "role": "assistant", "content": f"ok {BAD}"}]}
    assert asyncio.run(f.outlet(body))["messages"][-1]["content"] == f"ok {SRC}"
    body = {"id": "a2", "messages": [{"id": "u", "role": "user", "content": f"open {BAD}"},
                                     {"id": "a2", "role": "assistant", "content": f"ok {SRC}"}]}
    assert asyncio.run(f.outlet(body))["messages"][-1]["content"] == f"ok {SRC}"


def test_state_is_bounded():
    f = _filter()
    for i in range(600):
        asyncio.run(f.request({"messages": [{"role": "system", "content": SRC}]}, __metadata__={"message_id": str(i)}))
    assert len(f._sources) == 512 and "0" not in f._sources


def test_outlet_alone_indexes_system_and_tool_messages():
    for role in ("system", "tool"):
        body = asyncio.run(_filter().outlet(_outlet_body("a1", f"See {BAD}", extra=[
            {"id": "s", "role": role, "content": f"context {SRC}"}])))
        assert body["messages"][-1]["content"] == f"See {SRC}"
