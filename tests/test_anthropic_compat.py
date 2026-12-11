"""Anthropic Messages wire format: request indexing, plain and streamed repair."""
import copy
import json
import random

from url_date_slash_restore import (AnthropicStreamRepairer, SourceIndex, index_anthropic_request,
                                    repair_message)

# URLs are built from parts at runtime: hand-typed literals invite the very slip under test.
S, H = "/", "-"
D = ["2026", "12", "09"]
SRC = "https://news.example.org/" + S.join(D) + "/48217"
BAD = "https://news.example.org/" + H.join(D) + "/48217"
SRC2 = "https://blog.example.com/" + S.join(["2025", "01", "17"]) + "/post-title/"
BAD2 = "https://blog.example.com/" + H.join(["2025", "01", "17"]) + "/post-title/"


def _payload(**kw):
    p = {"model": "m", "max_tokens": 100, "messages": [
        {"role": "user", "content": "find the article"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "search", "input": {"q": "x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": [{"type": "text", "text": json.dumps({"link": SRC})}]}]},
    ]}
    p.update(kw)
    return p


# ---------- indexing ----------

def test_index_tool_result_is_trusted():
    idx = index_anthropic_request(_payload())
    assert SRC in idx.trusted


def test_index_tool_result_string_content():
    p = _payload()
    p["messages"][2]["content"][0]["content"] = f"result: {SRC}"
    assert SRC in index_anthropic_request(p).trusted


def test_index_system_string_and_blocks_trusted():
    assert SRC2 in index_anthropic_request(_payload(system=f"docs at {SRC2}")).trusted
    blocks = [{"type": "text", "text": f"docs at {SRC2}", "cache_control": {"type": "ephemeral"}}]
    assert SRC2 in index_anthropic_request(_payload(system=blocks)).trusted


def test_index_user_text_untrusted_both_shapes():
    p = _payload()
    p["messages"][0]["content"] = f"see {BAD}"
    idx = index_anthropic_request(p)
    assert BAD in idx.exact and BAD not in idx.trusted
    p["messages"][0]["content"] = [{"type": "text", "text": f"see {BAD2}"}]
    idx = index_anthropic_request(p)
    assert BAD2 in idx.exact and BAD2 not in idx.trusted


def test_index_assistant_text_and_tool_use_never_sources():
    p = _payload()
    p["messages"][1]["content"] = [{"type": "text", "text": f"wrote {BAD}"},
                                   {"type": "tool_use", "id": "t1", "name": "fetch", "input": {"url": BAD2}}]
    idx = index_anthropic_request(p)
    assert BAD not in idx.exact and BAD2 not in idx.exact


def test_index_server_tool_result_in_assistant_is_trusted():
    p = _payload()
    p["messages"][1]["content"] = [{"type": "web_search_tool_result", "tool_use_id": "s1",
                                    "content": [{"type": "web_search_result", "url": SRC2, "title": "t"}]}]
    assert SRC2 in index_anthropic_request(p).trusted


def test_index_garbage_is_harmless():
    assert not index_anthropic_request({"messages": [None, 3, {"role": "user"}]}).exact
    assert not index_anthropic_request("nope").exact


# ---------- non-streamed ----------

def _message(*blocks):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": list(blocks), "stop_reason": "end_turn"}


def test_repair_text_and_tool_input():
    idx = index_anthropic_request(_payload())
    resp = _message({"type": "thinking", "thinking": f"maybe {BAD}", "signature": "sig"},
                    {"type": "text", "text": f"Fetching {BAD} now."},
                    {"type": "tool_use", "id": "t2", "name": "fetch", "input": {"url": BAD, "n": 1}})
    ev = repair_message(resp, idx)
    assert resp["content"][1]["text"] == f"Fetching {SRC} now."
    assert resp["content"][2]["input"] == {"url": SRC, "n": 1}
    assert resp["content"][0]["thinking"] == f"maybe {BAD}"  # signed; untouched
    assert [(e["where"], e["kind"]) for e in ev] == [("content", "repaired"), ("tool_args", "repaired")]
    assert ev[1]["tool"] == "fetch"


def test_repair_nested_tool_input():
    idx = index_anthropic_request(_payload())
    resp = _message({"type": "tool_use", "id": "t", "name": "shell",
                     "input": {"cmd": f"curl -s '{BAD}'", "opts": [{"u": BAD}]}})
    repair_message(resp, idx)
    assert resp["content"][0]["input"] == {"cmd": f"curl -s '{SRC}'", "opts": [{"u": SRC}]}


def test_unchanged_input_object_identity_kept():
    idx = index_anthropic_request(_payload())
    inp = {"url": SRC}
    resp = _message({"type": "tool_use", "id": "t", "name": "fetch", "input": inp})
    assert repair_message(resp, idx) == []
    assert resp["content"][0]["input"] is inp


def test_user_paste_does_not_break_good_url():
    p = {"messages": [{"role": "user", "content": f"open {BAD}"}]}
    idx = index_anthropic_request(p)
    resp = _message({"type": "text", "text": f"Opening {SRC}."})
    ev = repair_message(resp, idx)
    assert resp["content"][0]["text"] == f"Opening {SRC}."
    assert [e["kind"] for e in ev] == ["wrong_direction"]


def test_no_sources_no_change():
    resp = _message({"type": "text", "text": f"see {BAD}"})
    before = copy.deepcopy(resp)
    assert repair_message(resp, SourceIndex()) == []
    assert resp == before


# ---------- streamed ----------

def _stream_events(text, args_json, text_cuts, json_cuts):
    evs = [{"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                                                  "content": [], "model": "m"}},
           {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
           {"type": "ping"}]
    for a, b in zip([0] + text_cuts, text_cuts + [len(text)]):
        evs.append({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text[a:b]}})
    evs.append({"type": "content_block_stop", "index": 0})
    evs.append({"type": "content_block_start", "index": 1,
                "content_block": {"type": "tool_use", "id": "t", "name": "fetch", "input": {}}})
    for a, b in zip([0] + json_cuts, json_cuts + [len(args_json)]):
        evs.append({"type": "content_block_delta", "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": args_json[a:b]}})
    evs.append({"type": "content_block_stop", "index": 1})
    evs.append({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}})
    evs.append({"type": "message_stop"})
    return evs


def _collect(out):
    text, js = "", ""
    for o in out:
        if o["type"] == "content_block_delta":
            d = o["delta"]
            if d["type"] == "text_delta":
                assert o["index"] == 0
                text += d["text"]
            else:
                assert o["index"] == 1
                js += d["partial_json"]
    return text, js


def _run_stream(evs, idx):
    rep = AnthropicStreamRepairer(idx)
    out = []
    for e in evs:
        out += rep.event(e)
    out += rep.finish()
    return out, rep


def test_stream_repairs_text_and_json_any_split():
    idx = index_anthropic_request(_payload())
    text = f"Fetching {BAD} now, then {BAD} again."
    args = json.dumps({"url": BAD})
    rnd = random.Random(7)
    for _ in range(200):
        tc = sorted(rnd.sample(range(1, len(text)), rnd.randint(0, 12)))
        jc = sorted(rnd.sample(range(1, len(args)), rnd.randint(0, 8)))
        out, rep = _run_stream(_stream_events(text, args, tc, jc), idx)
        t, j = _collect(out)
        assert t == text.replace(BAD, SRC)
        assert json.loads(j) == {"url": SRC}


def test_stream_tail_delta_precedes_block_stop():
    idx = index_anthropic_request(_payload())
    text = f"see {BAD}"  # URL runs to the end of the block: held until the stop
    out, _ = _run_stream(_stream_events(text, "{}", [5], []), idx)
    types = [(o["type"], o.get("index")) for o in out]
    stop0 = types.index(("content_block_stop", 0))
    assert types[stop0 - 1] == ("content_block_delta", 0)
    assert out[stop0 - 1]["delta"] == {"type": "text_delta", "text": SRC}
    assert types[-2:] == [("message_delta", None), ("message_stop", None)]


def test_stream_unstopped_block_flushed_before_message_delta():
    idx = index_anthropic_request(_payload())
    evs = [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
           {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"x {BAD}"}},
           {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}]
    out, _ = _run_stream(evs, idx)
    assert out[-2] == {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": SRC}}
    assert out[-1]["type"] == "message_delta"


def test_stream_truncated_finish_releases_held_text():
    idx = index_anthropic_request(_payload())
    rep = AnthropicStreamRepairer(idx)
    rep.event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    first = rep.event({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": f"x {BAD}"}})
    assert first[0]["delta"]["text"] == "x "
    assert rep.finish() == [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": SRC}}]
    assert rep.finish() == []


def test_stream_thinking_and_signature_untouched():
    idx = index_anthropic_request(_payload())
    evs = [{"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
           {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": f"hm {BAD}"}},
           {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "abc"}},
           {"type": "content_block_stop", "index": 0}]
    before = copy.deepcopy(evs)
    out, rep = _run_stream(evs, idx)
    assert out == before and rep.events == []


def test_stream_no_sources_is_identity():
    evs = _stream_events(f"see {BAD} ok", json.dumps({"url": BAD}), [3, 9], [4])
    before = copy.deepcopy(evs)
    out, _ = _run_stream(evs, SourceIndex())
    assert out == before


def test_stream_tool_use_start_with_prefilled_input():
    idx = index_anthropic_request(_payload())
    ev = {"type": "content_block_start", "index": 0,
          "content_block": {"type": "tool_use", "id": "t", "name": "fetch", "input": {"url": BAD}}}
    rep = AnthropicStreamRepairer(idx)
    assert rep.event(ev)[0]["content_block"]["input"] == {"url": SRC}


def test_server_and_mcp_tool_use_repaired_plain():
    idx = index_anthropic_request(_payload())
    resp = _message({"type": "server_tool_use", "id": "s", "name": "web_fetch", "input": {"url": BAD}},
                    {"type": "mcp_tool_use", "id": "m", "name": "fetch", "server_name": "web",
                     "input": {"url": BAD}})
    ev = repair_message(resp, idx)
    assert [b["input"] for b in resp["content"]] == [{"url": SRC}, {"url": SRC}]
    assert [e["where"] for e in ev] == ["tool_args", "tool_args"]


def test_server_and_mcp_tool_use_repaired_streamed():
    idx = index_anthropic_request(_payload())
    for kind in ("server_tool_use", "mcp_tool_use"):
        rep = AnthropicStreamRepairer(idx)
        out = rep.event({"type": "content_block_start", "index": 0,
                         "content_block": {"type": kind, "id": "x", "name": "fetch", "input": {"url": BAD}}})
        assert out[0]["content_block"]["input"] == {"url": SRC}
        args = json.dumps({"url": BAD})
        for k in range(0, len(args), 4):
            out += rep.event({"type": "content_block_delta", "index": 0,
                              "delta": {"type": "input_json_delta", "partial_json": args[k:k + 4]}})
        out += rep.event({"type": "content_block_stop", "index": 0})
        js = "".join(o["delta"]["partial_json"] for o in out if o["type"] == "content_block_delta")
        assert json.loads(js) == {"url": SRC}


def test_stream_error_flushes_held_text_before_error_and_nothing_after():
    idx = index_anthropic_request(_payload())
    rep = AnthropicStreamRepairer(idx)
    rep.event({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    out = rep.event({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": BAD}})
    assert out[0]["delta"]["text"] == ""  # whole chunk held: an empty delta, concatenation unaffected
    err = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    out = rep.event(err)
    assert out == [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": SRC}}, err]
    assert rep.finish() == []
