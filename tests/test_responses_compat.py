"""OpenAI Responses wire format: request indexing, plain and streamed repair."""
import copy
import json
import random

from url_date_slash_restore import ResponsesStreamRepairer, index_responses_request, repair_response

# URLs are built from parts at runtime: hand-typed literals invite the very slip under test.
S, H = "/", "-"
D = ["2026", "12", "09"]
SRC = "https://news.example.org/" + S.join(D) + "/48217"
BAD = "https://news.example.org/" + H.join(D) + "/48217"
SRC2 = "https://blog.example.com/" + S.join(["2025", "01", "17"]) + "/post-title/"
BAD2 = "https://blog.example.com/" + H.join(["2025", "01", "17"]) + "/post-title/"


def _payload(**kw):
    p = {"model": "m", "instructions": "You are an agent.", "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "find the article"}]},
        {"type": "function_call", "call_id": "c1", "name": "search", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": json.dumps({"link": SRC})},
    ]}
    p.update(kw)
    return p


# ---------- indexing ----------

def test_index_tool_output_trusted():
    assert SRC in index_responses_request(_payload()).trusted


def test_index_instructions_and_developer_trusted():
    p = {"instructions": f"see {SRC}", "input": [{"role": "developer", "content": f"and {SRC2}"}]}
    idx = index_responses_request(p)
    assert SRC in idx.trusted and SRC2 in idx.trusted


def test_index_user_untrusted_string_and_items():
    idx = index_responses_request({"input": f"open {SRC}"})
    assert SRC in idx.exact and SRC not in idx.trusted
    idx = index_responses_request({"input": [{"role": "user", "content": f"open {SRC2}"}]})
    assert SRC2 in idx.exact and SRC2 not in idx.trusted


def test_index_custom_and_mcp_outputs_trusted():
    p = {"input": [{"type": "custom_tool_call_output", "call_id": "x", "output": SRC},
                   {"type": "mcp_call", "name": "f", "arguments": "{}", "output": SRC2}]}
    idx = index_responses_request(p)
    assert SRC in idx.trusted and SRC2 in idx.trusted


def test_index_assistant_never_source():
    p = {"input": [{"type": "message", "role": "assistant",
                    "content": [{"type": "output_text", "text": BAD}]},
                   {"type": "function_call", "call_id": "c", "name": "f", "arguments": json.dumps({"u": BAD})},
                   {"type": "reasoning", "summary": [{"type": "summary_text", "text": BAD}]}]}
    assert not index_responses_request(p).exact


# ---------- plain ----------

def _resp(*items):
    return {"id": "resp_1", "object": "response", "status": "completed", "output": list(items)}


def test_plain_message_and_function_call():
    r = _resp({"type": "message", "role": "assistant",
               "content": [{"type": "output_text", "text": f"See {BAD}.", "annotations": []}]},
              {"type": "function_call", "call_id": "c2", "name": "fetch",
               "arguments": json.dumps({"url": BAD}, indent=1)})
    ev = repair_response(r, index_responses_request(_payload()))
    assert r["output"][0]["content"][0]["text"] == f"See {SRC}."
    assert r["output"][1]["arguments"] == json.dumps({"url": SRC}, indent=1)  # formatting kept
    assert [(e["where"], e["kind"]) for e in ev] == [("content", "repaired"), ("tool_args", "repaired")]
    assert ev[1]["tool"] == "fetch"


def test_plain_custom_tool_local_shell_mcp():
    r = _resp({"type": "custom_tool_call", "call_id": "c", "name": "apply_patch", "input": f"+ link: {BAD}\n"},
              {"type": "local_shell_call", "call_id": "s", "action": {"type": "exec",
                                                                      "command": ["curl", "-s", BAD]}},
              {"type": "mcp_call", "name": "get", "arguments": json.dumps({"u": BAD})})
    repair_response(r, index_responses_request(_payload()))
    assert r["output"][0]["input"] == f"+ link: {SRC}\n"
    assert r["output"][1]["action"]["command"] == ["curl", "-s", SRC]
    assert json.loads(r["output"][2]["arguments"]) == {"u": SRC}


def test_plain_reasoning_and_citations_untouched():
    r = _resp({"type": "reasoning", "summary": [{"type": "summary_text", "text": BAD}]},
              {"type": "message", "content": [{"type": "output_text", "text": "x",
                                                "annotations": [{"type": "url_citation", "url": BAD}]}]})
    before = copy.deepcopy(r)
    repair_response(r, index_responses_request(_payload()))
    assert r == before


def test_plain_no_sources_no_change():
    r = _resp({"type": "message", "content": [{"type": "output_text", "text": BAD}]})
    before = copy.deepcopy(r)
    assert repair_response(r, index_responses_request({"input": "hi"})) == []
    assert r == before


# ---------- streaming ----------

def _text_stream(text, pieces, seq=True, done=True):
    """Events as vLLM emits them for one message item."""
    evs = [{"type": "response.created", "response": {"id": "r", "output": []}},
           {"type": "response.output_item.added", "output_index": 0,
            "item": {"id": "m", "type": "message", "role": "assistant", "content": []}},
           {"type": "response.content_part.added", "item_id": "m", "output_index": 0, "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []}}]
    for p in pieces:
        evs.append({"type": "response.output_text.delta", "item_id": "m", "output_index": 0, "content_index": 0,
                    "delta": p, "logprobs": []})
    if done:
        part = {"type": "output_text", "text": text, "annotations": []}
        evs += [{"type": "response.output_text.done", "item_id": "m", "output_index": 0, "content_index": 0,
                 "text": text, "logprobs": []},
                {"type": "response.content_part.done", "item_id": "m", "output_index": 0, "content_index": 0,
                 "part": dict(part)},
                {"type": "response.output_item.done", "output_index": 0,
                 "item": {"id": "m", "type": "message", "role": "assistant", "content": [dict(part)]}},
                {"type": "response.completed", "response": {"id": "r", "status": "completed", "output": [
                    {"id": "m", "type": "message", "role": "assistant", "content": [dict(part)]}]}}]
    if seq:
        for k, e in enumerate(evs):
            e["sequence_number"] = k
    return evs


def _split(s, rnd):
    out, i = [], 0
    while i < len(s):
        n = rnd.randint(1, 9)
        out.append(s[i:i + n])
        i += n
    return out


def _run(rep, evs):
    out = []
    for e in evs:
        out += rep.event(e)
    return out + rep.finish()


def test_stream_text_repaired_everywhere_and_renumbered():
    text = f"Read {BAD}"  # ends with the URL: its tail is released before output_text.done
    rnd = random.Random(1)
    for _ in range(30):
        rep = ResponsesStreamRepairer(index_responses_request(_payload()))
        out = _run(rep, _text_stream(text, _split(text, rnd)))
        deltas = [o for o in out if o["type"] == "response.output_text.delta"]
        assert "".join(d["delta"] for d in deltas) == f"Read {SRC}"
        assert all(d["item_id"] == "m" and d["content_index"] == 0 and d["logprobs"] == [] for d in deltas)
        types = [o["type"] for o in out]
        k = types.index("response.output_text.done")
        assert types[k - 1] == "response.output_text.delta"
        assert out[k]["text"] == f"Read {SRC}"
        assert out[k + 1]["part"]["text"] == f"Read {SRC}"
        assert out[k + 2]["item"]["content"][0]["text"] == f"Read {SRC}"
        assert out[-1]["response"]["output"][0]["content"][0]["text"] == f"Read {SRC}"
        assert [o["sequence_number"] for o in out] == list(range(len(out)))
        assert [(e["where"], e["kind"]) for e in rep.events] == [("content", "repaired")]  # logged once


def test_stream_function_call_args():
    args = json.dumps({"url": BAD})
    evs = [{"type": "response.output_item.added", "output_index": 1,
            "item": {"id": "f", "type": "function_call", "call_id": "c", "name": "fetch", "arguments": ""}}]
    for p in _split(args, random.Random(2)):
        evs.append({"type": "response.function_call_arguments.delta", "item_id": "f", "output_index": 1,
                    "delta": p})
    evs += [{"type": "response.function_call_arguments.done", "item_id": "f", "output_index": 1,
             "name": "fetch", "arguments": args},
            {"type": "response.output_item.done", "output_index": 1,
             "item": {"id": "f", "type": "function_call", "call_id": "c", "name": "fetch", "arguments": args}}]
    out = _run(ResponsesStreamRepairer(index_responses_request(_payload())), evs)
    js = "".join(o["delta"] for o in out if o["type"] == "response.function_call_arguments.delta")
    assert json.loads(js) == {"url": SRC}
    assert json.loads(out[-2]["arguments"]) == {"url": SRC}
    assert json.loads(out[-1]["item"]["arguments"]) == {"url": SRC}


def test_stream_custom_tool_input():
    patch = f"*** Add File: a.md\n+{BAD}"
    evs = [{"type": "response.custom_tool_call_input.delta", "item_id": "p", "output_index": 0, "delta": d}
           for d in _split(patch, random.Random(3))]
    evs.append({"type": "response.custom_tool_call_input.done", "item_id": "p", "output_index": 0, "input": patch})
    out = _run(ResponsesStreamRepairer(index_responses_request(_payload())), evs)
    assert "".join(o["delta"] for o in out if o["type"].endswith(".delta")) == patch.replace(BAD, SRC)
    assert out[-1]["input"] == patch.replace(BAD, SRC)


def test_stream_held_text_flushed_before_item_done_terminal_or_error():
    text = f"x {BAD}"
    for closer in ("response.output_item.done", "response.completed", "response.incomplete",
                   "response.failed", "error"):
        evs = _text_stream(text, [text], seq=True, done=False)
        e = {"type": closer, "sequence_number": len(evs)}
        if closer == "response.output_item.done":
            e.update(output_index=0, item={"type": "message", "content": []})
        evs.append(e)
        out = _run(ResponsesStreamRepairer(index_responses_request(_payload())), evs)
        assert out[-1]["type"] == closer
        assert out[-2] == {"type": "response.output_text.delta", "item_id": "m", "output_index": 0,
                           "content_index": 0, "delta": SRC, "logprobs": [], "sequence_number": len(evs) - 1}
        assert out[-1]["sequence_number"] == len(evs)


def test_stream_truncated_tail_from_finish():
    text = f"x {BAD}"
    evs = _text_stream(text, [text], done=False)
    rep = ResponsesStreamRepairer(index_responses_request(_payload()))
    out = []
    for e in evs:
        out += rep.event(e)
    tail = rep.finish()
    assert out[-1]["delta"] == "x "
    assert [t["delta"] for t in tail] == [SRC]
    assert tail[0]["sequence_number"] == out[-1]["sequence_number"] + 1


def test_stream_without_sequence_numbers():
    text = f"See {BAD2} ok"
    out = _run(ResponsesStreamRepairer(index_responses_request({"input": [
        {"type": "function_call_output", "call_id": "c", "output": SRC2}]})), _text_stream(text, list(text), seq=False))
    assert all("sequence_number" not in o for o in out)
    assert "".join(o["delta"] for o in out if o["type"] == "response.output_text.delta") == f"See {SRC2} ok"


def test_stream_two_parts_do_not_mix():
    evs = []
    for ci, t in ((0, f"a {BAD}"), (1, f"b {BAD2}")):
        evs.append({"type": "response.output_text.delta", "output_index": 0, "content_index": ci, "delta": t})
    evs += [{"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": f"a {BAD}"},
            {"type": "response.output_text.done", "output_index": 0, "content_index": 1, "text": f"b {BAD2}"}]
    p = {"input": [{"type": "function_call_output", "call_id": "c", "output": f"{SRC} {SRC2}"}]}
    out = _run(ResponsesStreamRepairer(index_responses_request(p)), evs)
    by_part = {}
    for o in out:
        if o["type"] == "response.output_text.delta":
            by_part[o["content_index"]] = by_part.get(o["content_index"], "") + o["delta"]
    assert by_part == {0: f"a {SRC}", 1: f"b {SRC2}"}


def test_stream_no_sources_passthrough():
    evs = _text_stream(BAD, [BAD])
    before = copy.deepcopy(evs)
    out = _run(ResponsesStreamRepairer(index_responses_request({"input": "hi"})), evs)
    assert out == before


def test_code_interpreter_code_plain_and_stream():
    r = _resp({"type": "code_interpreter_call", "id": "ci", "code": f"requests.get('{BAD}')"})
    repair_response(r, index_responses_request(_payload()))
    assert r["output"][0]["code"] == f"requests.get('{SRC}')"
    code = f"requests.get('{BAD}')"
    evs = [{"type": "response.code_interpreter_call_code.delta", "item_id": "ci", "output_index": 0, "delta": d}
           for d in _split(code, random.Random(4))]
    evs.append({"type": "response.code_interpreter_call_code.done", "item_id": "ci", "output_index": 0, "code": code})
    out = _run(ResponsesStreamRepairer(index_responses_request(_payload())), evs)
    assert "".join(o["delta"] for o in out if o["type"].endswith(".delta")) == code.replace(BAD, SRC)
    assert out[-1]["code"] == code.replace(BAD, SRC)
