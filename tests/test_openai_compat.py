"""OpenAI wire-format repair: plain completions, streaming, request indexing."""
import copy
import json
import random

from url_date_slash_restore import SourceIndex, StreamRepairer, index_messages, repair, repair_completion
from url_date_slash_restore.openai_compat import _safe_cut

# URLs are built from parts at runtime: hand-typed literals invite the very slip under test.
S, H = "/", "-"
D = ["2026", "12", "09"]
SRC = "https://news.example.org/" + S.join(D) + "/48217"
BAD = "https://news.example.org/" + H.join(D) + "/48217"
SRC2 = "https://blog.example.com/" + S.join(["2025", "01", "17"]) + "/post-title/"
BAD2 = "https://blog.example.com/" + H.join(["2025", "01", "17"]) + "/post-title/"


def _req(*msgs):
    return [{"role": r, "content": c} for r, c in msgs]


# ---------- indexing ----------

def test_index_roles_and_trust():
    idx = index_messages(_req(("system", f"docs {SRC2}"), ("user", f"see {BAD}"),
                              ("assistant", f"wrote {BAD2}"), ("tool", json.dumps({"u": SRC}))))
    assert SRC in idx.trusted and SRC2 in idx.trusted
    assert BAD in idx.exact and BAD not in idx.trusted
    assert BAD2 not in idx.exact  # assistant text is never a source


def test_index_multipart_user_content():
    idx = index_messages([{"role": "user", "content": [{"type": "text", "text": f"open {SRC}"}]}])
    assert SRC in idx.exact


# ---------- non-streamed ----------

def _completion(content=None, args=None):
    msg = {"role": "assistant", "content": content}
    if args is not None:
        msg["tool_calls"] = [{"id": "c1", "type": "function",
                              "function": {"name": "fetch", "arguments": args}}]
    return {"id": "x", "object": "chat.completion", "choices": [{"index": 0, "message": msg,
                                                                  "finish_reason": "stop"}]}


def test_repair_completion_content_and_args():
    idx = index_messages(_req(("tool", SRC)))
    args = json.dumps({"url": BAD, "timeout": 5}, separators=(",", ":"))
    resp = _completion(f"Here: {BAD}.", args)
    events = repair_completion(resp, idx)
    msg = resp["choices"][0]["message"]
    assert msg["content"] == f"Here: {SRC}."
    # raw-text repair keeps the JSON formatting byte for byte
    assert msg["tool_calls"][0]["function"]["arguments"] == args.replace(BAD, SRC)
    assert [e["where"] for e in events] == ["content", "tool_args"]


def test_repair_completion_reasoning_untouched():
    idx = index_messages(_req(("tool", SRC)))
    resp = _completion(BAD)
    resp["choices"][0]["message"]["reasoning_content"] = f"thinking about {BAD}"
    repair_completion(resp, idx)
    assert resp["choices"][0]["message"]["reasoning_content"] == f"thinking about {BAD}"


def test_repair_completion_user_only_reverse_not_applied():
    idx = index_messages(_req(("user", f"this 404s {BAD}")))
    resp = _completion(f"the right one is {SRC}")
    events = repair_completion(resp, idx)
    assert resp["choices"][0]["message"]["content"] == f"the right one is {SRC}"
    assert events[0]["kind"] == "wrong_direction"


def test_no_sources_no_change():
    resp = _completion(BAD)
    assert repair_completion(resp, SourceIndex()) == []
    assert resp["choices"][0]["message"]["content"] == BAD


# ---------- streaming ----------

def test_safe_cut():
    assert _safe_cut("hello ") == 6
    assert _safe_cut("see ht") == 4
    assert _safe_cut("see https:/") == 4
    assert _safe_cut(f"see {BAD}") == 4
    assert _safe_cut(f"see {BAD} ok") == len(f"see {BAD} ok")


def _chunks_for(text, args, sizes, rng):
    """Split content and arguments into random deltas, interleaved like a real server."""
    def split(s):
        out, i = [], 0
        while i < len(s):
            n = rng.choice(sizes)
            out.append(s[i:i + n]); i += n
        return out
    chunks = [{"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
               "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}]
    for piece in split(text):
        chunks.append({"id": "x", "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
    if args is not None:
        chunks.append({"id": "x", "choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "c1", "type": "function", "function": {"name": "fetch", "arguments": ""}}]},
            "finish_reason": None}]})
        for piece in split(args):
            chunks.append({"id": "x", "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": piece}}]}, "finish_reason": None}]})
    chunks.append({"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    return chunks


def _collect(chunks):
    text, args = "", ""
    for c in chunks:
        for ch in c.get("choices", []):
            d = ch.get("delta") or {}
            text += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                args += (tc.get("function") or {}).get("arguments") or ""
    return text, args


TEXTS = [
    f"Sure. The article is at {BAD} and the follow-up at {BAD2}. Done",
    f"{BAD}",
    f"链接：{BAD}，还有（{BAD2}）",
    f"[a]({BAD}) and <{BAD2}> and ht tp and https:/ nothing http://x.y/ok",
    f"no links here at all, only 2026-12-09 as a date",
]
ARGS = [json.dumps({"url": BAD}), json.dumps({"cmd": f"curl -s '{BAD2}' | head", "n": 1}), None]


def test_stream_equals_plain_for_random_splits():
    idx = index_messages(_req(("tool", f"{SRC} {SRC2}")))
    rng = random.Random(1234)
    for text in TEXTS:
        expect_text = repair(text, idx)[0]
        for args in ARGS:
            expect_args = repair(args, idx)[0] if args else ""
            for _ in range(60):
                sizes = rng.choice([[1], [1, 2, 3], [5, 17], [64]])
                chunks = _chunks_for(text, args, sizes, rng)
                rep = StreamRepairer(idx)
                out = [rep.chunk(copy.deepcopy(c)) for c in chunks]
                tail = rep.finish()
                if tail:
                    out.append(tail)
                got_text, got_args = _collect(out)
                assert got_text == expect_text, (sizes, got_text)
                assert got_args == expect_args, (sizes, got_args)


def test_stream_without_finish_reason_flushed_by_finish():
    idx = index_messages(_req(("tool", SRC)))
    rep = StreamRepairer(idx)
    out = rep.chunk({"id": "x", "choices": [{"index": 0, "delta": {"content": f"see {BAD}"}}]})
    assert out["choices"][0]["delta"]["content"] == "see "
    tail = rep.finish()
    assert tail["choices"][0]["delta"]["content"] == SRC
    assert tail["id"] == "x"
    assert rep.finish() is None


def test_stream_text_is_not_delayed_without_urls():
    idx = index_messages(_req(("tool", SRC)))
    rep = StreamRepairer(idx)
    out = rep.chunk({"choices": [{"index": 0, "delta": {"content": "plain words "}}]})
    assert out["choices"][0]["delta"]["content"] == "plain words "


def test_stream_two_choices_independent():
    idx = index_messages(_req(("tool", SRC)))
    rep = StreamRepairer(idx)
    got = {0: "", 1: ""}
    for piece in [BAD[:20], BAD[20:], " end"]:
        c = rep.chunk({"choices": [{"index": 0, "delta": {"content": piece}},
                                   {"index": 1, "delta": {"content": piece.upper()}}]})
        for ch in c["choices"]:
            got[ch["index"]] += ch["delta"]["content"]
    assert got[0] == f"{SRC} end"
    assert got[1] == f"{BAD.upper()} END"  # different host spelling: no source, untouched


def test_stream_usage_chunk_passthrough():
    idx = index_messages(_req(("tool", SRC)))
    rep = StreamRepairer(idx)
    usage = {"id": "x", "choices": [], "usage": {"prompt_tokens": 3}}
    assert rep.chunk(copy.deepcopy(usage)) == usage


# ---------- streaming edge cases ----------

def test_hold_is_bounded():
    from url_date_slash_restore.openai_compat import HOLD_MAX
    idx = index_messages(_req(("tool", SRC)))
    rep = StreamRepairer(idx)
    released = ""
    run = "https://x.example/" + "a" * (HOLD_MAX + 100)
    for i in range(0, len(run), 1000):
        c = rep.chunk({"choices": [{"index": 0, "delta": {"content": run[i:i + 1000]}}]})
        released += c["choices"][0]["delta"]["content"]
    assert len(run) - len(released) <= HOLD_MAX  # never holds more than the cap
    assert any(e["kind"] == "hold_overflow" for e in rep.events)
    tail = rep.finish()
    released += tail["choices"][0]["delta"]["content"] if tail else ""
    assert released == run  # nothing lost or reordered


def test_stream_legacy_function_call_repaired():
    idx = index_messages(_req(("tool", SRC)))
    rep = StreamRepairer(idx)
    args = json.dumps({"url": BAD})
    got = ""
    for i in range(0, len(args), 4):
        c = rep.chunk({"choices": [{"index": 0, "delta": {"function_call": {"arguments": args[i:i + 4]}}}]})
        got += c["choices"][0]["delta"]["function_call"]["arguments"]
    c = rep.chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "function_call"}]})
    got += (c["choices"][0]["delta"].get("function_call") or {}).get("arguments", "")
    assert json.loads(got) == {"url": SRC}


def test_logprobs_dropped_when_content_repaired():
    idx = index_messages(_req(("tool", SRC)))
    resp = _completion(BAD)
    resp["choices"][0]["logprobs"] = {"content": [{"token": BAD, "logprob": -0.1}]}
    repair_completion(resp, idx)
    assert resp["choices"][0]["logprobs"] is None
    clean = _completion("no links")
    clean["choices"][0]["logprobs"] = {"content": [{"token": "no", "logprob": -0.1}]}
    repair_completion(clean, idx)
    assert clean["choices"][0]["logprobs"] is not None


def test_finish_template_survives_usage_chunk():
    idx = index_messages(_req(("tool", SRC)))
    rep = StreamRepairer(idx)
    rep.chunk({"id": "c", "object": "chat.completion.chunk", "created": 7, "model": "m",
               "choices": [{"index": 0, "delta": {"content": f"see {BAD}"}}]})
    rep.chunk({"id": "c", "choices": [], "usage": {"total_tokens": 3}})
    tail = rep.finish()
    assert tail["object"] == "chat.completion.chunk" and tail["model"] == "m" and tail["created"] == 7
    assert tail["choices"][0]["delta"]["content"] == SRC


def test_logprobs_kept_when_only_tool_args_repaired():
    idx = index_messages(_req(("tool", SRC)))
    resp = _completion("fetching", json.dumps({"url": BAD}))
    resp["choices"][0]["logprobs"] = {"content": [{"token": "fetching", "logprob": -0.1}]}
    repair_completion(resp, idx)
    assert resp["choices"][0]["logprobs"] is not None
    assert json.loads(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"url": SRC}


def test_text_stream_repairer_split_url():
    from url_date_slash_restore import SourceIndex, TextStreamRepairer
    good = "https://example.org/news/2025/11/19/48217"
    idx = SourceIndex()
    idx.add_text(f"note {good}", trusted=True)
    r = TextStreamRepairer(idx)
    out = "".join(r.feed(p) for p in ["See https://exa", "mple.org/news/2025-", "11-19/48217", " now"]) + r.flush()
    assert out == f"See {good} now"
    assert [e["kind"] for e in r.events] == ["repaired"]
    r2 = TextStreamRepairer(idx)
    assert r2.feed("plain text") == "plain text" and r2.flush() == ""
    r3 = TextStreamRepairer(idx)
    assert r3.feed("ends at https://example.org/news/2025-11-19/48217") == "ends at "
    assert r3.flush() == good


def test_text_stream_repairer_error_keeps_held_text(monkeypatch):
    import pytest
    import url_date_slash_restore.openai_compat as oc
    from url_date_slash_restore import SourceIndex, TextStreamRepairer
    idx = SourceIndex()
    idx.add_text("note https://example.org/news/2025/11/19/48217", trusted=True)
    r = TextStreamRepairer(idx)
    assert r.feed("see https://example.org/news/2025-") == "see "
    real = oc._fix
    monkeypatch.setattr(oc, "_fix", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError):
        r.feed("11-19/48217 then")
    with pytest.raises(RuntimeError):
        r.flush()
    assert r.flush(repair=False) == "https://example.org/news/2025-"
    monkeypatch.setattr(oc, "_fix", real)


def test_stream_equals_plain_for_url_with_own_paren():
    # The ")" ends the match but belongs to the URL: the stream holds the rest
    # back so repair() sees the same suffix it would see unsplit.
    src = "https://example.org/" + S.join(D) + "/a(1)?id=1"
    bad = "https://example.org/" + H.join(D) + "/a(1)"
    idx = index_messages(_req(("tool", src)))
    rng = random.Random(4321)
    for text in (f"go {bad}?id=1 ok", f"go {bad}?id=2 ok", f"[x]({bad}?id=1).", f"{bad}?id=1"):
        expect = repair(text, idx)[0]
        for _ in range(60):
            sizes = rng.choice([[1], [1, 2, 3], [5, 17]])
            chunks = _chunks_for(text, None, sizes, rng)
            rep = StreamRepairer(idx)
            out = [rep.chunk(copy.deepcopy(c)) for c in chunks]
            tail = rep.finish()
            if tail:
                out.append(tail)
            assert _collect(out)[0] == expect, (text, sizes)
    assert repair(f"go {bad}?id=1 ok", idx)[0] == f"go {src} ok"


def test_stream_ideograph_path_not_repaired_on_a_shorter_prefix():
    # Source ends at "新闻"; the reply goes on to "新闻中心". A chunk boundary right
    # after "新闻" must not let the shorter source match and splice.
    src = "https://example.org/" + S.join(D) + "/新闻"
    bad = "https://example.org/" + H.join(D) + "/新闻中心"
    idx = index_messages(_req(("tool", json.dumps({"u": src}, ensure_ascii=False))))
    text = f"见{bad} 。"
    expect = repair(text, idx)[0]
    assert expect == text
    for cut in range(1, len(text)):
        rep = StreamRepairer(idx)
        chunks = [{"id": "x", "choices": [{"index": 0, "delta": {"content": part}}]} for part in (text[:cut], text[cut:])]
        out = [rep.chunk(c) for c in chunks]
        tail = rep.finish()
        if tail:
            out.append(tail)
        assert _collect(out)[0] == expect, cut


def test_stream_equals_plain_for_adjacent_markdown_links():
    src = "https://example.org/" + S.join(D) + "/a(1)?id=1"
    bad = "https://example.org/" + H.join(D) + "/a(1)?id=1"
    idx = index_messages(_req(("tool", f"see [a]({src})[b](https://other.org/x)")))
    text = f"[a]({bad})[b](https://other.org/x)"
    expect = repair(text, idx)[0]
    assert "2025" not in expect and S.join(D) in expect
    for cut in range(1, len(text)):
        rep = StreamRepairer(idx)
        out = [rep.chunk({"id": "x", "choices": [{"index": 0, "delta": {"content": p}}]})
               for p in (text[:cut], text[cut:])]
        tail = rep.finish()
        if tail:
            out.append(tail)
        assert _collect(out)[0] == expect, cut
