"""Matcher boundary cases (shared with the Hermes plugin's test suite)."""
import json
import re

from url_date_slash_restore.matcher import SourceIndex, extract, key, repair, repair_value

S, H = "/", "-"
HOST = "https://a.example.com"
SEG = ["2026", "11", "17", "foo-bar", ""]
SRC = HOST + "/" + S.join(SEG)
BROKEN = HOST + "/" + H.join(SEG)
ALL_HYPHENS = HOST + "/" + H.join(SEG)
OTHER_HOST = "https://b.example.com/" + H.join(SEG)
DIFF_DIGITS = HOST + "/" + H.join(["2026", "11", "18", "foo-bar", ""])


def _fix(src_text, reply, trusted=True):
    idx = SourceIndex()
    idx.add_text(src_text, trusted=trusted)
    return repair(reply, idx)


def _key(u):
    return key(u)


def test_basic_repair():
    got, events = _fix(SRC, f"see {BROKEN} .")
    assert got == f"see {SRC} ."
    assert events and events[0]["kind"] == "repaired"


def test_trailing_punctuation_preserved():
    got, _ = _fix(SRC, f"link: {BROKEN}.")
    assert got == f"link: {SRC}."


def test_markdown_link():
    got, _ = _fix(SRC, f"[article]({BROKEN})")
    assert got == f"[article]({SRC})"


def test_cjk_brackets():
    got, _ = _fix(SRC, f"({BROKEN})")
    assert got == f"({SRC})"


def test_cjk_text_glued_after_url():
    for after in ("中文说明", "：后文", "，后文", "（注）", "…", "——", "」"):
        got, events = _fix(SRC, f"链接{BROKEN}{after}")
        assert got == f"链接{SRC}{after}", after
        assert events and events[0]["kind"] == "repaired"


def test_curly_quotes_around_url():
    got, _ = _fix(SRC, f"“{BROKEN}”")
    assert got == f"“{SRC}”"


def test_percent_encoded_cjk_path_kept_whole():
    from url_date_slash_restore.matcher import extract
    url = "https://example.com/wiki/%E5%8C%97%E4%BA%AC"
    assert extract(f"see {url} ok") == [url]


def test_exact_match_untouched():
    got, events = _fix(SRC, f"verbatim {SRC}")
    assert got == f"verbatim {SRC}"
    assert events == []


def test_hyphen_native_source_not_touched():
    # The source itself is hyphenated: the reply is already correct.
    got, _ = _fix(ALL_HYPHENS, ALL_HYPHENS)
    assert got == ALL_HYPHENS


def test_ambiguous_not_touched():
    # The reply's spelling matches two different real sources once "/" and
    # "-" collapse to one class -> leave alone, log the ambiguity.
    src_text = "https://d.example.com/a/b-c https://d.example.com/a-b/c"
    reply = "https://d.example.com/a-b-c"
    assert _key("https://d.example.com/a/b-c") == _key(reply) == _key("https://d.example.com/a-b/c")
    got, events = _fix(src_text, reply)
    assert got == reply
    assert events and events[0]["kind"] == "ambiguous"


def test_url_not_in_source_not_touched():
    got, _ = _fix(SRC, OTHER_HOST)
    assert got == OTHER_HOST


def test_other_characters_differ_not_touched():
    got, _ = _fix(SRC, DIFF_DIGITS)
    assert got == DIFF_DIGITS


def test_prose_dates_not_touched():
    reply = f"published 2026-11-17, see {BROKEN}"
    got, _ = _fix(SRC, reply)
    assert got == f"published 2026-11-17, see {SRC}"


def test_json_escaped_source_repaired():
    escaped = json.dumps({"url": SRC})  # slashes escaped as \/ in the payload
    got, _ = _fix(escaped, BROKEN)
    assert got == SRC


def test_exact_source_hit_no_events():
    # Reply already equals one exact source -> untouched, no events at all.
    path_slash = S.join(["a", "b-c"])
    path_hyphen = H.join(["a", "b-c"])
    src_text = f"https://d.example.com/{path_slash} https://d.example.com/{path_hyphen}"
    reply = f"https://d.example.com/{path_hyphen}"
    got, events = _fix(src_text, reply)
    assert got == reply
    assert events == []


def test_non_url_text_untouched():
    text = f"nothing here https://a.example.com/path with prose {BROKEN} end"
    got, _ = _fix(SRC, text)
    assert re.sub(r"https?://\S+", "U", got) == re.sub(r"https?://\S+", "U", text)


# ---------- only date separators are restored ----------

def _not_date(src: str, reply: str):
    got, events = _fix(src, reply)
    assert got == reply
    assert [e["kind"] for e in events] == ["not_date"]
    assert events[0]["candidate"] == src


def test_repo_owner_collision_not_touched():
    # Two different repos of two different owners: foo/bar-baz vs foo-bar/baz.
    gh = "https://github.com/"
    _not_date(gh + S.join(["foo", "bar-baz"]), gh + S.join(["foo-bar", "baz"]))


def test_package_path_without_date_not_touched():
    npm = "https://www.npmjs.com/package/"
    _not_date(npm + H.join(["react", "dom"]), npm + S.join(["react", "dom"]))


def test_slug_without_date_not_touched():
    docs = "https://docs.example.com/v2/"
    _not_date(docs + H.join(["getting", "started"]), docs + S.join(["getting", "started"]))


def test_digits_that_are_not_a_date_not_touched():
    # v2/3-4 has digits on both sides of the separator but is no date.
    _not_date(HOST + "/v" + S.join(["2", "3-4"]), HOST + "/v" + H.join(["2", "3-4"]))
    _not_date(HOST + "/a?x=" + H.join(["1", "2"]), HOST + "/a?x=" + S.join(["1", "2"]))


def test_host_change_not_touched():
    # "-" inside the host name: swapping it moves the host boundary.
    src = "https://" + H.join(["my", "site.com"]) + S.join(["", "2026", "11", "17", "post"])
    reply = "https://" + S.join(["my", "site.com"]) + S.join(["", "2026", "11", "17", "post"])
    _not_date(src, reply)


def test_hyphen_date_source_restored_from_slashes():
    # Reverse direction: the source uses hyphens, the model wrote slashes.
    src = HOST + "/" + H.join(["2026", "11", "17"]) + "/post"
    reply = HOST + "/" + S.join(["2026", "11", "17"]) + "/post"
    got, events = _fix(src, reply)
    assert got == src
    assert events[0]["kind"] == "repaired"


def test_year_last_and_partial_dates_restored():
    for seg in (["17", "11", "2026"], ["2026", "11"], ["2026", "1", "7"]):
        src = HOST + "/news/" + S.join(seg) + "/item"
        got, _ = _fix(src, HOST + "/news/" + H.join(seg) + "/item")
        assert got == src, seg


def test_user_only_reverse_refused():
    got, events = _fix(BROKEN, SRC, trusted=False)
    assert got == SRC and events[0]["kind"] == "wrong_direction"


def test_user_only_forward_restored():
    got, events = _fix(SRC, BROKEN, trusted=False)
    assert got == SRC and events[0]["source"] == "user"


def test_trusted_beats_user_spelling():
    idx = SourceIndex()
    idx.add_text(BROKEN, trusted=False)
    idx.add_text(SRC, trusted=True)
    assert repair(BROKEN, idx)[0] == SRC


def test_repair_value_nested_and_unchanged_identity():
    idx = SourceIndex()
    idx.add_text(SRC)
    args = {"url": BROKEN, "opts": {"urls": [BROKEN, "x"], "n": 3}}
    fixed, _ = repair_value(args, idx)
    assert fixed == {"url": SRC, "opts": {"urls": [SRC, "x"], "n": 3}}
    same = {"url": SRC, "n": 1}
    assert repair_value(same, idx)[0] is same


def test_user_typed_slash_not_turned_into_trusted_hyphens():
    idx = SourceIndex()
    idx.add_text(SRC, trusted=False)
    idx.add_text(BROKEN, trusted=True)
    got, events = repair(SRC, idx)
    assert got == SRC and events[0]["kind"] == "wrong_direction"


def test_not_date_event():
    got, events = _fix("https://d.example.com/a/b-c", "https://d.example.com/a-b/c")
    assert got == "https://d.example.com/a-b/c" and events[0]["kind"] == "not_date"


# A match that stops inside the URL (its own ")" or a raw ideograph) is only
# repaired when the source went on the same way; otherwise a source prefix would
# be spliced onto a suffix that never appeared anywhere.
PAREN_SRC = "https://example.org/2025/11/19/a(1)?id=1"
PAREN_BAD = "https://example.org/2025-11-19/a(1)"


def test_own_paren_with_other_suffix_not_spliced():
    got, events = _fix(f"see {PAREN_SRC}", f"go {PAREN_BAD}?id=2")
    assert got == f"go {PAREN_BAD}?id=2"
    assert [e["kind"] for e in events] == ["truncated"]


def test_own_paren_with_same_suffix_repaired():
    got, events = _fix(f"see {PAREN_SRC}", f"go {PAREN_BAD}?id=1 ok")
    assert got == f"go {PAREN_SRC} ok"
    assert events[0]["kind"] == "repaired"
    got, _ = _fix(f"see {PAREN_SRC}", f"[x]({PAREN_BAD}?id=1).")
    assert got == f"[x]({PAREN_SRC})."


def test_own_paren_unknown_to_source_not_spliced():
    # The source URL has no ")" after it, so the reply's ")?id=2" is its own.
    got, events = _fix("https://example.org/2025/11/19/a(1", f"{PAREN_BAD}?id=2")
    assert got == f"{PAREN_BAD}?id=2"
    assert events[0]["kind"] == "truncated"


def test_ideograph_path_with_other_suffix_not_spliced():
    src = '{"url": "https://example.org/news/2025/11/19/甲"}'
    got, events = _fix(src, "https://example.org/news/2025-11-19/乙")
    assert got == "https://example.org/news/2025-11-19/乙"
    assert events[0]["kind"] == "truncated"


def test_ideograph_path_with_same_suffix_repaired():
    src = '{"url": "https://example.org/news/2025/11/19/甲"}'
    got, _ = _fix(src, "见https://example.org/news/2025-11-19/甲。")
    assert got == "见https://example.org/news/2025/11/19/甲。"


def test_text_glued_after_url_still_repaired_when_source_was_not_cut():
    got, events = _fix(f'"{SRC}"', f"链接{BROKEN}中文说明")
    assert got == f"链接{SRC}中文说明"
    assert events[0]["kind"] == "repaired"


def test_cut_source_ending_in_prose_or_markdown_still_repairs():
    got, _ = _fix(f"[x]({PAREN_SRC})", f"go {PAREN_BAD}?id=1 ok")
    assert got == f"go {PAREN_SRC} ok"
    wiki = "https://en.wikipedia.org/wiki/2025/11/19/Foo_(bar)"
    got, _ = _fix(f"see {wiki}.", wiki.replace("2025/11/19", "2025-11-19"))
    assert got == wiki


def test_long_continuation_never_spliced():
    base = "https://example.org/2025/11/19/a(1)?q=" + "a" * 300
    got, events = _fix(f"see {base}1", base.replace("2025/11/19", "2025-11-19") + "2")
    assert events[0]["kind"] == "truncated"
    assert got.endswith("2") and "2025-11-19" in got


def test_long_continuation_differing_after_a_closer_never_spliced():
    for sep in ".)?":
        base = "https://example.org/2025/11/19/a(1)" + "a" * 255
        got, events = _fix(f"see {base}{sep}1", base.replace("2025/11/19", "2025-11-19") + f"{sep}2")
        assert events[0]["kind"] == "truncated", sep
        assert "2025-11-19" in got


def test_query_brackets_cut_the_same_way():
    src = "https://example.org/2025/11/19/search?filter[id]=1"
    bad = src.replace("2025/11/19", "2025-11-19")
    got, events = _fix(f"see {src}", bad[:-1] + "2")
    assert got == bad[:-1] + "2" and events[0]["kind"] == "truncated"
    got, _ = _fix(json.dumps({"url": src}), f"[x]({bad})")
    assert got == f"[x]({src})"
    got, events = _fix(f"see {src.replace('[id]', '{id}')}", bad.replace("[id]", "{id}")[:-1] + "2")
    assert events[0]["kind"] == "truncated"


def test_cut_after_trailing_punctuation_not_spliced():
    src = "https://example.org/2025/11/19/s?q=(foo.)&n=1"
    bad = src.replace("2025/11/19", "2025-11-19")
    got, events = _fix(f"see {src}", bad[:-1] + "2")
    assert got == bad[:-1] + "2" and events[0]["kind"] == "truncated"
    got, _ = _fix(f"see {src}", f"go {bad} ok")
    assert got == f"go {src} ok"
    src2 = "https://example.org/2025/11/19/report.最终版"
    got, events = _fix(f'"{src2}"', src2.replace("2025/11/19", "2025-11-19").replace("最终", "修订"))
    assert events[0]["kind"] == "truncated"


def test_markdown_emphasis_around_cut_url_still_repairs():
    got, _ = _fix(f"see {PAREN_SRC}", f"**{PAREN_BAD}?id=1** and ~~{PAREN_BAD}?id=1~~")
    assert got == f"**{PAREN_SRC}** and ~~{PAREN_SRC}~~"


def test_very_long_continuation_is_bounded():
    base = "https://example.org/2025/11/19/a(1)?q=" + "a" * 10000
    got, events = _fix(f"see {base}", base.replace("2025/11/19", "2025-11-19"))
    assert events[0]["kind"] == "truncated"


def test_glued_text_repairs_when_source_also_seen_whole():
    src = '{"u": "%s"} 另见%s中文' % (SRC, SRC)
    got, events = _fix(src, f"链接{BROKEN}说明")
    assert got == f"链接{SRC}说明"
    assert events[0]["kind"] == "repaired"


def test_source_cut_at_own_paren_is_not_seen_whole():
    got, events = _fix(f"see {PAREN_SRC}", "https://example.org/2025-11-19/a(1中文")
    assert got == "https://example.org/2025-11-19/a(1中文"
    assert events[0]["kind"] == "truncated"


def test_add_urls_without_context_never_splices_at_an_ideograph():
    idx = SourceIndex()
    idx.add_urls(extract("see https://example.org/2025/11/19/新闻"))
    reply = "go https://example.org/2025-11-19/修订版"
    got, events = repair(reply, idx)
    assert got == reply and events[0]["kind"] == "truncated"
