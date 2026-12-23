"""Pure URL-repair functions (no Hermes dependency, unit-testable).

Rule: a URL in the reply that is not an exact match for any indexed source
URL, but matches exactly one source URL once "/" and "-" are treated as the
same character, is replaced back to that source URL, provided the host is
the same and at least one swapped separator is inside a date. Multiple
matches (ambiguous), zero matches, or no date involved: leave the reply
untouched.

Provenance: sources are either trusted (tool results, system prompts: text
the model did not write and the user did not type) or untrusted (text the
user typed, which may itself be the broken spelling). Trusted spellings win.
Whenever a user's spelling is involved, either as the only candidate or as
the URL being written (the model copied the user exactly), a change is made
only in the direction models are known to break URLs: a "-" in the output
back to a "/". So a pasted broken link never breaks a good URL, and a good
link the user typed is never "repaired" into a tool's hyphenated spelling,
while a user's broken paste still does not shield the model's broken URL
from a trusted slash spelling.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

# A URL ends at whitespace, quotes, angle brackets, closing brackets,
# CJK punctuation, or a backslash.
# Backslash matters because tool results often arrive as JSON strings,
# where the URL is immediately followed by \n or \" escapes; without this
# the escape tail would be swallowed into the URL.
# CJK ideographs, fullwidth forms, curly quotes, ellipsis and em dash also end
# a URL: Chinese/Japanese replies often glue text straight onto a link with no
# space, and swallowing it made the URL miss its source. Trade-off: an IRI with
# raw ideographs in its path is cut at the first one; repair() then checks what
# followed the cut (see _cut_inside). Percent-encoded URLs are unaffected.
_CJK_STOP = (
    "\u2018\u2019\u201c\u201d\u2014\u2026"
    "\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
)
URL_RE = re.compile(r"https?://[^\s<>\"'`)\]}\\" + _CJK_STOP + "]+")
_TRAIL = ".,;:!?"
_SEP = re.compile(r"[/-]")


def _strip(u: str) -> str:
    return u.rstrip(_TRAIL)


# A match can stop while the URL itself goes on: at a ")", "]" or "}" that
# closes a bracket opened inside the URL (Wikipedia-style "Foo_(bar)", query
# keys like "filter[id]") or at a raw ideograph in an IRI path. Repairing only the part before the stop would splice a source prefix
# onto the model's own suffix, a URL that never appeared anywhere. Such a match
# is repaired only when its source was cut the same way and went on with the
# same text (its "continuation").
_IDEOGRAPH = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CONT_RE = re.compile(r"[^\s<>\"'`\\" + _CJK_STOP.replace("\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff", "") + "]*")
_CONT_MAX = 256
_CONT_SCAN = 4096  # never scan further than this for one continuation
# Dropped from the end of a continuation before comparing: sentence punctuation,
# closing brackets, and Markdown emphasis around a link (**url**, ~~url~~).
_CLOSERS = ")]}>*~" + _TRAIL


_OPENER = {")": "(", "]": "[", "}": "{"}


def _cut_inside(u: str, text: str, end: int) -> bool:
    nxt = text[end:end + 1]
    if nxt in _OPENER and nxt:
        return u.count(_OPENER[nxt]) > u.count(nxt)
    return bool(nxt) and _IDEOGRAPH.match(nxt) is not None


def _continuation(text: str, end: int) -> str:
    """What follows a cut match, without the punctuation or closing brackets that
    may end it in prose or Markdown. Longer than _CONT_MAX: kept one char over the
    limit, so it never compares equal and the match is left alone."""
    run = _CONT_RE.match(text, end, end + _CONT_SCAN).group(0)
    c = run.rstrip(_CLOSERS) if len(run) < _CONT_SCAN else run
    return c if len(c) <= _CONT_MAX else c[:_CONT_MAX + 1]


def _same_continuation(reply_cont: str, source_conts: Set[str]) -> bool:
    return len(reply_cont) <= _CONT_MAX and reply_cont in source_conts


def key(u: str) -> str:
    return _SEP.sub("\0", u)


def extract(text: str) -> List[str]:
    if not text:
        return []
    text = text.replace("\\/", "/")  # some tools return JSON-escaped slashes
    return [_strip(m.group(0)) for m in URL_RE.finditer(text)]


class SourceIndex:
    """Source URLs seen in one session, with whether each came from a trusted source."""

    def __init__(self, max_urls: int = 20000):
        self.exact: Set[str] = set()
        self.trusted: Set[str] = set()
        self.by_key: Dict[str, Set[str]] = {}
        # Source URL -> what followed it where the match stopped inside the URL.
        self.continuations: Dict[str, Set[str]] = {}
        # Source URLs also seen whole (not cut inside at all): text glued onto
        # such a URL in a reply is still taken as text, not as more URL.
        self.seen_whole: Set[str] = set()
        self.max_urls = max_urls

    def add_urls(self, urls: List[str], trusted: bool = True) -> int:
        """Add already-extracted URLs; returns how many were new.

        A URL seen first from the user and later from a tool is upgraded to
        trusted (that does not count as new).
        """
        n = 0
        for u in urls:
            if u in self.exact:
                if trusted:
                    self.trusted.add(u)
                continue
            if len(self.exact) >= self.max_urls:
                continue
            self.exact.add(u)
            if trusted:
                self.trusted.add(u)
            self.by_key.setdefault(key(u), set()).add(u)
            n += 1
        return n

    def add_text(self, text: str, trusted: bool = True) -> int:
        if not text:
            return 0
        text = text.replace("\\/", "/")
        n = 0
        for m in URL_RE.finditer(text):
            raw = m.group(0)
            u = _strip(raw)
            n += self.add_urls([u], trusted)
            cut = _cut_inside(raw, text, m.end())
            if u in self.exact and not cut:
                self.seen_whole.add(u)
            if u in self.exact and cut:
                conts = self.continuations.setdefault(u, set())
                if len(conts) < 16:
                    # From the end of u: trailing ".,;:!?" stripped off u belong to the rest.
                    conts.add(_continuation(text, m.start() + len(u)))
        return n


# A date inside a URL: year-first (2026/11/17, 2026-11, 2026/1/7) or
# year-last (17/11/2026, 11-17-2026), with "/" or "-" as separators.
_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[/-]\d{1,2}(?:[/-]\d{1,2})?"
    r"|\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2})(?!\d)"
)


def _authority(u: str) -> str:
    return re.split(r"[/?#]", u.split("://", 1)[-1], maxsplit=1)[0]


def date_slip(reply_url: str, source_url: str) -> bool:
    """True when the reply URL is the source URL with date separators swapped.

    Called for a reply URL whose only differences from its single candidate
    source are "/" vs "-" (same key). Accept the swap only when the host is
    identical and at least one changed separator sits inside a date in the
    source. Without a date the two spellings are as likely to be two different
    real URLs (github.com/foo/bar-baz vs github.com/foo-bar/baz, two repos of
    two owners) as one URL mistyped, so the reply is left as written.
    """
    if len(reply_url) != len(source_url) or _authority(reply_url) != _authority(source_url):
        return False
    changed = [i for i, (a, b) in enumerate(zip(reply_url, source_url)) if a != b]
    spans = [m.span() for m in _DATE_RE.finditer(source_url)]
    return any(start <= i < end for i in changed for start, end in spans)


def restores_slashes(reply_url: str, source_url: str) -> bool:
    """True when every differing character is a reply "-" where the source has "/"."""
    return len(reply_url) == len(source_url) and all(
        a == b or (a == "-" and b == "/") for a, b in zip(reply_url, source_url))


def repair(text: str, index: SourceIndex) -> Tuple[str, List[dict]]:
    """Return (repaired text, events).

    Event kinds: repaired; ambiguous (several sources match); not_date (one
    source matches but no date separator changed, so the URL is left alone);
    wrong_direction (a user's spelling is involved and the change would turn
    slashes into hyphens, the reverse of the known model slip); truncated (the
    match stopped inside the URL, at its own ")" or at an ideograph, and the
    rest does not match how the source went on, so a repair would splice the
    source onto a suffix no source has).
    """
    events: List[dict] = []
    if not text or not index.exact:
        return text, events

    def sub(m: "re.Match[str]") -> str:
        raw = m.group(0)
        u = _strip(raw)
        tail = raw[len(u):]
        if u in index.trusted:
            return raw
        cands = index.by_key.get(key(u))
        if not cands:
            return raw
        pool = cands & index.trusted
        user_only = not pool
        typed = u in cands  # not trusted (checked above), so the user typed exactly this
        if user_only:
            if typed:
                return raw
            pool = cands
        if len(pool) > 1:
            events.append({"kind": "ambiguous", "url": u, "candidates": sorted(pool)})
            return raw
        (src,) = pool
        if not date_slip(u, src):
            events.append({"kind": "not_date", "url": u, "candidate": src})
            return raw
        # A user's spelling (as candidate, or as the URL being written) is only ever
        # overridden in the direction models break links: "-" back to "/".
        if (user_only or typed) and not restores_slashes(u, src):
            events.append({"kind": "wrong_direction", "url": u, "candidate": src})
            return raw
        if _cut_inside(raw, m.string, m.end()):
            conts = index.continuations.get(src)
            # A ")" of the URL's own: the source must have gone on the same way.
            # An ideograph: text glued onto the link if the source was seen whole,
            # otherwise the source's ideographs must match too. A URL indexed
            # through add_urls has no context, so it is never seen whole.
            bracket = m.string[m.end()] in _OPENER
            if (bracket or src not in index.seen_whole) and not _same_continuation(
                    _continuation(m.string, m.start() + len(u)), conts or set()):
                events.append({"kind": "truncated", "url": u, "candidate": src})
                return raw
        events.append({"kind": "repaired", "from": u, "to": src,
                       "source": "user" if user_only else "trusted"})
        return src + tail

    return URL_RE.sub(sub, text), events


def repair_value(value: Any, index: SourceIndex, _depth: int = 0) -> Tuple[Any, List[dict]]:
    """Repair every string inside a JSON-shaped value (tool-call arguments).

    Dicts and lists are walked recursively (keys are left alone); other
    types pass through. Returns (value, events). The input is never mutated:
    a container is copied only when something inside it changed, so an
    unchanged value comes back as the very same object.
    """
    if isinstance(value, str):
        if "http" not in value:
            return value, []
        fixed, events = repair(value, index)
        return (value if fixed == value else fixed), events
    if _depth >= 32:
        return value, []
    events: List[dict] = []
    if isinstance(value, dict):
        out: Dict[Any, Any] = {}
        changed = False
        for k, v in value.items():
            nv, ev = repair_value(v, index, _depth + 1)
            events.extend(ev)
            changed = changed or nv is not v
            out[k] = nv
        return (out if changed else value), events
    if isinstance(value, (list, tuple)):
        items = []
        changed = False
        for v in value:
            nv, ev = repair_value(v, index, _depth + 1)
            events.extend(ev)
            changed = changed or nv is not v
            items.append(nv)
        if not changed:
            return value, events
        return (type(value)(items) if isinstance(value, tuple) else items), events
    return value, []
