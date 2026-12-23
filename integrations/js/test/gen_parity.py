"""Write parity.json: cases run through the Python matcher, for the TS port to match.

Run from the repo root: .venv/Scripts/python integrations/js/test/gen_parity.py
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from url_date_slash_restore.matcher import SourceIndex, repair, repair_value  # noqa: E402

rng = random.Random(20261218)
HOSTS = ["example.org", "www.cnbc.com", "news.example.co.uk", "example.org:8080", "blog.example.com"]
SLUGS = ["48217", "nvidia-earnings", "a-b-c", "index.html", "q3-2026", "x", "a(1", "wiki/", "s?f[id", "q=(foo", "e" + "\U0001F600" * 3]
TAILS = ["", ".", ",", ")", "\"", "\\n", "。", "，看看", "?a=1&b=2-3", "#frag", " and more", "!", "\\\"}", ")?id=1", ")?id=2", ")).", "甲", "乙", "甲。", "]=1", "]=2", "}x", ".)&n=1", ".)&n=2", ".最终版", ".修订版", ")?id=1**", "新闻", "新闻中心", "中文"]


def date_path():
    y = rng.choice(["2025", "2026", "1999", "2031"])
    m = str(rng.randint(1, 12)).zfill(rng.choice([1, 2]))
    d = str(rng.randint(1, 28)).zfill(rng.choice([1, 2]))
    form = rng.randrange(4)
    if form == 0:
        return "/".join([y, m, d])
    if form == 1:
        return "/".join([y, m])
    if form == 2:
        return "/".join([d, m, y])
    return "-".join([y, m, d])


def url():
    parts = [rng.choice(HOSTS)]
    if rng.random() < 0.5:
        parts.append(rng.choice(["news", "a-b", "2026-review", "en"]))
    if rng.random() < 0.85:
        parts.append(date_path())
    parts.append(rng.choice(SLUGS))
    return rng.choice(["https://", "http://"]) + "/".join(parts)


def mutate(u):
    chars = list(u)
    idx = [i for i, c in enumerate(chars) if c in "/-" and i > u.index("://") + 3]
    for i in rng.sample(idx, k=min(len(idx), rng.randint(0, 3))):
        chars[i] = "-" if chars[i] == "/" else "/"
    s = "".join(chars)
    if rng.random() < 0.1:
        s = s.replace("example.org", "example.net")
    return s


cases = []
for _ in range(600):
    trusted = [url() for _ in range(rng.randint(0, 4))]
    untrusted = [url() for _ in range(rng.randint(0, 2))]
    pool = trusted + untrusted
    if pool and rng.random() < 0.3:
        trusted.append(mutate(rng.choice(pool)))  # near-duplicate sources -> ambiguity
    if pool and rng.random() < 0.2:
        untrusted.append(mutate(rng.choice(pool)))
    src_text = lambda us: " ".join(u + rng.choice(TAILS) for u in us)  # noqa: E731
    t_text, u_text = src_text(trusted), src_text(untrusted)
    if rng.random() < 0.2:
        t_text = json.dumps({"results": [{"url": u.replace("/", "\\/")} for u in trusted]})
    reply_urls = [mutate(rng.choice(pool)) if pool and rng.random() < 0.8 else url() for _ in range(rng.randint(1, 3))]
    reply = " ".join("see " + u + rng.choice(TAILS) for u in reply_urls)
    idx = SourceIndex()
    idx.add_text(t_text)
    idx.add_text(u_text, trusted=False)
    out, events = repair(reply, idx)
    args = {"url": reply_urls[0], "list": reply_urls, "n": 3, "nested": {"cmd": "curl " + reply_urls[-1]}}
    out_args, args_events = repair_value(args, idx)
    cases.append({"trusted": t_text, "untrusted": u_text, "reply": reply, "out": out, "events": events,
                  "args": args, "out_args": out_args, "args_events": args_events})

out_path = Path(__file__).with_name("parity.json")
out_path.write_text(json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
kinds = {}
for c in cases:
    for e in c["events"]:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
print(len(cases), "cases", kinds)
