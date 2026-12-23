import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { SourceIndex, extract, repair, repairValue } from "../src/matcher.ts";

const GOOD = "https://example.org/news/2025/11/19/48217";
const BAD = "https://example.org/news/2025-11-19/48217";

function idx(trusted: string, untrusted = ""): SourceIndex {
  const i = new SourceIndex();
  i.addText(trusted, true);
  i.addText(untrusted, false);
  return i;
}

test("parity with the Python matcher", () => {
  const cases = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url), "utf8"));
  assert.ok(cases.length >= 500);
  for (const c of cases) {
    const i = idx(c.trusted, c.untrusted);
    const [out, events] = repair(c.reply, i);
    assert.equal(out, c.out, c.reply);
    assert.deepEqual(events, c.events, c.reply);
    const [args, argEvents] = repairValue(c.args, i);
    assert.deepEqual(args, c.out_args);
    assert.deepEqual(argEvents, c.args_events);
  }
});

test("repairs a hyphenated date back to the trusted source", () => {
  const [out, events] = repair(`Reminder: ${BAD}.`, idx(`result: ${GOOD}`));
  assert.equal(out, `Reminder: ${GOOD}.`);
  assert.equal(events[0].kind, "repaired");
});

test("a user's broken paste never breaks a good URL", () => {
  assert.equal(repair(`see ${GOOD}`, idx("", BAD))[0], `see ${GOOD}`);
  assert.equal(repair(`see ${BAD}`, idx("", GOOD))[0], `see ${GOOD}`);
});

test("no date involved: left alone", () => {
  const [out, events] = repair("https://github.com/foo-bar/baz", idx("https://github.com/foo/bar-baz"));
  assert.equal(out, "https://github.com/foo-bar/baz");
  assert.equal(events[0].kind, "not_date");
});

test("JSON-escaped and CJK-glued URLs", () => {
  assert.deepEqual(extract('{"url":"https:\\/\\/example.org\\/2025\\/11\\/19\\/x"}'), ["https://example.org/2025/11/19/x"]);
  assert.equal(repair(`链接${BAD}，看看`, idx(GOOD))[0], `链接${GOOD}，看看`);
});

test("repairValue keeps identity when nothing changes", () => {
  const args = { url: GOOD, n: 1, list: ["a"] };
  assert.equal(repairValue(args, idx(GOOD))[0], args);
  const fixed = repairValue({ url: BAD, n: 1 }, idx(GOOD))[0];
  assert.deepEqual(fixed, { url: GOOD, n: 1 });
});

test("__proto__ keys stay own properties and binary arrays are skipped", () => {
  const i = idx(GOOD);
  const input = JSON.parse(`{"__proto__": {"url": "${BAD}"}, "n": 1}`);
  const [fixed] = repairValue(input, i);
  assert.ok(Object.hasOwn(fixed, "__proto__"));
  assert.deepEqual((fixed as any)["__proto__"], { url: GOOD });
  assert.equal(Object.getPrototypeOf(fixed), Object.prototype);
  const bytes = new Uint8Array(4);
  assert.equal(repairValue(bytes, i)[0], bytes);
  const j = new SourceIndex();
  assert.equal(j.addValue({ data: new Uint8Array(1000) }), 0);
});

// A match that stops inside the URL (its own ")" or a raw ideograph) is only
// repaired when the source went on the same way.
const PAREN_SRC = "https://example.org/2025/11/19/a(1)?id=1";
const PAREN_BAD = "https://example.org/2025-11-19/a(1)";

test("own paren with another suffix is not spliced", () => {
  const [out, events] = repair(`go ${PAREN_BAD}?id=2`, idx(`see ${PAREN_SRC}`));
  assert.equal(out, `go ${PAREN_BAD}?id=2`);
  assert.deepEqual(events.map((e) => e.kind), ["truncated"]);
});

test("own paren with the same suffix is repaired", () => {
  assert.equal(repair(`go ${PAREN_BAD}?id=1 ok`, idx(`see ${PAREN_SRC}`))[0], `go ${PAREN_SRC} ok`);
  assert.equal(repair(`[x](${PAREN_BAD}?id=1).`, idx(`see ${PAREN_SRC}`))[0], `[x](${PAREN_SRC}).`);
});

test("ideograph path with another suffix is not spliced", () => {
  const src = '{"url": "https://example.org/news/2025/11/19/甲"}';
  const [out, events] = repair("https://example.org/news/2025-11-19/乙", idx(src));
  assert.equal(out, "https://example.org/news/2025-11-19/乙");
  assert.equal(events[0].kind, "truncated");
  assert.equal(repair("见https://example.org/news/2025-11-19/甲。", idx(src))[0], "见https://example.org/news/2025/11/19/甲。");
});

test("text glued after a URL is still repaired when the source was not cut", () => {
  assert.equal(repair(`链接${BAD}中文说明`, idx(`"${GOOD}"`))[0], `链接${GOOD}中文说明`);
});

test("a cut source ending in prose or Markdown still repairs", () => {
  assert.equal(repair(`go ${PAREN_BAD}?id=1 ok`, idx(`[x](${PAREN_SRC})`))[0], `go ${PAREN_SRC} ok`);
  const wiki = "https://en.wikipedia.org/wiki/2025/11/19/Foo_(bar)";
  assert.equal(repair(wiki.replace("2025/11/19", "2025-11-19"), idx(`see ${wiki}.`))[0], wiki);
});

test("a continuation over the limit is never spliced", () => {
  const base = "https://example.org/2025/11/19/a(1)?q=" + "a".repeat(300);
  const [, events] = repair(base.replace("2025/11/19", "2025-11-19") + "2", idx(`see ${base}1`));
  assert.equal(events[0].kind, "truncated");
});

test("a long continuation differing after a closer is never spliced", () => {
  for (const sep of [".", ")", "?"]) {
    const base = "https://example.org/2025/11/19/a(1)" + "a".repeat(255);
    const [, events] = repair(base.replace("2025/11/19", "2025-11-19") + `${sep}2`, idx(`see ${base}${sep}1`));
    assert.equal(events[0].kind, "truncated", sep);
  }
});

test("query brackets are cut the same way as parentheses", () => {
  const src = "https://example.org/2025/11/19/search?filter[id]=1";
  const bad = src.replace("2025/11/19", "2025-11-19");
  const [out, events] = repair(bad.slice(0, -1) + "2", idx(`see ${src}`));
  assert.equal(out, bad.slice(0, -1) + "2");
  assert.equal(events[0].kind, "truncated");
  assert.equal(repair(`[x](${bad})`, idx(JSON.stringify({ url: src })))[0], `[x](${src})`);
});

test("the continuation limit counts code points like Python", () => {
  const base = "https://example.org/2025/11/19/a(1)" + "😀".repeat(200);
  const [out] = repair(base.replace("2025/11/19", "2025-11-19"), idx(`see ${base}`));
  assert.equal(out, base);
});

test("a cut right after trailing punctuation is not spliced", () => {
  const src = "https://example.org/2025/11/19/s?q=(foo.)&n=1";
  const bad = src.replace("2025/11/19", "2025-11-19");
  const [out, events] = repair(bad.slice(0, -1) + "2", idx(`see ${src}`));
  assert.equal(out, bad.slice(0, -1) + "2");
  assert.equal(events[0].kind, "truncated");
  assert.equal(repair(`go ${bad} ok`, idx(`see ${src}`))[0], `go ${src} ok`);
});

test("Markdown emphasis around a cut URL still repairs", () => {
  assert.equal(repair(`**${PAREN_BAD}?id=1**`, idx(`see ${PAREN_SRC}`))[0], `**${PAREN_SRC}**`);
});

test("glued text repairs when the source was also seen whole", () => {
  const src = `{"u": "${GOOD}"} 另见${GOOD}中文`;
  assert.equal(repair(`链接${BAD}说明`, idx(src))[0], `链接${GOOD}说明`);
});

test("a source cut at its own paren is not seen whole", () => {
  const [out, events] = repair("https://example.org/2025-11-19/a(1中文", idx(`see ${PAREN_SRC}`));
  assert.equal(out, "https://example.org/2025-11-19/a(1中文");
  assert.equal(events[0].kind, "truncated");
});

test("addUrls without context never splices at an ideograph", () => {
  const index = new SourceIndex();
  index.addUrls(extract("see https://example.org/2025/11/19/新闻"));
  const reply = "go https://example.org/2025-11-19/修订版";
  const [out, events] = repair(reply, index);
  assert.equal(out, reply);
  assert.equal(events[0].kind, "truncated");
});
