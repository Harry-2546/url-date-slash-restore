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
