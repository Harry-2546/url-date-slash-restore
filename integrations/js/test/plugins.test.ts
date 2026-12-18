import assert from "node:assert/strict";
import { test } from "node:test";
import opencode, { indexV1 } from "../src/opencode.ts";
import pi from "../src/pi.ts";
import { repair } from "../src/matcher.ts";

const GOOD = "https://example.org/news/2025/11/19/48217";
const BAD = "https://example.org/news/2025-11-19/48217";

function fakePi() {
  const handlers: Record<string, Function> = {};
  pi({ on: (name: string, fn: Function) => (handlers[name] = fn) });
  return handlers;
}

test("pi: repairs message text and tool-call blocks, and tool input", async () => {
  const h = fakePi();
  await h.context_with_system({
    messages: [
      { role: "system", content: "", sections: { preamble: "You are a coding agent." } },
      { role: "user", content: "read the article" },
      { role: "assistant", content: [{ type: "toolCall", id: "c1", name: "search", arguments: { q: "x" } }] },
      { role: "toolResult", toolCallId: "c1", content: [{ type: "text", text: `{"url":"${GOOD}"}` }] },
    ],
  });
  const message = {
    role: "assistant",
    content: [
      { type: "text", text: `Reading ${BAD} now.` },
      { type: "toolCall", id: "c2", name: "fetch", arguments: { url: BAD } },
    ],
  };
  const res = await h.message_end({ message });
  assert.equal(res.message.content[0].text, `Reading ${GOOD} now.`);
  assert.deepEqual(res.message.content[1].arguments, { url: GOOD });
  assert.equal(message.content[0].text, `Reading ${BAD} now.`, "original message not mutated");

  const input = { command: `curl ${BAD}`, timeout: 10 };
  await h.tool_call({ toolName: "bash", input });
  assert.deepEqual(input, { command: `curl ${GOOD}`, timeout: 10 });
});

test("pi: assistant text is never a source, user text only restores slashes", async () => {
  const h = fakePi();
  await h.context_with_system({
    messages: [
      { role: "user", content: [{ type: "text", text: `note ${GOOD}` }] },
      { role: "assistant", content: [{ type: "text", text: `old ${BAD}` }] },
    ],
  });
  const res = await h.message_end({ message: { role: "assistant", content: [{ type: "text", text: BAD }] } });
  assert.equal(res.message.content[0].text, GOOD);
  assert.equal(await h.message_end({ message: { role: "user", content: BAD } }), undefined);
});

test("opencode v1: sources from system + tool output, repairs text and args", async () => {
  const hooks: any = await opencode.server();
  await hooks["experimental.chat.system.transform"]({ sessionID: "s1" }, { system: ["Be brief."] });
  await hooks["experimental.chat.messages.transform"]({}, {
    messages: [
      { info: { role: "user", sessionID: "s1" }, parts: [{ type: "text", text: "find the nvidia article" }] },
      {
        info: { role: "assistant", sessionID: "s1" },
        parts: [
          { type: "text", text: `maybe ${BAD}` },
          { type: "tool", tool: "websearch", state: { status: "completed", input: { q: BAD }, output: `1. ${GOOD}` } },
        ],
      },
    ],
  });
  const out = { text: `Here: ${BAD}` };
  await hooks["experimental.text.complete"]({ sessionID: "s1", messageID: "m", partID: "p" }, out);
  assert.equal(out.text, `Here: ${GOOD}`);
  const tool = { args: { url: BAD, format: "markdown" } };
  const argsObject = tool.args;
  await hooks["tool.execute.before"]({ tool: "webfetch", sessionID: "s1", callID: "c" }, tool);
  assert.deepEqual(tool.args, { url: GOOD, format: "markdown" });
  assert.equal(tool.args, argsObject, "OpenCode keeps a reference to the original args object");
});

test("opencode v1: assistant tool input is not a source", () => {
  const index = indexV1([
    { info: { role: "assistant" }, parts: [{ type: "tool", state: { input: { url: BAD }, output: "nothing" } }] },
  ]);
  assert.equal(index.exact.size, 0);
});

test("opencode v2: context hook indexes, execute.before repairs input", async () => {
  const hooks: Record<string, Function> = {};
  const ctx = {
    session: { hook: async (name: string, fn: Function) => (hooks["session." + name] = fn) },
    tool: { hook: async (name: string, fn: Function) => (hooks["tool." + name] = fn) },
  };
  await opencode.setup(ctx);
  hooks["session.context"]({
    sessionID: "s2",
    system: [{ type: "text", text: "You are OpenCode." }],
    messages: [
      { role: "user", content: [{ type: "text", text: "read it" }] },
      { role: "tool", content: [{ type: "tool-result", toolCallId: "c", result: { url: GOOD } }] },
    ],
  });
  const event: any = { tool: "webfetch", sessionID: "s2", input: { url: BAD } };
  hooks["tool.execute.before"](event);
  assert.deepEqual(event.input, { url: GOOD });
  const other: any = { tool: "webfetch", sessionID: "unknown", input: { url: BAD } };
  hooks["tool.execute.before"](other);
  assert.deepEqual(other.input, { url: BAD });
});

test("disable switch", async () => {
  process.env.URL_DATE_SLASH_RESTORE_DISABLE = "1";
  try {
    const hooks: any = await opencode.server();
    await hooks["experimental.chat.messages.transform"]({}, { messages: [{ info: { role: "system" }, parts: [{ type: "text", text: GOOD }] }] });
    const out = { text: BAD };
    await hooks["experimental.text.complete"]({ sessionID: "" }, out);
    assert.equal(out.text, BAD);
  } finally {
    delete process.env.URL_DATE_SLASH_RESTORE_DISABLE;
  }
  assert.ok(repair(BAD, new (await import("../src/matcher.ts")).SourceIndex())[0] === BAD);
});

test("unknown and model roles are not sources", async () => {
  const h = fakePi();
  await h.context_with_system({
    messages: [
      { role: "custom", content: GOOD },
      { role: "model", content: GOOD },
      { content: GOOD },
    ],
  });
  assert.equal(await h.message_end({ message: { role: "assistant", content: [{ type: "text", text: BAD }] } }), undefined);
  const index = indexV1([{ info: { role: "summary" }, parts: [{ type: "text", text: GOOD }] }]);
  assert.equal(index.exact.size, 0);
});

test("in-place patch keeps a __proto__ key as a plain field", async () => {
  const h = fakePi();
  await h.context_with_system({ messages: [{ role: "toolResult", content: [{ type: "text", text: GOOD }] }] });
  const input = JSON.parse(`{"__proto__": "${BAD}", "cmd": "curl ${BAD}"}`);
  await h.tool_call({ toolName: "bash", input });
  assert.equal(input.cmd, `curl ${GOOD}`);
  assert.equal(Object.getPrototypeOf(input), Object.prototype);
  assert.equal(Object.getOwnPropertyDescriptor(input, "__proto__")!.value, GOOD);
});
