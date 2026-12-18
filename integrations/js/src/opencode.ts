/**
 * OpenCode plugin (also loads in Kilo Code): puts back URLs whose date path
 * the model rewrote.
 *
 * One default export serves both plugin APIs:
 * - OpenCode 1 / Kilo (`server()` hooks): sources come from
 *   `experimental.chat.system.transform` and `experimental.chat.messages.transform`;
 *   tool arguments are repaired in `tool.execute.before`, finished reply text
 *   in `experimental.text.complete`.
 * - OpenCode 2 (`setup()`): sources come from the `context` session hook and
 *   tool input is repaired in the `execute.before` tool hook. OpenCode 2 has no
 *   hook for finished reply text, so text in the chat is left alone there.
 */
import { BoundedMap, assignOwn, disabled, indexMessages, isSourceRole, log, SOURCE_ROLES, sessionKey } from "./common.ts";
import { SourceIndex, repair, repairValue } from "./matcher.ts";

const NO_SESSION = "";

/** OpenCode runs the tool with the object it passed to the hook, so copy the
 * repaired fields onto it instead of only reassigning the field. */
function patchInPlace<T>(target: T, fixed: T): T {
  if (fixed !== target && target && typeof target === "object" && !Array.isArray(target)) {
    assignOwn(target as object, fixed as object);
    return target;
  }
  return fixed;
}

/** Build the source index for one OpenCode 1 request. Tool output inside
 * assistant messages is trusted; assistant text and tool input are not sources;
 * other roles follow SOURCE_ROLES. */
export function indexV1(messages: { info?: any; parts?: any[] }[], system: string[] = []): SourceIndex {
  const index = new SourceIndex();
  for (const s of system) index.addText(s, true);
  for (const m of messages ?? []) {
    const role = m?.info?.role;
    if (role === "assistant") {
      for (const part of m.parts ?? []) {
        if (part?.type === "tool" && part.state && "output" in part.state) index.addValue(part.state.output, true);
      }
    } else if (m && isSourceRole(role)) {
      index.addValue(m.parts ?? [], SOURCE_ROLES[role]);
    }
  }
  return index;
}

function sessionOf(messages: { info?: any }[]): string {
  for (const m of messages ?? []) {
    const id = sessionKey(m?.info?.sessionID);
    if (id) return id;
  }
  return NO_SESSION;
}

function serverV1() {
  const indexes = new BoundedMap<SourceIndex>();
  const systems = new BoundedMap<string[]>();
  const lookup = (id: string) => indexes.get(id) ?? indexes.get(NO_SESSION) ?? new SourceIndex();
  return {
    "experimental.chat.system.transform": async (input: { sessionID?: string }, output: { system: string[] }) => {
      const id = sessionKey(input?.sessionID);
      systems.set(id, [...(output?.system ?? [])]);
      const index = indexes.get(id);
      if (index) for (const s of output?.system ?? []) index.addText(s, true);
    },
    "experimental.chat.messages.transform": async (_input: unknown, output: { messages: any[] }) => {
      const id = sessionOf(output?.messages);
      indexes.set(id, indexV1(output?.messages, systems.get(id) ?? systems.get(NO_SESSION)));
    },
    "experimental.text.complete": async (input: { sessionID: string }, output: { text: string }) => {
      if (disabled() || typeof output?.text !== "string") return;
      const [text, events] = repair(output.text, lookup(sessionKey(input?.sessionID)));
      log(events, { api: "opencode", where: "content" });
      output.text = text;
    },
    "tool.execute.before": async (input: { tool: string; sessionID: string }, output: { args: any }) => {
      if (disabled() || output?.args === undefined) return;
      const [args, events] = repairValue(output.args, lookup(sessionKey(input?.sessionID)));
      log(events, { api: "opencode", where: "tool_args", tool: input?.tool });
      output.args = patchInPlace(output.args, args);
    },
  };
}

const plugin = {
  id: "url-date-slash-restore",
  async setup(ctx: any) {
    const indexes = new BoundedMap<SourceIndex>();
    await ctx.session.hook("context", (event: any) => {
      const index = indexMessages(event.messages ?? []);
      index.addValue(event.system ?? [], true);
      indexes.set(sessionKey(event.sessionID), index);
    });
    await ctx.tool.hook("execute.before", (event: any) => {
      if (disabled() || event.input === undefined) return;
      const index = indexes.get(sessionKey(event.sessionID));
      if (!index) return;
      const [input, events] = repairValue(event.input, index);
      log(events, { api: "opencode", where: "tool_args", tool: event.tool });
      event.input = patchInPlace(event.input, input);
    });
  },
  async server() {
    return serverV1();
  },
};

export default plugin;
