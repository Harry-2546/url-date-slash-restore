/**
 * pi extension: puts back URLs whose date path the model rewrote.
 *
 * Sources are the messages pi sends to the model (`context_with_system`): the
 * system prompt and tool results are trusted, user messages are untrusted,
 * assistant messages are never sources. The finished assistant message is
 * repaired in `message_end` (text and tool-call arguments), and tool input is
 * repaired again in `tool_call` right before the tool runs.
 */
import { assignOwn, disabled, indexMessages, log } from "./common.ts";
import { type RepairEvent, SourceIndex, repair, repairValue } from "./matcher.ts";

type Block = { type: string; text?: string; arguments?: unknown; [k: string]: unknown };

/** Repair an assistant message's text and tool-call blocks. Returns the new
 * content array, or undefined when nothing changed. */
export function repairAssistantContent(content: unknown, index: SourceIndex, events: RepairEvent[]): Block[] | undefined {
  if (!Array.isArray(content)) return undefined;
  let changed = false;
  const out = content.map((block: Block) => {
    if (block?.type === "text" && typeof block.text === "string") {
      const [text, ev] = repair(block.text, index);
      events.push(...ev);
      if (text !== block.text) {
        changed = true;
        return { ...block, text };
      }
    } else if (block?.type === "toolCall" && block.arguments !== undefined) {
      const [args, ev] = repairValue(block.arguments, index);
      events.push(...ev);
      if (args !== block.arguments) {
        changed = true;
        return { ...block, arguments: args };
      }
    }
    return block;
  });
  return changed ? out : undefined;
}

export default function urlDateSlashRestore(pi: any): void {
  let index = new SourceIndex();

  pi.on("session_start", async () => {
    index = new SourceIndex();
  });

  pi.on("context_with_system", async (event: { messages: unknown[] }) => {
    index = indexMessages(event.messages ?? []);
    return undefined; // observe only; the request is sent unchanged
  });

  pi.on("message_end", async (event: { message: any }) => {
    const message = event.message;
    if (disabled() || message?.role !== "assistant") return undefined;
    const events: RepairEvent[] = [];
    const content = repairAssistantContent(message.content, index, events);
    log(events, { api: "pi", where: "message" });
    return content ? { message: { ...message, content } } : undefined;
  });

  pi.on("tool_call", async (event: { toolName: string; input: Record<string, unknown> }) => {
    if (disabled() || !event.input || typeof event.input !== "object") return undefined;
    const [fixed, events] = repairValue(event.input, index);
    log(events, { api: "pi", where: "tool_args", tool: event.toolName });
    if (fixed !== event.input) assignOwn(event.input, fixed); // pi runs the tool with the mutated input
    return undefined;
  });
}
