import { appendFileSync } from "node:fs";
import { type RepairEvent, SourceIndex } from "./matcher.ts";

export function disabled(): boolean {
  return /^(1|true|yes|on)$/i.test(process.env.URL_DATE_SLASH_RESTORE_DISABLE ?? "");
}

/** Append one JSON line per decision to $URL_DATE_SLASH_RESTORE_LOG, if set. */
export function log(events: RepairEvent[], fields: Record<string, unknown>): void {
  const path = process.env.URL_DATE_SLASH_RESTORE_LOG;
  if (!path || events.length === 0) return;
  const ts = new Date().toISOString().slice(0, 19);
  try {
    appendFileSync(path, events.map((e) => JSON.stringify({ ts, ...fields, ...e }) + "\n").join(""));
  } catch {
    // logging must never break the host
  }
}

/** Roles whose messages are sources, and whether they are trusted. Same as the
 * Python package, plus pi's `toolResult`. Any other role (assistant, model,
 * summaries, unknown) is not a source. */
export const SOURCE_ROLES: Record<string, boolean> = {
  system: true,
  developer: true,
  tool: true,
  toolResult: true,
  function: true,
  user: false,
};

export function isSourceRole(role: unknown): role is string {
  return typeof role === "string" && Object.hasOwn(SOURCE_ROLES, role);
}

/** Index request messages by role (see SOURCE_ROLES). */
export function indexMessages(
  messages: Iterable<unknown>,
  roleOf: (m: any) => unknown = (m) => m?.role,
  index = new SourceIndex(),
): SourceIndex {
  for (const m of messages) {
    const role = roleOf(m);
    if (!m || !isSourceRole(role)) continue;
    index.addValue(m, SOURCE_ROLES[role]);
  }
  return index;
}

/** Copy `fixed`'s own fields onto `target` in place. Uses defineProperty so a
 * "__proto__" key stays a plain field instead of changing the prototype. */
export function assignOwn(target: object, fixed: object): void {
  for (const k of Object.keys(fixed)) {
    Object.defineProperty(target, k, {
      value: (fixed as Record<string, unknown>)[k],
      enumerable: true,
      writable: true,
      configurable: true,
    });
  }
}

export function sessionKey(id: unknown): string {
  return id === undefined || id === null ? "" : String(id);
}

/** Keep at most `max` entries, dropping the least recently set. */
export class BoundedMap<V> {
  private readonly map = new Map<string, V>();
  private readonly max: number;
  constructor(max = 64) {
    this.max = max;
  }
  get(id: string): V | undefined {
    return this.map.get(id);
  }
  set(id: string, value: V): void {
    this.map.delete(id);
    this.map.set(id, value);
    while (this.map.size > this.max) this.map.delete(this.map.keys().next().value!);
  }
}
