/**
 * TypeScript port of url_date_slash_restore/matcher.py (same rules, same tests).
 *
 * A URL in the reply that is not an exact source URL, but matches exactly one
 * source URL once "/" and "-" are treated as the same character, is replaced
 * by that source URL, provided the host is the same and at least one swapped
 * separator sits inside a date. Zero or several matches, or no date involved:
 * the reply is left as written.
 *
 * Sources are trusted (tool results, system prompts) or untrusted (text the
 * user typed). A user's spelling, as the only candidate or as the URL being
 * written, is only ever overridden in the direction models break links: a
 * "-" in the output back to a "/".
 */

// A URL ends at whitespace, quotes, angle brackets, closing brackets, a
// backslash (JSON escapes in tool results), or CJK punctuation/ideographs.
const CJK_STOP =
  "\u2018\u2019\u201c\u201d\u2014\u2026" +
  "\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef";
const URL_SRC = "https?://[^\\s<>\"'`)\\]}\\\\" + CJK_STOP + "]+";
const TRAIL = ".,;:!?";
const DATE_RE =
  /(?<!\d)(?:(?:19|20)\d{2}[/-]\d{1,2}(?:[/-]\d{1,2})?|\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2})(?!\d)/g;

export type RepairEvent =
  | { kind: "repaired"; from: string; to: string; source: "user" | "trusted" }
  | { kind: "ambiguous"; url: string; candidates: string[] }
  | { kind: "not_date"; url: string; candidate: string }
  | { kind: "wrong_direction"; url: string; candidate: string }
  | { kind: "truncated"; url: string; candidate: string };

function urlRe(): RegExp {
  return new RegExp(URL_SRC, "g");
}

function strip(u: string): string {
  let end = u.length;
  while (end > 0 && TRAIL.includes(u[end - 1])) end--;
  return u.slice(0, end);
}

// A match can stop while the URL goes on: at a ")", "]" or "}" closing a
// bracket opened inside the URL, or at a raw ideograph in an IRI path. Such a match is repaired only
// when its source was cut the same way and went on with the same text.
const IDEOGRAPH = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;
const CONT_SRC =
  "[^\\s<>\"'`\\\\" +
  "\u2018\u2019\u201c\u201d\u2014\u2026\u3000-\u303f\uff00-\uffef]*";
const CONT_MAX = 256;
const CONT_SCAN = 4096; // never scan further than this for one continuation
// Dropped from the end of a continuation before comparing: sentence punctuation,
// closing brackets, and Markdown emphasis around a link (**url**, ~~url~~).
const CLOSERS = ")]}>*~" + TRAIL;

function count(s: string, ch: string): number {
  let n = 0;
  for (const c of s) if (c === ch) n++;
  return n;
}

const OPENER: Record<string, string> = { ")": "(", "]": "[", "}": "{" };

export function cutInside(u: string, text: string, end: number): boolean {
  const nxt = text.slice(end, end + 1);
  if (Object.hasOwn(OPENER, nxt)) return count(u, OPENER[nxt]) > count(u, nxt);
  return nxt !== "" && IDEOGRAPH.test(nxt);
}

/** What follows a cut match, without the punctuation or closing brackets that
 * may end it in prose or Markdown. Longer than CONT_MAX: kept one char over the
 * limit, so it never compares equal and the match is left alone. */
export function continuation(text: string, end: number): string {
  // "u": the bound counts code points, like Python's endpos slice.
  const re = new RegExp(CONT_SRC.slice(0, -1) + `{0,${CONT_SCAN}}`, "uy");
  re.lastIndex = end;
  const m = re.exec(text);
  const run = m ? m[0] : "";
  // Code points, not UTF-16 units, so the limits count like Python's len().
  const c = [...run].slice(0, CONT_SCAN);
  let e = c.length;
  if (e < CONT_SCAN) while (e > 0 && CLOSERS.includes(c[e - 1])) e--;
  return c.slice(0, Math.min(e, CONT_MAX + 1)).join("");
}

function sameContinuation(replyCont: string, sourceConts: Set<string>): boolean {
  return [...replyCont].length <= CONT_MAX && sourceConts.has(replyCont);
}

export function key(u: string): string {
  return u.replace(/[/-]/g, "\0");
}

export function extract(text: string): string[] {
  if (!text) return [];
  const t = text.replaceAll("\\/", "/"); // some tools return JSON-escaped slashes
  return Array.from(t.matchAll(urlRe()), (m) => strip(m[0]));
}

export class SourceIndex {
  readonly exact = new Set<string>();
  readonly trusted = new Set<string>();
  readonly byKey = new Map<string, Set<string>>();
  /** Source URL -> what followed it where the match stopped inside the URL. */
  readonly continuations = new Map<string, Set<string>>();
  /** Source URLs also seen whole (not cut inside at all): text glued onto
   * such a URL in a reply is still taken as text, not as more URL. */
  readonly seenWhole = new Set<string>();

  readonly maxUrls: number;

  constructor(maxUrls = 20000) {
    this.maxUrls = maxUrls;
  }

  /** Add already-extracted URLs; returns how many were new. A URL seen first
   * from the user and later from a trusted source is upgraded to trusted. */
  addUrls(urls: Iterable<string>, trusted = true): number {
    let n = 0;
    for (const u of urls) {
      if (this.exact.has(u)) {
        if (trusted) this.trusted.add(u);
        continue;
      }
      if (this.exact.size >= this.maxUrls) continue;
      this.exact.add(u);
      if (trusted) this.trusted.add(u);
      const k = key(u);
      let set = this.byKey.get(k);
      if (!set) this.byKey.set(k, (set = new Set()));
      set.add(u);
      n++;
    }
    return n;
  }

  addText(text: string, trusted = true): number {
    if (!text) return 0;
    const t = text.replaceAll("\\/", "/");
    let n = 0;
    for (const m of t.matchAll(urlRe())) {
      const raw = m[0];
      const u = strip(raw);
      n += this.addUrls([u], trusted);
      const end = m.index! + raw.length;
      const cut = cutInside(raw, t, end);
      if (this.exact.has(u) && !cut) this.seenWhole.add(u);
      if (this.exact.has(u) && cut) {
        let conts = this.continuations.get(u);
        if (!conts) this.continuations.set(u, (conts = new Set()));
        // From the end of u: trailing ".,;:!?" stripped off u belong to the rest.
        if (conts.size < 16) conts.add(continuation(t, m.index! + u.length));
      }
    }
    return n;
  }

  /** Add every string found anywhere inside a JSON-shaped value. */
  addValue(value: unknown, trusted = true, depth = 0): number {
    if (typeof value === "string") return value.includes("http") ? this.addText(value, trusted) : 0;
    if (depth >= 32 || value === null || typeof value !== "object" || ArrayBuffer.isView(value)) return 0;
    let n = 0;
    for (const v of Array.isArray(value) ? value : Object.values(value)) n += this.addValue(v, trusted, depth + 1);
    return n;
  }
}

function authority(u: string): string {
  const rest = u.includes("://") ? u.slice(u.indexOf("://") + 3) : u;
  return rest.split(/[/?#]/, 1)[0];
}

/** True when the reply URL is the source URL with date separators swapped. */
export function dateSlip(replyUrl: string, sourceUrl: string): boolean {
  if (replyUrl.length !== sourceUrl.length || authority(replyUrl) !== authority(sourceUrl)) return false;
  const changed: number[] = [];
  for (let i = 0; i < replyUrl.length; i++) if (replyUrl[i] !== sourceUrl[i]) changed.push(i);
  const spans = Array.from(sourceUrl.matchAll(DATE_RE), (m) => [m.index!, m.index! + m[0].length]);
  return changed.some((i) => spans.some(([s, e]) => s <= i && i < e));
}

/** True when every differing character is a reply "-" where the source has "/". */
export function restoresSlashes(replyUrl: string, sourceUrl: string): boolean {
  if (replyUrl.length !== sourceUrl.length) return false;
  for (let i = 0; i < replyUrl.length; i++) {
    const a = replyUrl[i];
    const b = sourceUrl[i];
    if (a !== b && !(a === "-" && b === "/")) return false;
  }
  return true;
}

export function repair(text: string, index: SourceIndex): [string, RepairEvent[]] {
  const events: RepairEvent[] = [];
  if (!text || index.exact.size === 0) return [text, events];
  const out = text.replace(urlRe(), (raw: string, offset: number) => {
    const u = strip(raw);
    const tail = raw.slice(u.length);
    if (index.trusted.has(u)) return raw;
    const cands = index.byKey.get(key(u));
    if (!cands) return raw;
    let pool = [...cands].filter((c) => index.trusted.has(c));
    const userOnly = pool.length === 0;
    const typed = cands.has(u); // not trusted (checked above), so the user typed exactly this
    if (userOnly) {
      if (typed) return raw;
      pool = [...cands];
    }
    if (pool.length > 1) {
      events.push({ kind: "ambiguous", url: u, candidates: pool.sort() });
      return raw;
    }
    const src = pool[0];
    if (!dateSlip(u, src)) {
      events.push({ kind: "not_date", url: u, candidate: src });
      return raw;
    }
    if ((userOnly || typed) && !restoresSlashes(u, src)) {
      events.push({ kind: "wrong_direction", url: u, candidate: src });
      return raw;
    }
    const end = offset + raw.length;
    if (cutInside(raw, text, end)) {
      const conts = index.continuations.get(src);
      // A ")" of the URL's own: the source must have gone on the same way. An
      // ideograph: text glued onto the link if the source was seen whole,
      // otherwise the source's ideographs must match too. A URL indexed through
      // addUrls has no context, so it is never seen whole.
      const bracket = Object.hasOwn(OPENER, text[end] ?? "");
      if ((bracket || !index.seenWhole.has(src)) && !sameContinuation(continuation(text, offset + u.length), conts ?? new Set())) {
        events.push({ kind: "truncated", url: u, candidate: src });
        return raw;
      }
    }
    events.push({ kind: "repaired", from: u, to: src, source: userOnly ? "user" : "trusted" });
    return src + tail;
  });
  return [out, events];
}

/** Repair every string inside a JSON-shaped value (tool-call arguments).
 * Keys are left alone. The input is never mutated: a container is copied only
 * when something inside it changed, so an unchanged value comes back as the
 * very same object. */
export function repairValue<T>(value: T, index: SourceIndex, depth = 0): [T, RepairEvent[]] {
  if (typeof value === "string") {
    if (!value.includes("http")) return [value, []];
    const [fixed, events] = repair(value, index);
    return [(fixed === value ? value : fixed) as T, events];
  }
  if (depth >= 32 || value === null || typeof value !== "object" || ArrayBuffer.isView(value)) return [value, []];
  const events: RepairEvent[] = [];
  let changed = false;
  if (Array.isArray(value)) {
    const items = value.map((v) => {
      const [nv, ev] = repairValue(v, index, depth + 1);
      events.push(...ev);
      if (nv !== v) changed = true;
      return nv;
    });
    return [(changed ? items : value) as T, events];
  }
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    const [nv, ev] = repairValue(v, index, depth + 1);
    events.push(...ev);
    if (nv !== v) changed = true;
    // defineProperty, not assignment: a "__proto__" key from JSON.parse must stay an own property
    Object.defineProperty(out, k, { value: nv, enumerable: true, writable: true, configurable: true });
  }
  return [(changed ? out : value) as T, events];
}
