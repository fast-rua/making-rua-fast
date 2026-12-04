// What each model request carries, set before Pi sends it (scripts/agent_run_real.py --agent pi; docs/SPEC.md 6.1):
//
//   - Context handling, on Pi's `context` event: our copy of ORA's Context vNext under its scheme context_vnext_keep
//     (ORA ad39f728e: ora-pi/src/context/vnext/ fold.ts, aging.ts, measure.ts, play.ts and pi_context_vnext.js's
//     adapter), the parts of it that scheme uses here, held to what ORA's code sent by tests/data/context_keep/. The
//     session is never changed; each request is made from all of it.
//
//     Exchange n is the n-th assistant message and what follows it up to the next one. Every request but the first
//     is a boundary of the fold, which may age older exchanges, once: when the Provider counted the previous request
//     at AGE_ABOVE_TOKENS (100,000, at most half the hard input limit) input tokens or more, and RECENT (6) more
//     exchanges have left the newest RECENT since the last aging, every exchange outside the newest RECENT ages,
//     unless that would not change the request, or would take less than MIN_SAVING (a tenth) off the engine's
//     estimate of it; the next boundary then asks again. An aged exchange keeps the model's messages as they were;
//     its tool results over STATUS_ABOVE (8,192) bytes become their status fields, a failed one's error and their
//     size (agedResult); its images become a line naming their file, `[image removed from the history: PATH]`. Until
//     then every image stays. The user's messages and operator reports are never changed; a custom message without
//     images is plain text; the images of any other kind of message are never sent (`[image not resent]`). A reply
//     the output limit cut off before any tool call goes without its reasoning, in every request.
//
//     The estimate (estimateTokens) is the request's text bytes over 3 (the bytes every request sends beside its
//     messages, its system prompt and tool definitions, counted from the second request on), plus max(184,
//     w * h / 784) tokens an image. The hard input limit is ORA_PI_CONTEXT_WINDOW - ORA_PI_MAX_TOKENS - 2048.
//     A request's file names: a read's file is the path its tool call named; a driver message's files are its
//     details.ora_async_pi.images, and so are the images pi_views.js attached to a bash result (--attach-views); a
//     user message's are its `[views] [...]` lines, in order (imageSlots).
//
//     Left out, as context_vnext_keep never reaches them here: retiring whole exchanges into receipts above 0.6 of the
//     hard limit and the guard above 0.9 (618,086 and 927,129 tokens with the 1,048,576-token window), observations,
//     the run history (/ora/history), robot tool actions, and the trimming rules other schemes set.
//   - The request shape of the provider profile that Pi's models.json cannot hold: temperature (ORA_PI_TEMPERATURE),
//     set on the payload on `before_provider_request`.
//   - One record per request, sent to the driver as an extension UI notification (`ora-async-pi:request {...}`) on
//     Pi's RPC stdout: images kept and removed, the request's messages and its payload's bytes, and `context`: the
//     boundary, the aging this request made if any (the exchanges aged, the estimate before and after), the
//     estimate, the Provider's last count. If the context handling fails, the request is Pi's own (the whole
//     session) and the record has `context.error`.

import { basename } from "node:path";

export const NOTE = "ora-async-pi:request";
export const SETTING = "vnext_keep";
const REPORT = "ora-async-pi.report";
const RECENT = 6;                           // recent_exchanges
const AGE_ABOVE_TOKENS = 100000;            // age.above_tokens
const AGE_ABOVE_RATIO = 0.5;                // age.above_ratio (of the hard input limit)
const MIN_SAVING = 0.1;                     // age.min_saving_ratio
const STATUS_ABOVE = 8192;                  // keep.outputs.older_status_above
const BYTES_PER_TOKEN = 3;
const RESERVE = 2048;                       // play.ts: what the hard input limit leaves besides the output
const OMITTED = "[image not resent]";
const AGED_KEYS = ["ok", "status", "exit_code", "actions_executed", "success", "observation_id", "views",
  "view_dimensions"];
const ERROR_LINE = /^([A-Za-z_][A-Za-z0-9_.]*): (.*)$/;
const ERROR_CHARS = 300;

const utf8 = (text) => Buffer.byteLength(text, "utf8");

function texts(content) {
  return (Array.isArray(content) ? content : [])
    .filter((c) => c?.type === "text" && typeof c.text === "string").map((c) => c.text).join("\n");
}

/** The files a message's `[views] [...]` lines name, in order. */
export function viewsPaths(text) {
  const out = [];
  for (const line of String(text ?? "").split("\n")) {
    const m = line.match(/^\s*\[views\] (\[.*\])\s*$/);
    if (!m) continue;
    try {
      const list = JSON.parse(m[1]);
      if (Array.isArray(list)) out.push(...list.map((x) => String(x)));
    } catch {
      // not a JSON list: names nothing
    }
  }
  return out;
}

/** Every image of the messages, in order: {i (message), j (content), path, monitor}. */
export function imageSlots(messages) {
  const callPath = new Map();
  for (const m of messages) {
    if (m?.role !== "assistant" || !Array.isArray(m.content)) continue;
    for (const c of m.content) {
      if (c?.type === "toolCall") callPath.set(c.id, typeof c.arguments?.path === "string" ? c.arguments.path : null);
    }
  }
  const slots = [];
  messages.forEach((m, i) => {
    if (!m || !Array.isArray(m.content) || !["user", "custom", "toolResult"].includes(m.role)) return;
    const js = [];
    m.content.forEach((c, j) => { if (c?.type === "image") js.push(j); });
    if (js.length === 0) return;
    let paths;
    const attached = m.role === "toolResult" && Array.isArray(m.details?.ora_async_pi?.images)
      ? m.details.ora_async_pi.images : null;
    if (attached) {                     // pi_views.js: the result's last images are the attached files, in order
      const first = js.length - attached.length;
      paths = js.map((_, n) => (n < first ? callPath.get(m.toolCallId) ?? null : attached[n - first]));
    } else if (m.role === "toolResult") paths = js.map(() => callPath.get(m.toolCallId) ?? null);
    else if (m.role === "custom" && m.customType === REPORT && Array.isArray(m.details?.ora_async_pi?.images))
      paths = m.details.ora_async_pi.images;
    else paths = viewsPaths(texts(m.content));
    js.forEach((j, n) => {
      const path = typeof paths[n] === "string" ? paths[n] : null;
      slots.push({ i, j, path, monitor: Boolean(path && basename(path).startsWith("monitor")) });
    });
  });
  return slots;
}

/** The line for an image no longer sent, naming its file. */
export function removedLine(path) {
  return path ? `[image removed from the history: ${path}]` : "[image removed from the history]";
}

// ------------------------------------------------------------------------------------------------ JSON as Python
// An aged result keeps fields of its text read as Python's json.loads reads it (NaN and Infinity, an int apart from
// a float with an integer value, which is kept as a PyFloat) and is written as json.dumps(sort_keys=True,
// separators=(",", ":"), ensure_ascii=False) writes it (ORA's pyutil.ts loadsPy and dumpsCompact).

class PyFloat {
  constructor(value) { this.value = value; }
}

const isMapping = (v) => typeof v === "object" && v !== null && !Array.isArray(v) && !(v instanceof PyFloat);
const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const NUMBER = /^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/;
const WORDS = [["true", true], ["false", false], ["null", null], ["NaN", NaN], ["Infinity", Infinity],
  ["-Infinity", -Infinity]];

export function loadsPy(text) {
  let i = 0;
  const fail = (why) => { throw new SyntaxError(`${why}: char ${i}`); };
  const skip = () => { while (i < text.length && " \t\n\r".includes(text[i])) i += 1; };
  const string = () => {
    let end = i + 1;
    while (end < text.length && text[end] !== '"') {
      if (text[end] === "\\") end += 1;
      else if (text.charCodeAt(end) < 0x20) fail("Invalid control character");
      end += 1;
    }
    if (end >= text.length) fail("Unterminated string");
    const raw = text.slice(i, end + 1);
    i = end + 1;
    try {
      return JSON.parse(raw);
    } catch {
      return fail("Invalid \\escape");
    }
  };
  const value = (depth) => {
    if (depth > 900) fail("maximum recursion depth exceeded");
    skip();
    if (i >= text.length) fail("Expecting value");
    const open = text[i];
    if (open === "{" || open === "[") {
      i += 1;
      const out = open === "{" ? {} : [];
      const close = open === "{" ? "}" : "]";
      skip();
      if (text[i] === close) {
        i += 1;
        return out;
      }
      for (;;) {
        if (open === "{") {
          skip();
          if (text[i] !== '"') fail("Expecting property name enclosed in double quotes");
          const key = string();
          skip();
          if (text[i] !== ":") fail("Expecting ':' delimiter");
          i += 1;
          Object.defineProperty(out, key, { value: value(depth + 1), enumerable: true, writable: true,
            configurable: true });
        } else out.push(value(depth + 1));
        skip();
        if (text[i] === ",") {
          i += 1;
          continue;
        }
        if (text[i] === close) {
          i += 1;
          return out;
        }
        fail("Expecting ',' delimiter");
      }
    }
    if (open === '"') return string();
    for (const [word, v] of WORDS) {
      if (text.startsWith(word, i)) {
        i += word.length;
        return v;
      }
    }
    const m = NUMBER.exec(text.slice(i, i + 512));
    if (!m) fail("Expecting value");
    i += m[0].length;
    if (/^-?(?:0|[1-9][0-9]*)$/.test(m[0])) {
      const n = Number(m[0]);
      return Number.isSafeInteger(n) ? (n === 0 ? 0 : n) : BigInt(m[0]);
    }
    const n = Number(m[0]);
    return Number.isFinite(n) && (Number.isInteger(n) || Object.is(n, -0)) ? new PyFloat(n) : n;
  };
  const out = value(0);
  skip();
  if (i !== text.length) fail("Extra data");
  return out;
}

/** Python's repr of a float. */
function floatRepr(x) {
  if (Number.isNaN(x)) return "NaN";
  if (!Number.isFinite(x)) return x > 0 ? "Infinity" : "-Infinity";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const sign = x < 0 ? "-" : "";
  const [mantissa, exp] = Math.abs(x).toExponential().split("e");     // the shortest digits, as Python's repr
  const digits = mantissa.replace(".", "");
  const point = Number(exp) + 1;
  if (point > -4 && point <= 16) {
    if (point <= 0) return `${sign}0.${"0".repeat(-point)}${digits}`;
    if (point >= digits.length) return `${sign}${digits}${"0".repeat(point - digits.length)}.0`;
    return `${sign}${digits.slice(0, point)}.${digits.slice(point)}`;
  }
  const e = point - 1;
  return `${sign}${digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits}e${e < 0 ? "-" : "+"}`
    + String(Math.abs(e)).padStart(2, "0");
}

const ESCAPES = { '"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f" };
const quote = (s) => `"${s.replace(/[\x00-\x1f"\\]/g, (c) => ESCAPES[c] ?? `\\u${c.charCodeAt(0).toString(16)
  .padStart(4, "0")}`)}"`;

function byCodePoints(a, b) {
  const x = Array.from(a, (c) => c.codePointAt(0));
  const y = Array.from(b, (c) => c.codePointAt(0));
  for (let k = 0; k < Math.min(x.length, y.length); k += 1) if (x[k] !== y[k]) return x[k] - y[k];
  return x.length - y.length;
}

export function dumpsPy(v) {
  if (v === null || v === undefined) return "null";
  if (v === true || v === false) return String(v);
  if (typeof v === "string") return quote(v);
  if (typeof v === "bigint") return v.toString();
  if (v instanceof PyFloat) return floatRepr(v.value);
  if (typeof v === "number") {
    if (Number.isInteger(v) && !Object.is(v, -0)) return Number.isSafeInteger(v) ? String(v) : BigInt(v).toString();
    return floatRepr(v);
  }
  if (Array.isArray(v)) return `[${v.map(dumpsPy).join(",")}]`;
  const keys = Object.keys(v).filter((k) => v[k] !== undefined).sort(byCodePoints);
  return `{${keys.map((k) => `${quote(k)}:${dumpsPy(v[k])}`).join(",")}}`;
}

// ------------------------------------------------------------------------------------------------ aging (aging.ts)
const chars = (text, n) => Array.from(text).slice(0, n).join("");

/** A failed result's error: its own `error`, or the last `Type: message` line of its output. */
function agedError(value) {
  const error = value.error;
  if (isMapping(error)) {
    const type = has(error, "type") ? error.type : error.code;
    const out = {};
    if (typeof type === "string") out.type = type;
    if (typeof error.message === "string") out.message = chars(error.message, ERROR_CHARS);
    return out;
  }
  if (typeof error === "string") return { message: chars(error, ERROR_CHARS) };
  if (value.ok !== false || typeof value.output !== "string") return null;
  const lines = value.output.split("\n").map((line) => line.trim()).filter(Boolean);
  for (let k = lines.length - 1; k >= 0; k -= 1) {
    const m = ERROR_LINE.exec(lines[k]);
    if (m) return { type: m[1], message: chars(m[2], ERROR_CHARS) };
  }
  return null;
}

/** An aged result's text: its status fields, a failed one's error, and its size. */
export function agedResult(text) {
  let value = null;
  try {
    value = loadsPy(text);
  } catch {
    // not JSON: its size only
  }
  const fields = {};
  if (isMapping(value)) {
    for (const key of AGED_KEYS) if (has(value, key)) fields[key] = value[key];
    const error = agedError(value);
    if (error !== null) fields.error = error;
  }
  return dumpsPy({ ...fields, result_bytes: utf8(text), externalized: true });
}

// ------------------------------------------------------------------------------------------------ the timeline
/** Width and height of an image's bytes: PNG's IHDR, JPEG's first frame header; null otherwise (core.ts). */
function imageSize(data) {
  if (data.length >= 24 && data.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
    return [data.readUInt32BE(16), data.readUInt32BE(20)];
  }
  if (data.length >= 4 && data[0] === 0xff && data[1] === 0xd8) {
    let at = 2;
    while (at + 1 < data.length) {
      if (data[at] !== 0xff) return null;
      const marker = data[at + 1];
      if (marker === 0xff) {
        at += 1;
        continue;
      }
      if (marker === 0xd9 || marker === 0xda) return null;
      if (marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
        at += 2;
        continue;
      }
      if (at + 3 >= data.length) return null;
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        return at + 8 < data.length ? [data.readUInt16BE(at + 7), data.readUInt16BE(at + 5)] : null;
      }
      at += 2 + data.readUInt16BE(at + 2);
    }
  }
  return null;
}

/** An image's tokens in the estimate: one per 28 x 28 pixels, at least 184. */
export function imageTokens(block) {
  const data = typeof block?.data === "string" ? block.data : "";
  const [w, h] = imageSize(Buffer.from(data.slice(0, 32), "base64")) ?? imageSize(Buffer.from(data, "base64"))
    ?? [0, 0];
  return Math.max(184, Math.ceil((w * h) / 784));
}

/** The input tokens the Provider counted for the request a reply answers (uncached, cache read and written). */
function providerTokens(usage) {
  const n = (v) => (typeof v === "number" && Number.isFinite(v) && v > 0 ? Math.round(v) : 0);
  const total = n(usage?.input) + n(usage?.cacheRead) + n(usage?.cacheWrite);
  return total > 0 ? total : null;
}

function partsOf(content, custom) {
  if (typeof content === "string") return custom || content ? [{ text: content }] : [];
  const parts = [];
  for (const b of Array.isArray(content) ? content : []) {
    if (b?.type === "text") parts.push({ text: String(b.text ?? "") });
    else if (b?.type === "image") parts.push({ image: b });
  }
  return parts;
}

/** What the engine reads of a Pi message. kind: assistant, result, image (a custom message with images: a tool
 * image), plain (any other custom message), other, or kept (the user's and the operator's: never changed). */
function viewOf(m) {
  if (m?.role === "assistant") {
    const blocks = Array.isArray(m.content) ? m.content : [];
    const thinking = blocks.filter((b) => b?.type === "thinking");
    const calls = blocks.filter((b) => b?.type === "toolCall")
      .map((b) => utf8(String(b.name ?? "")) + utf8(JSON.stringify(b.arguments ?? {})));
    return { kind: "assistant", m, parts: partsOf(blocks.filter((b) => b?.type === "text")),
      reasoning: thinking.length ? utf8(thinking.map((b) => String(b.thinking ?? "")).join("\n\n")) : null,
      calls, withheld: m.stopReason === "length" && calls.length === 0, tokens: providerTokens(m.usage) };
  }
  if (m?.role === "custom") {
    const parts = partsOf(m.content ?? [], true);
    const operator = m.customType === REPORT && m.details?.ora_async_pi?.source === "operator";
    return { kind: operator ? "kept" : parts.some((p) => p.image) ? "image" : "plain", m, parts };
  }
  const kind = m?.role === "toolResult" ? "result" : m?.role === "user" ? "kept" : "other";
  return { kind, m, parts: partsOf(m?.content, false) };
}

function withText(parts, text) {
  const out = [];
  let placed = false;
  for (const p of parts) {
    if (p.image) out.push(p);
    else if (!placed) {
      out.push({ text });
      placed = true;
    }
  }
  if (!placed) out.unshift({ text });
  return out;
}

/** A message other than the model's as a request carries it: {parts, changed}. older: its exchange has aged. */
function shown(v, older) {
  const key = older ? "older" : "recent";
  if (v[key]) return v[key];
  let parts = v.parts;
  let changed = false;
  if (v.kind !== "kept") {
    if (older && v.kind === "result") {
      const text = parts.filter((p) => !p.image).map((p) => p.text).join("");
      if (utf8(text) > STATUS_ABOVE) {
        const marker = agedResult(text);
        if (utf8(marker) < utf8(text)) {
          parts = withText(parts, marker);
          changed = true;
        }
      }
    }
    if (v.parts.some((p) => p.image) && (older || (v.kind !== "result" && v.kind !== "image"))) {
      parts = parts.map((p) => (p.image ? { text: OMITTED } : p));
      changed = true;
    }
  }
  v[key] = { parts, changed };
  return v[key];
}

/** The engine's estimate of the request the timeline `views` makes with the exchanges `older` aged. */
function estimate(views, exchangeOf, older, fixed) {
  let text = fixed;
  let images = 0;
  views.forEach((v, i) => {
    const parts = v.kind === "assistant" ? v.parts : shown(v, older.has(exchangeOf[i])).parts;
    for (const p of parts) {
      if (p.image) images += p.tokens ??= imageTokens(p.image);
      else text += p.bytes ??= utf8(p.text);
    }
    if (v.kind === "assistant") {
      if (v.reasoning !== null && !v.withheld) text += v.reasoning;
      for (const c of v.calls) text += c;
    }
  });
  return Math.ceil(text / BYTES_PER_TOKEN) + images;
}

/** Whether aging the exchanges `aged` leaves every message of the request as it was. */
function unchanged(views, exchangeOf, aged) {
  return views.every((v, i) => {
    if (v.kind === "assistant" || !aged.has(exchangeOf[i])) return true;
    const [a, b] = [shown(v, false).parts, shown(v, true).parts];
    return a === b || (a.length === b.length
      && a.every((p, k) => (p.image ? p.image === b[k].image : !b[k].image && p.text === b[k].text)));
  });
}

// ------------------------------------------------------------------------------------------------ the fold
export class ContextKeep {
  /** The model's context window and output limit (tokens); without them the aging threshold is AGE_ABOVE_TOKENS. */
  constructor({ contextWindow = null, maxTokens = null } = {}) {
    const hard = contextWindow && maxTokens !== null ? contextWindow - maxTokens - RESERVE : Infinity;
    this.ageAbove = Math.min(AGE_ABOVE_TOKENS, Math.floor(AGE_ABOVE_RATIO * hard));
    this.fixed = 0;                 // the bytes every request sends beside its messages; 0 until the first is sent
  }

  /** The bytes of a request's system prompt and tool definitions (fixedBytes), from the next request on. */
  setFixed(bytes) {
    if (Number.isInteger(bytes) && bytes >= 0) this.fixed = bytes;
  }

  /**
   * The fold over every boundary of the session (fold.ts fold, step): which exchanges have aged at the request being
   * made, and the aging this request made if any.
   */
  fold(views) {
    const exchangeOf = [];
    const replies = [];
    let n = 0;
    views.forEach((v, i) => {
      if (v.kind === "assistant") {
        n += 1;
        replies.push(i);
      }
      exchangeOf.push(n);
    });
    const older = new Set();
    let agedThrough = 0;
    let event = null;
    for (let b = 1; b <= replies.length + 1; b += 1) {      // boundary b: the request before reply b
      const end = b <= replies.length ? replies[b - 1] : views.length;
      const exchanges = b - 1;
      const target = Math.max(0, exchanges - RECENT);
      const reported = exchanges > 0 ? views[replies[exchanges - 1]].tokens : null;
      event = null;
      if (reported === null || reported < this.ageAbove || target - agedThrough < RECENT) continue;
      const timeline = views.slice(0, end);
      const aged = new Set();
      for (let x = 1; x <= target; x += 1) if (!older.has(x)) aged.add(x);
      const next = new Set([...older, ...aged]);
      const before = estimate(timeline, exchangeOf, older, this.fixed);
      const after = estimate(timeline, exchangeOf, next, this.fixed);
      if (unchanged(timeline, exchangeOf, aged) || before - after < MIN_SAVING * before) continue;
      for (const x of aged) older.add(x);
      agedThrough = target;
      event = { kind: "age", aged: [...aged], estimated_before: before, estimated_after: after };
    }
    return { older, agedThrough, event, exchangeOf, boundary: replies.length + 1, exchanges: replies.length,
      reported: replies.length ? views[replies[replies.length - 1]].tokens : null };
  }

  /** The request's messages for `messages` (the session as Pi's hook has it): {messages, record}. */
  project(messages) {
    const t0 = performance.now();
    const views = messages.map(viewOf);
    const f = this.fold(views);
    const paths = new Map();                       // message -> its images' files, in order
    for (const s of imageSlots(messages)) {
      if (!paths.has(s.i)) paths.set(s.i, []);
      paths.get(s.i).push(s.path);
    }
    let changed = 0;
    const out = views.map((v, i) => {
      const m = v.m;
      if (v.kind === "assistant") {
        if (v.reasoning === null || !v.withheld) return m;
        changed += 1;
        return { ...m, content: m.content.filter((b) => b?.type !== "thinking") };
      }
      const s = shown(v, f.older.has(f.exchangeOf[i]));
      if (!s.changed) return m;
      changed += 1;
      let content = s.parts.map((p) => (p.image ? p.image : { type: "text", text: p.text }));
      const named = paths.get(i);
      if (named && content.filter((b) => b.type === "text" && b.text === OMITTED).length === named.length
        && !content.some((b) => b.type === "image")) {
        let k = 0;
        content = content.map((b) => (b.type === "text" && b.text === OMITTED ? { type: "text",
          text: removedLine(named[k++]) } : b));
      }
      return { ...m, content };
    });
    const count = (list) => list.reduce((a, m) => a + (Array.isArray(m?.content)
      ? m.content.filter((c) => c?.type === "image").length : 0), 0);
    const kept = count(out);
    const ev = f.event;
    return { messages: out, record: { images_kept: kept, images_removed: count(messages) - kept,
      messages: out.length,
      context: { setting: SETTING, boundary: f.boundary, exchanges: f.exchanges, event: ev,
        aged_through: f.agedThrough, older: f.older.size, changed,
        estimated_tokens: estimate(views, f.exchangeOf, f.older, this.fixed),
        ...(f.reported === null ? {} : { provider_tokens: f.reported }),
        ms: Math.round((performance.now() - t0) * 10) / 10 } } };
  }
}

/**
 * The bytes a request's payload sends beside its messages: its system prompt (an OpenAI-style system or developer
 * message's text, or an Anthropic-style `system`) and its tool definitions (as JSON). Null for anything else.
 */
export function fixedBytes(payload) {
  if (payload === null || typeof payload !== "object") return null;
  const text = (content) => (typeof content === "string" ? content : Array.isArray(content)
    ? content.filter((c) => c?.type === "text").map((c) => String(c.text ?? "")).join("") : "");
  const first = Array.isArray(payload.messages) ? payload.messages[0] : null;
  const system = payload.system !== undefined ? text(payload.system)
    : (first?.role === "system" || first?.role === "developer" ? text(first.content) : "");
  return utf8(system) + utf8(JSON.stringify(payload.tools ?? []));
}

const envNumber = (name) => {
  const v = Number(process.env[name]);
  return process.env[name] && Number.isFinite(v) ? v : null;
};

export default function (pi) {
  const context = new ContextKeep({ contextWindow: envNumber("ORA_PI_CONTEXT_WINDOW"),
    maxTokens: envNumber("ORA_PI_MAX_TOKENS") });
  const TEMPERATURE = process.env.ORA_PI_TEMPERATURE;
  let last = null;
  let seq = 0;
  pi.on("context", (event) => {
    try {
      const r = context.project(event.messages);
      last = r.record;
      return { messages: r.messages };
    } catch (error) {
      // The session goes as it is (Pi's own fallback); the record says why.
      last = { messages: event.messages.length, context: { setting: SETTING, error: String(error?.message ?? error) } };
      return undefined;
    }
  });
  pi.on("before_provider_request", (event, ctx) => {
    let payload = event.payload;
    context.setFixed(fixedBytes(payload));           // known from the first request on, for the next one's estimate
    if (TEMPERATURE !== undefined && TEMPERATURE !== "" && payload && typeof payload === "object") {
      payload = { ...payload, temperature: Number(TEMPERATURE) };
    }
    seq += 1;
    let bytes = null;
    try {
      bytes = Buffer.byteLength(JSON.stringify(payload));
    } catch {
      // not serialisable: no size
    }
    const record = { seq, ...(last ?? {}), bytes, wall: Date.now() / 1000 };
    last = null;
    try {
      ctx.ui.notify(`${NOTE} ${JSON.stringify(record)}`, "info");
    } catch {
      // no UI: no record
    }
    return payload;
  });
}
