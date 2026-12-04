// What each model request carries, set before Pi sends it (scripts/agent_run_real.py --agent pi):
//
//   - Image retention, on Pi's `context` event, in batches as upstream's Codex driver prunes (codex_driver.py
//     maybe_prune/prune_images), so that most requests repeat the previous request's prefix: the session is never
//     changed, and every request is built from all of it, but images are replaced only up to a cutoff. The cutoff
//     moves only when PRUNE_AFTER (--prune-images, 20) new images have come since it last moved; it then replaces
//     every image except the newest KEEP (--prune-keep, 4) and the newest KEEP_MONITOR (1) of files named monitor*,
//     at that moment, by a line naming the file, `[image removed from the history: PATH]`, which the agent can read
//     again. Between two moves the requests change only at their end. Images are counted in the order they appear
//     (the session only grows: auto-compaction is off), across tool results (Pi's read of a PNG) and the driver's
//     messages (pi_reports.js). A read's file is the path its tool call named; a driver message's files are its
//     details.ora_async_pi.images, and so are the images pi_views.js attached to a bash result (--attach-views); a
//     user message's are its `[views] [...]` lines, in order. PRUNE_AFTER 0: never.
//   - The request shape of the provider profile that Pi's models.json cannot hold: temperature (ORA_PI_TEMPERATURE),
//     set on the payload on `before_provider_request`.
//   - One record per request, sent to the driver as an extension UI notification (`ora-async-pi:request {...}`) on
//     Pi's RPC stdout: images kept and removed, the cutoff's move if this request made one (`prune`), the request's
//     messages and its payload's bytes.

import { basename } from "node:path";

export const NOTE = "ora-async-pi:request";
const REPORT = "ora-async-pi.report";
const env = (name, fallback) => {
  const v = process.env[name];
  return v === undefined || v === "" ? fallback : Number(v);
};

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

/** The slots kept by the newest-first budgets: `keep` images, and `keepMonitor` monitor images. */
export function newestKept(slots, keep, keepMonitor) {
  const budget = { other: keep, monitor: keepMonitor };
  const kept = new Set();
  for (let n = slots.length - 1; n >= 0; n--) {
    const kind = slots[n].monitor ? "monitor" : "other";
    if (budget[kind] > 0) {
      budget[kind] -= 1;
      kept.add(n);
    }
  }
  return kept;
}

/** The batch retention's state across requests: the images replaced at the last move of the cutoff. */
export class Retention {
  constructor(pruneAfter = env("ORA_PI_PRUNE_AFTER", 20), keep = env("ORA_PI_KEEP_IMAGES", 4),
    keepMonitor = env("ORA_PI_KEEP_MONITOR_IMAGES", 1)) {
    this.pruneAfter = pruneAfter;
    this.keep = keep;
    this.keepMonitor = keepMonitor;
    this.cutoff = 0;              // the number of images when the cutoff last moved
    this.removed = new Set();     // the ordinals replaced since then
    this.prunes = 0;
  }

  apply(messages) {
    const slots = imageSlots(messages);
    if (slots.length < this.cutoff) {             // not this session's continuation: start over
      this.cutoff = 0;
      this.removed = new Set();
    }
    let prune = null;
    if (this.pruneAfter > 0 && slots.length - this.cutoff >= this.pruneAfter) {
      const kept = newestKept(slots, this.keep, this.keepMonitor);
      const before = this.removed.size;
      this.removed = new Set(slots.map((_, n) => n).filter((n) => !kept.has(n)));
      this.cutoff = slots.length;
      this.prunes += 1;
      prune = { n: this.prunes, images: slots.length, removed: this.removed.size,
        newly_removed: this.removed.size - before, kept: kept.size };
    }
    const out = messages.slice();
    const copied = new Set();
    for (const n of this.removed) {
      const s = slots[n];
      if (!s) continue;
      if (!copied.has(s.i)) {
        out[s.i] = { ...out[s.i], content: out[s.i].content.slice() };
        copied.add(s.i);
      }
      out[s.i].content[s.j] = { type: "text",
        text: s.path ? `[image removed from the history: ${s.path}]` : "[image removed from the history]" };
    }
    const removed = [...this.removed].filter((n) => n < slots.length).length;
    return { messages: out, kept: slots.length - removed, removed, prune };
  }
}

export default function (pi) {
  const retention = new Retention();
  const TEMPERATURE = process.env.ORA_PI_TEMPERATURE;
  let last = null;
  let prune = null;               // the cutoff's last move, until a request that carries it is sent
  let seq = 0;
  pi.on("context", (event) => {
    const r = retention.apply(event.messages);
    prune = r.prune ?? prune;
    last = { images_kept: r.kept, images_removed: r.removed, messages: r.messages.length };
    return { messages: r.messages };
  });
  pi.on("before_provider_request", (event, ctx) => {
    let payload = event.payload;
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
    const record = { seq, ...(last ?? {}), ...(prune ? { prune } : {}), bytes, wall: Date.now() / 1000 };
    last = null;
    prune = null;
    try {
      ctx.ui.notify(`${NOTE} ${JSON.stringify(record)}`, "info");
    } catch {
      // no UI: no record
    }
    return payload;
  });
}
