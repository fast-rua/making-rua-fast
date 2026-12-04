// What each model request carries, set before Pi sends it (scripts/agent_run_real.py --agent pi):
//
//   - Image retention, on Pi's `context` event (every request, from the whole session, which is never changed): the
//     newest KEEP images (4) and the newest KEEP_MONITOR images (1) of files named monitor* are kept, across tool
//     results (Pi's read of a PNG) and the driver's messages (pi_reports.js); every older image is replaced by a
//     line naming its file, `[image removed from the history: PATH]`, which the agent can read again. The same rule
//     as upstream's Codex driver (codex_driver.prune_images), applied per request with no restart. A read's file is
//     the path its tool call named; a driver message's files are its details.ora_async_pi.images; a user message's
//     are its `[views] [...]` lines, in order.
//   - The request shape of the provider profile that Pi's models.json cannot hold: temperature (ORA_PI_TEMPERATURE),
//     set on the payload on `before_provider_request`.
//   - One record per request, sent to the driver as an extension UI notification (`ora-async-pi:request {...}`) on
//     Pi's RPC stdout: images kept and removed, the request's messages and its payload's bytes.
//
// Auto-compaction is off in Pi's settings: the session is never rewritten.

import { basename } from "node:path";

export const NOTE = "ora-async-pi:request";
const REPORT = "ora-async-pi.report";
const KEEP = Number(process.env.ORA_PI_KEEP_IMAGES ?? 4);
const KEEP_MONITOR = Number(process.env.ORA_PI_KEEP_MONITOR_IMAGES ?? 1);
const TEMPERATURE = process.env.ORA_PI_TEMPERATURE;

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

/** The messages with all but the newest `keep` images (and `keepMonitor` monitor images) replaced by a note. */
export function retain(messages, keep = KEEP, keepMonitor = KEEP_MONITOR) {
  const callPath = new Map();
  for (const m of messages) {
    if (m?.role !== "assistant" || !Array.isArray(m.content)) continue;
    for (const c of m.content) {
      if (c?.type === "toolCall") callPath.set(c.id, typeof c.arguments?.path === "string" ? c.arguments.path : null);
    }
  }
  const budget = { other: keep, monitor: keepMonitor };
  let kept = 0;
  let removed = 0;
  const out = messages.slice();
  for (let i = out.length - 1; i >= 0; i--) {
    const m = out[i];
    if (!m || !Array.isArray(m.content) || !["user", "custom", "toolResult"].includes(m.role)) continue;
    const slots = [];
    m.content.forEach((c, j) => { if (c?.type === "image") slots.push(j); });
    if (slots.length === 0) continue;
    let paths;
    if (m.role === "toolResult") paths = slots.map(() => callPath.get(m.toolCallId) ?? null);
    else if (m.role === "custom" && m.customType === REPORT && Array.isArray(m.details?.ora_async_pi?.images))
      paths = m.details.ora_async_pi.images;
    else paths = viewsPaths(texts(m.content));
    let content = null;
    for (let n = slots.length - 1; n >= 0; n--) {
      const path = typeof paths[n] === "string" ? paths[n] : null;
      const kind = path && basename(path).startsWith("monitor") ? "monitor" : "other";
      if (budget[kind] > 0) {
        budget[kind] -= 1;
        kept += 1;
        continue;
      }
      content = content ?? m.content.slice();
      content[slots[n]] = { type: "text",
        text: path ? `[image removed from the history: ${path}]` : "[image removed from the history]" };
      removed += 1;
    }
    if (content) out[i] = { ...m, content };
  }
  return { messages: out, kept, removed };
}

export default function (pi) {
  let last = null;
  let seq = 0;
  pi.on("context", (event) => {
    const r = retain(event.messages);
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
