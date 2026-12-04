// The images a bash command showed, attached to that command's own result (scripts/agent_run_real.py --attach-views;
// docs/SPEC.md 3.1 and Phase 3e), so the model sees them without a `read` call per image.
//
// A program that showed images prints `[views] ["/path/a.png", ...]` as it exits (docs/MANUAL.md). On Pi's
// `tool_result` event, which runs after a tool has executed and before its result is written to the session, a bash
// result whose text has such lines (pi_context.js viewsPaths: every `[views]` line, in order; a path named twice
// counts once) gets, after its text:
//
//   - one text line, `[views attached: ...]`: how many images follow, and each listed path that was not attached and
//     why (outside the workspace and /tmp, not found, not a PNG or JPEG, larger than MAX_BYTES, more than MAX in
//     one result);
//   - each image, in the order listed, as Pi's `read` builds one: the file's bytes in base64 with the MIME type Pi's
//     own detection (detectSupportedImageMimeTypeFromFile, what `read` uses) names, PNG or JPEG only. Pi then puts
//     every tool result's images through the same processImage as `read` does (agent-session.js _afterToolCall,
//     normalizeToolResultImages), so a file attached here and the same file read with `read` reach the request as the
//     same bytes.
//
// The text is kept as it was, `[views]` line included. A path is attached only when it resolves, as pi_guard.js
// resolves a write (an @ prefix dropped, ~ the home directory, relative to the working directory, the symbolic links of
// its existing part followed), under one of ORA_PI_WRITE_ROOTS (default /workspace:/tmp). At most MAX
// (ORA_PI_ATTACH_VIEWS_MAX, 4) images per result, the first ones listed; the rest stay as paths, to open with `read`.
// A file larger than MAX_BYTES (20 MB, the cap the host applies to a pushed report's images, agent_run_real.py
// ActionEvents.IMAGE_MAX_BYTES) is not read: its size is checked first.
//
// The result's details get ora_async_pi.images, the attached files in order (pi_context.js counts and names a tool
// result's images from it, so they are retained or replaced like every other image, and a monitor* file counts as a
// monitor image), and ora_async_pi.views, this call's record. The record also goes to the driver as an extension UI
// notification on Pi's RPC stdout (`ora-async-pi:views {...}`): the tool call, the images attached with their file
// bytes, and what was not attached.
//
// Reused rather than rewritten: Pi's image detection and processImage, pi_context.js's `[views]` parser, pi_guard.js's
// path rule. ORA's agent core (ora-pi at ORA_PIN) has no counterpart to import: there a tool's images come with the
// Supervisor's typed tool result (play/driver.ts piContent turns its data URLs into Pi blocks), never from paths a
// command printed, and its image window (play/context_images.ts) is a different retention rule from this baseline's.

import { readFileSync, statSync } from "node:fs";
import { detectSupportedImageMimeTypeFromFile } from "@earendil-works/pi-coding-agent";
import { viewsPaths } from "./pi_context.js";
import { resolveLikePi, writable } from "./pi_guard.js";

export const NOTE = "ora-async-pi:views";
const ROOTS = (process.env.ORA_PI_WRITE_ROOTS ?? "/workspace:/tmp").split(":").filter(Boolean);
const MAX = (() => {
  const v = Number(process.env.ORA_PI_ATTACH_VIEWS_MAX ?? 4);
  return Number.isFinite(v) && v >= 0 ? Math.floor(v) : 4;
})();

const ATTACHED = new Set(["image/png", "image/jpeg"]);
export const MAX_BYTES = 20 * 2 ** 20;

function texts(content) {
  return (Array.isArray(content) ? content : [])
    .filter((c) => c?.type === "text" && typeof c.text === "string").map((c) => c.text).join("\n");
}

/** One listed file: {image: {data, mimeType}, bytes} or {why}. */
async function load(path, cwd, roots) {
  if (!writable(path, cwd, roots)) return { why: `outside ${roots.join(" and ")}` };
  const abs = resolveLikePi(path, cwd);
  let st;
  try {
    st = statSync(abs);
  } catch {
    return { why: "not found" };
  }
  if (!st.isFile()) return { why: "not a file" };
  if (st.size > MAX_BYTES) return { why: `larger than ${MAX_BYTES / 2 ** 20} MB (${st.size} bytes)` };
  let bytes;
  let mimeType;
  try {
    mimeType = await detectSupportedImageMimeTypeFromFile(abs);
    bytes = readFileSync(abs);
  } catch {
    return { why: "not readable" };
  }
  if (!ATTACHED.has(mimeType)) return { why: "not a PNG or JPEG image" };
  return { image: { type: "image", data: bytes.toString("base64"), mimeType }, bytes: bytes.length };
}

/** The note that goes before the images. */
export function noteLine(attached, skipped, over, max) {
  const parts = [`${attached.length} image${attached.length === 1 ? "" : "s"} below, in the order listed`];
  if (skipped.length) parts.push(`not attached: ${skipped.map((s) => `${s.path} (${s.why})`).join(", ")}`);
  if (over.length) parts.push(`more than ${max} in one result, not attached (open them with read): ${over.join(", ")}`);
  return `[views attached: ${parts.join("; ")}]`;
}

/**
 * A tool result's content with its `[views]` images appended, or null when its text names none.
 * Returns {content, images (the attached paths, in order), record}.
 */
export async function attachViews(content, cwd, { max = MAX, roots = ROOTS } = {}) {
  const listed = [...new Set(viewsPaths(texts(content)))];
  if (listed.length === 0) return null;
  const attached = [];
  const skipped = [];
  const over = [];
  const blocks = [];
  for (const path of listed) {
    if (attached.length >= max) {
      over.push(path);
      continue;
    }
    const got = await load(path, cwd, roots);
    if (got.why) {
      skipped.push({ path, why: got.why });
      continue;
    }
    attached.push({ path, bytes: got.bytes, mime: got.image.mimeType });
    blocks.push(got.image);
  }
  const record = { listed: listed.length, attached: attached.length,
    bytes: attached.reduce((n, a) => n + a.bytes, 0), images: attached, skipped, over };
  const out = [...(Array.isArray(content) ? content : []),
    { type: "text", text: noteLine(attached, skipped, over, max) }, ...blocks];
  return { content: out, images: attached.map((a) => a.path), record };
}

export default function (pi) {
  pi.on("tool_result", async (event, ctx) => {
    if (event.toolName !== "bash") return;
    const r = await attachViews(event.content, ctx.cwd);
    if (!r) return;
    const details = event.details && typeof event.details === "object" && !Array.isArray(event.details)
      ? event.details : {};
    try {
      ctx.ui.notify(`${NOTE} ${JSON.stringify({ tool_call: event.toolCallId, is_error: event.isError,
        ...r.record, wall: Date.now() / 1000 })}`, "info");
    } catch {
      // no UI: no record
    }
    return { content: r.content,
      details: { ...details, ora_async_pi: { ...(details.ora_async_pi ?? {}), images: r.images, views: r.record } } };
  });
}
