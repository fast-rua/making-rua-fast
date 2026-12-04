// What each model request carries under --context vnext (scripts/agent_run_real.py; docs/SPEC.md 6.1, Phase 3d), in
// pi_context.js's place: ORA's Context vNext ages old tool output, on Pi's `context` event. The session is never
// changed; each request is the engine's view of all of it.
//
// ORA's code, not a port: ORA's own modules are loaded from the pinned checkout (ORA_MODULES under
// ORA_PI_VNEXT_ROOT, in the sandbox the files scripts/context_vnext.py binds read-only after checking their sha256) by
// Node's own loader, which strips their types as ORA's ora-pi runs them (not Pi's extension loader, jiti). Used as ORA
// uses them:
//
//   - the configuration: `policy.context_vnext` of the scheme file ORA_PI_VNEXT_SCHEME (context_vnext_keep), set up
//     by ORA's Pi view (play.ts VNextPlayView: config.ts parses it, the run's history is off, the hard input limit
//     is ORA_PI_CONTEXT_WINDOW - ORA_PI_MAX_TOKENS - 2048);
//   - the engine: fold.ts fold, ingest and layout, the fold over every request boundary of the session, with its aging
//     (`age`: once the Provider counted a request at min(above_tokens, above_ratio of the hard limit) input tokens and
//     recent_exchanges more exchanges have left the latest recent_exchanges, every older exchange is trimmed in one
//     step, unless that saves less than min_saving_ratio of the request), its trimming rules (aging.ts: a result over
//     keep.outputs.older_status_above bytes keeps its status fields and its size; an image becomes a line), and the
//     retirement and guard it keeps for a request near the hard limit (vnext-keep: above 0.6 and 0.9 of it, 618,086
//     and 927,129 tokens with a 1,048,576-token window). Those fold whole exchanges into ORA's receipts, whose text is
//     ORA's (receipt.ts: its header line, its plan, calls and output lines read ORA's result fields); this harness
//     has no receipts of its own, and the adapter leaves them as they are;
//   - Pi's messages: play.ts toVMsg for Pi's own roles (assistant: its text, reasoning, calls and the input tokens
//     Pi's usage reports; toolResult: a result; user: the instruction, never rewritten), play.ts piImageSize, and
//     play.ts render (the engine's layout back to Pi's messages).
//
// The adapter here (what ORA has no code for):
//
//   - this harness's own messages (custom messages): a report of source "operator" is an operator message (never
//     rewritten, as the engine keeps operator messages); any other with images is a tool image (its images stay until
//     its exchange ages; the engine drops the images of every other kind of message at once); any other is plain.
//     play.ts's own kinds (ORA's observations, action reports, robot tools) never occur here and are not used;
//   - an image the engine stops sending becomes pi_context.js's line naming its file,
//     `[image removed from the history: PATH]`, in place of the engine's `[image not resent]`, so that it can be
//     read again, and both settings word a removed image alike;
//   - the request's fixed part: Pi's hook sees the messages only, not the system prompt or the tool definitions Pi
//     sends beside them; their bytes (the first request's system message and tools, as Pi sent them) are passed to
//     the fold as its `toolsBytes`, the fixed bytes its token estimate counts with the messages (as ORA's benchmark
//     core passes its tool definitions, its system prompt being a message of its timeline there). Without them the
//     Provider's count, which covers them, would scale an estimate of the messages alone (ORA's Pi view does that),
//     and a long system prompt in front of short first messages would read as a request many times its size;
//   - incremental use: Pi hands the hook a copy of the session (structuredClone) at every request, which defeats the
//     engine's per-object caches and the Pi view's fold cache; each message is kept as the first copy of it (by its
//     role, time, call id and content sizes), and the fold up to the latest assistant message is kept while the
//     messages before it are the same;
//   - so the Pi view's own project() and its fold cache (VNextPlayView.decide) are not used: they map every custom
//     message to ORA's play kinds, fold without the request's fixed bytes, and key their cache on Pi's per-request
//     copies. VNextContext.decide below is that same fold from the same cached boundary, with the fixed bytes;
//   - the record: one per request, sent to the driver as pi_context.js's (`ora-async-pi:request {...}`), with
//     `context`: the boundary, the event if this request made one (an aging: the exchanges it aged, the engine's
//     measured bytes before and after; a retirement or the guard: the exchanges folded into receipts), the messages
//     the view changed, the messages' bytes before (the session) and after (the request), the engine's token estimate
//     and the Provider's count it was scaled by, and whether the request kept the previous request's messages as its
//     prefix (prefix.same: how many leading messages are the previous request's; kept: all of them). When the view
//     fails (the guard's context_exhausted included), the request is Pi's own, the whole session, and the record has
//     `context.error`.
//
// Also as pi_context.js: the request's temperature (ORA_PI_TEMPERATURE), set on `before_provider_request`. Images are
// the engine's (keep.images older_line); pi_context.js's batched image retention does not run.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { imageSlots, NOTE } from "./pi_context.js";

export const ORA_MODULES = {                     // scripts/context_vnext.py ORA_MODULES
  fold: "ora-pi/src/context/vnext/fold.ts",
  model: "ora-pi/src/context/vnext/model.ts",
  play: "ora-pi/src/context/vnext/play.ts",
};
const REPORT = "ora-async-pi.report";            // pi_reports.js CUSTOM_TYPE
const NOT_RESENT = "[image not resent]";         // fold.ts OMITTED: an aged message's image, without a run history

/** pi_context.js's line for an image no longer sent. */
export function removedLine(path) {
  return path ? `[image removed from the history: ${path}]` : "[image removed from the history]";
}

/** ORA's modules, by Node's own loader (require of an ES module, its types stripped). */
export function loadOra(root) {
  const require = createRequire(join(root, "package.json"));
  return Object.fromEntries(Object.entries(ORA_MODULES).map(([name, rel]) => [name, require(join(root, rel))]));
}

/** What tells one message of the session from another, cheaply: role, time, call id, and each block's kind and size. */
function keyOf(m) {
  const blocks = Array.isArray(m?.content) ? m.content : [m?.content];
  return JSON.stringify([m?.role, m?.timestamp ?? null, m?.toolCallId ?? null, m?.customType ?? null,
    m?.stopReason ?? null, blocks.map((b) => (typeof b === "string" ? [b.length, b.slice(0, 32)]
      : [b?.type, String(b?.text ?? b?.data ?? b?.thinking ?? "").length, String(b?.text ?? "").slice(0, 32),
        b?.id ?? null]))]);
}

function count(messages) {
  let n = 0;
  for (const m of messages) if (Array.isArray(m?.content)) for (const c of m.content) if (c?.type === "image") n += 1;
  return n;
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
  return Buffer.byteLength(system) + Buffer.byteLength(JSON.stringify(payload.tools ?? []));
}

export class VNextContext {
  /** ora: loadOra(); config: the scheme's policy.context_vnext; the model's context window and output limit. */
  constructor(ora, { config, contextWindowTokens, maxOutputTokens }) {
    const view = new ora.play.VNextPlayView({ config, contextWindowTokens, maxOutputTokens });
    this.ora = ora;
    this.config = view.config;
    this.configSha256 = view.configSha256;
    this.hardInputTokens = view.hardInputTokens;
    this.stable = [];                 // the first copy of each message of the session, by position
    this.keys = [];
    this.timeline = new WeakMap();    // the first copy -> its timeline message
    this.sizes = new WeakMap();       // a message object -> {bytes, sha}
    this.cache = null;                // the fold at the latest settled boundary: {boundary, state, count}
    this.previous = null;             // the previous request's message digests
    this.fixedBytes = 0;              // the request's system prompt and tool definitions, in bytes
  }

  /** The bytes every request sends beside its messages (fixedBytes of a request's payload); 0 until known. */
  setFixed(bytes) {
    if (Number.isInteger(bytes) && bytes >= 0 && bytes !== this.fixedBytes) {
      this.fixedBytes = bytes;
      this.cache = null;
    }
  }

  /** The session with each message as its first copy; first: the first position whose message is new. */
  intern(messages) {
    const out = new Array(messages.length);
    let first = messages.length;
    for (let i = 0; i < messages.length; i++) {
      const key = keyOf(messages[i]);
      if (i < this.stable.length && this.keys[i] === key && first > i) {
        out[i] = this.stable[i];
        continue;
      }
      if (first > i) first = i;
      this.stable[i] = messages[i];
      this.keys[i] = key;
      out[i] = messages[i];
    }
    this.stable.length = messages.length;
    this.keys.length = messages.length;
    return { messages: out, first };
  }

  /** One message of this harness's session as the engine's timeline message. */
  toVMsg(m) {
    let v = this.timeline.get(m);
    if (v !== undefined) return v;
    if (m?.role !== "custom") v = this.ora.play.toVMsg(m);
    else {
      const parts = [];
      for (const block of typeof m.content === "string" ? [{ type: "text", text: m.content }] : m.content ?? []) {
        if (block?.type === "text") parts.push({ type: "text", text: String(block.text ?? "") });
        else if (block?.type === "image") {
          const [w, h] = this.ora.play.piImageSize(block);
          parts.push({ type: "image", image: { w, h, src: block } });
        }
      }
      const source = m.customType === REPORT ? m.details?.ora_async_pi?.source ?? null : null;
      const images = parts.some((p) => p.type === "image");
      v = source === "operator"
        ? this.ora.model.vmsg({ role: "user", kind: "operator", protected: true, parts, src: m })
        : this.ora.model.vmsg({ role: "user", kind: images ? "tool_image" : "other",
          tool: images ? String(m.customType ?? "custom") : null, parts, src: m });
    }
    this.timeline.set(m, v);
    return v;
  }

  /** The fold's state at the request being made, and its boundary record (fold.ts fold, from the kept fold on). */
  decide(timeline, first) {
    const { fold } = this.ora.fold;
    let end = -1;
    let settled = 0;
    timeline.forEach((m, i) => {
      if (m.role === "assistant") {
        end = i;
        settled += 1;
      }
    });
    const c = this.cache;
    let start = c !== null && c.count <= first && c.count <= end && c.boundary <= settled
      ? { state: c.state, boundary: c.boundary } : null;
    if (settled > (start?.boundary ?? 0)) {
      start = { state: fold(timeline.slice(0, end), this.config, this.hardInputTokens, start, this.fixedBytes).state,
        boundary: settled };
      this.cache = { ...start, count: end };
    }
    const { state, records } = fold(timeline, this.config, this.hardInputTokens, start, this.fixedBytes);
    return { state, record: records[records.length - 1] };
  }

  size(m) {
    let s = this.sizes.get(m);
    if (s === undefined) {
      const text = JSON.stringify(m);
      s = { bytes: Buffer.byteLength(text), sha: createHash("sha256").update(text).digest("hex") };
      this.sizes.set(m, s);
    }
    return s;
  }

  /**
   * The request's messages for ``messages`` (the session as Pi's hook has it): {messages (as rendered: a message the
   * view leaves as it is is the session's first copy of it), out (the layout's messages: origin, changed), interned
   * (the session as first copies), layout (the engine's), record}.
   */
  project(messages) {
    const t0 = performance.now();
    const { messages: msgs, first } = this.intern(messages);
    const timeline = msgs.map((m) => this.toVMsg(m));
    const { state, record } = this.decide(timeline, first);
    const { ingest, layout } = this.ora.fold;
    const current = layout(timeline.map((m) => ingest(m, this.config)), state, this.config);
    const paths = new Map();                       // message -> its images' files, in order (pi_context.js)
    for (const s of imageSlots(msgs)) {
      if (!paths.has(s.i)) paths.set(s.i, []);
      paths.get(s.i).push(s.path);
    }
    const rendered = this.ora.play.render(current).map((message, k) => {
      const o = current.out[k];
      const named = o.origin === null || !o.changed ? undefined : paths.get(o.origin);
      if (!named || !Array.isArray(message.content)) return message;
      const lines = message.content.filter((b) => b?.type === "text" && b.text === NOT_RESENT).length;
      if (lines !== named.length || message.content.some((b) => b?.type === "image")) return message;
      let n = 0;
      return { ...message, content: message.content.map((b) => (b?.type === "text" && b.text === NOT_RESENT
        ? { type: "text", text: removedLine(named[n++]) } : b)) };
    });
    const digests = rendered.map((m) => this.size(m).sha);
    const prev = this.previous;
    let same = 0;
    if (prev !== null) while (same < prev.length && same < digests.length && prev[same] === digests[same]) same += 1;
    this.previous = digests;
    const ev = record.event;
    const sum = (list) => list.reduce((n, m) => n + this.size(m).bytes, 0);
    const kept = count(rendered);
    const context = {
      setting: "vnext", profile: this.config.profile, boundary: record.boundary, exchanges: record.exchanges,
      epoch: state.epoch,
      event: ev === null ? null : { kind: ev.kind, trigger: ev.trigger, aged: ev.trimmed, folded: ev.retired,
        measured_before: ev.measured_before, measured_after: ev.measured_after,
        ...(ev.steps.length ? { steps: ev.steps } : {}) },
      older: state.older.size, aged_through: state.agedThrough, receipts: state.receipts.size,
      changed: rendered.filter((m, k) => current.out[k].origin === null || m !== msgs[current.out[k].origin]).length,
      bytes_before: sum(msgs), bytes_after: sum(rendered), measured_bytes: record.measured_bytes,
      fixed_bytes: this.fixedBytes, estimated_tokens: record.estimated_tokens,
      ...(record.provider_tokens === undefined ? {}
        : { provider_tokens: record.provider_tokens, tokens: record.tokens }),
      prefix: { previous: prev === null ? null : prev.length, same, kept: prev === null ? null : same === prev.length },
      ms: Math.round((performance.now() - t0) * 10) / 10,
    };
    return { messages: rendered, out: current.out, interned: msgs, layout: current,
      record: { images_kept: kept, images_removed: count(msgs) - kept, messages: rendered.length, context } };
  }
}

export default function (pi) {
  const env = process.env;
  const ora = loadOra(env.ORA_PI_VNEXT_ROOT);
  const scheme = JSON.parse(readFileSync(env.ORA_PI_VNEXT_SCHEME, "utf8"));
  const view = new VNextContext(ora, { config: scheme.policy.context_vnext,
    contextWindowTokens: Number(env.ORA_PI_CONTEXT_WINDOW), maxOutputTokens: Number(env.ORA_PI_MAX_TOKENS) });
  const TEMPERATURE = env.ORA_PI_TEMPERATURE;
  let last = null;
  let seq = 0;
  pi.on("context", (event) => {
    const messages = event.messages;
    try {
      const r = view.project(messages);
      last = r.record;
      // What the view leaves as it is goes as Pi's own copy; what it made, as a copy of its own.
      return { messages: r.messages.map((m, k) => {
        const o = r.out[k].origin;
        return o !== null && m === r.interned[o] ? messages[o] : structuredClone(m);
      }) };
    } catch (error) {
      // The session goes as it is (Pi's own fallback); the record says why.
      last = { messages: messages.length, context: { setting: "vnext", error: String(error?.message ?? error) } };
      return undefined;
    }
  });
  pi.on("before_provider_request", (event, ctx) => {
    let payload = event.payload;
    view.setFixed(fixedBytes(payload));         // known from the first request on, for the next one's estimate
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
