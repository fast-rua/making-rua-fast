// The requests --context vnext makes from a session, for scripts/decision/dr_requests.py: the extension's own view
// (scripts/agent/pi_context_vnext.js VNextContext, ORA's Context vNext loaded from the pinned checkout) run over the
// session's messages request by request, as Pi's `context` hook runs it. One process per run:
//
//   node scripts/decision/dr_vnext.js < REQUEST.json > OUT.jsonl
//
// REQUEST: {ora_root, scheme (the scheme file) or config (its policy.context_vnext), context_window, max_tokens,
//           messages (the agent's messages without Pi's system message, as Pi's hook has them), requests (for each
//           request, how many of them it is made from), first_request (the run's first request body: the
//           extension's fixedBytes of it are the system prompt and tool definitions every request sends), usage
//           ("recorded" or "scaled"), retention (scaled: [prune_after, keep, keep_monitor] of the run's
//           pi_context.js)}.
//
// The engine reads each reply's usage: the input tokens the Provider counted for the request that produced it. For a
// run made with --context vnext those are its own requests' counts ("recorded"). A run made with pi_context.js counted
// other requests; "scaled" puts in each reply's place the count the vnext request would have had: the recorded count
// times the engine's estimate of the vnext request over its estimate of the request the run sent (pi_context.js's
// messages, laid out with nothing aged), both with the same fixed bytes. The reply is changed after its own request
// and before the next one reads it, as a live run would have had it.
//
// OUT: one line per request: {k, n_context, record (the extension's record but bytes and wall), out, usage (scaled:
// {recorded, used, estimate, estimate_sent})}; out has one entry per message of the request: the index of a session
// message it sends as it is, or {o: that index or null (a run of receipts), m: the message it sends instead}, whose
// image blocks the view kept from the session message are {type: "image", ref: j}, that message's content[j].

import { readFileSync } from "node:fs";
import { Retention } from "../agent/pi_context.js";
import { fixedBytes, loadOra, VNextContext } from "../agent/pi_context_vnext.js";

function refs(message, original) {
  if (!Array.isArray(message?.content) || !Array.isArray(original?.content)) return message;
  return { ...message, content: message.content.map((block) => {
    if (block?.type !== "image") return block;
    const j = original.content.indexOf(block);
    return j < 0 ? block : { type: "image", ref: j };
  }) };
}

/** Pi's input tokens of a reply's usage (play.ts providerInputTokens): uncached, cache read and cache written. */
function inputTokens(usage) {
  const n = (v) => (typeof v === "number" && Number.isFinite(v) && v > 0 ? Math.round(v) : 0);
  return n(usage?.input) + n(usage?.cacheRead) + n(usage?.cacheWrite);
}

const request = JSON.parse(readFileSync(0, "utf8"));
const ora = loadOra(request.ora_root);
const config = request.config ?? JSON.parse(readFileSync(request.scheme, "utf8")).policy.context_vnext;
const view = new VNextContext(ora, { config, contextWindowTokens: request.context_window,
  maxOutputTokens: request.max_tokens });
const scaled = request.usage === "scaled";
const sent = scaled ? new Retention(...request.retention) : null;
const messages = request.messages;
const fixed = fixedBytes(request.first_request);

/** The engine's estimate of messages laid out with nothing aged, with the view's fixed bytes. */
function estimateAsIs(list) {
  const { estimateTokens, ingest, initialState, layout } = ora.fold;
  const timeline = list.map((m) => ingest(view.toVMsg(m), view.config));
  return estimateTokens(layout(timeline, initialState(view.config), view.config),
    { ...view.config, toolsBytes: view.fixedBytes });
}

request.requests.forEach((n, k) => {
  const r = view.project(messages.slice(0, n));
  let usage;
  const reply = messages[n];
  if (scaled && reply?.role === "assistant") {
    const recorded = inputTokens(reply.usage);
    const estimate = ora.fold.estimateTokens(r.layout, { ...view.config, toolsBytes: view.fixedBytes });
    const estimateSent = estimateAsIs(sent.apply(messages.slice(0, n)).messages);
    const used = recorded > 0 && estimateSent > 0 ? Math.round(recorded * estimate / estimateSent) : 0;
    usage = { recorded, used, estimate, estimate_sent: estimateSent };
    messages[n] = { ...reply, usage: { input: used, output: reply.usage?.output ?? 0, cacheRead: 0, cacheWrite: 0 } };
  }
  view.setFixed(fixed);                         // as the extension learns it from the first request's payload
  const out = r.messages.map((m, i) => {
    const o = r.out[i].origin;
    if (o !== null && m === r.interned[o]) return o;
    return { o, m: refs(m, o === null ? null : r.interned[o]) };
  });
  process.stdout.write(`${JSON.stringify({ k, n_context: n, record: r.record, out, ...(usage ? { usage } : {}) })}\n`);
});
