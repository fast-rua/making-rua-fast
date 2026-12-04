// The requests scripts/agent/pi_context.js makes from a session, offline: its ContextKeep run over the session's
// messages request by request, as Pi's `context` hook runs it (scripts/decision/dr_requests.py,
// tests/test_context_keep.py).
//
//   node scripts/decision/dr_context.js < REQUEST.json > OUT.jsonl
//
// REQUEST: {messages (the agent's messages without Pi's system message, as Pi's hook has them), requests (for each
//           request, how many of them it is made from), fixed_bytes (pi_context.js fixedBytes of the run's first
//           request, in effect from the second request on, as the extension learns it) or first_request (that
//           request, to take them from), context_window, max_tokens (the model's; meta.json pi.context)}.
// OUT: one line per request: {k, n, record (the extension's record but ms), out}; out has one entry per message of the
// request: the index of a session message it sends as it is, or {o: that index, m: the message it sends instead},
// whose image blocks taken from the session message are {type: "image", ref: j}, that message's content[j].

import { readFileSync } from "node:fs";
import { ContextKeep, fixedBytes } from "../agent/pi_context.js";

function refs(message, original) {
  if (!Array.isArray(message?.content) || !Array.isArray(original?.content)) return message;
  return { ...message, content: message.content.map((block) => {
    if (block?.type !== "image") return block;
    const j = original.content.indexOf(block);
    return j < 0 ? block : { type: "image", ref: j };
  }) };
}

const request = JSON.parse(readFileSync(0, "utf8"));
const context = new ContextKeep({ contextWindow: request.context_window ?? null,
  maxTokens: request.max_tokens ?? null });
const messages = request.messages;
const fixed = request.fixed_bytes ?? (request.first_request ? fixedBytes(request.first_request) : 0);
request.requests.forEach((n, k) => {
  const session = messages.slice(0, n);
  const r = context.project(session);
  if (k === 0) context.setFixed(fixed);
  const out = r.messages.map((m, i) => (m === session[i] ? i : { o: i, m: refs(m, session[i]) }));
  delete r.record.context.ms;
  process.stdout.write(`${JSON.stringify({ k, n, record: r.record, out })}\n`);
});
