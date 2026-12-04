// The episode's messages for the agent (action reports, program and operator messages), handed to Pi at Pi's own
// boundaries so that every one is written to the session and stays in every later request. The pending list is
// scripts/agent/pi_driver.py's, outside the sandbox; this extension asks it for what is pending (`pull`) at three
// moments, and never uses Pi's steering or follow-up queues:
//
//   - turn_end, while the agent runs: the reports become boundary entries (custom messages), which Pi appends after
//     that turn's tool results; `continue` makes the run go on, so the next model call of the same run reads them.
//     Nothing after an assistant message that stopped with "error" or "aborted" (Pi retries a failed request as it
//     was sent, and an aborted run ends there).
//   - agent_before_settle, as a run that completed is about to settle: what arrived after the last turn_end goes in
//     the same way, with one more model call (Pi's own last check before it goes idle).
//   - the command /ora-async-pi-deliver, which the driver sends (an RPC `prompt`, run at once even while Pi is busy)
//     when Pi is idle and something is pending: every report but the last is appended with triggerTurn false, the
//     last with triggerTurn true, which starts a turn. While Pi is not idle the command does nothing: the report
//     goes at the next turn_end or agent_before_settle, or with the driver's next command once Pi has settled.
//   - An abort: nothing is handed over at the turn_end of a run being aborted (no model call would read it); it goes
//     out by the command once Pi has settled. If an abort cut off the request that was to read messages already in
//     the session, the driver sends the command with "resume", which starts a turn with RESUME_NOTE.
//
// The channel to the driver is Pi's own RPC stdio, which the driver holds outside the sandbox: a pull is an extension
// UI `input` request (title PULL) on Pi's stdout, answered on Pi's stdin with the reports, as JSON. The driver marks
// a report delivered only when Pi's event stream shows it entering the session (entry_appended or message_end of a
// custom message of CUSTOM_TYPE carrying its id); a pull whose reports never got there (a handler error, a timeout)
// hands them back to the driver's pending list at the next pull, agent_end or agent_settled.
//
// A report's images are files in the sandbox (the driver's copies under the workspace's .robot/events/sent/); they
// are read here and sent with the message; details.ora_async_pi.images names them in order, for the image
// retention of pi_context.js.

import { readFileSync } from "node:fs";
import { extname } from "node:path";

export const CUSTOM_TYPE = "ora-async-pi.report";
export const PULL = "ora-async-pi:pull";
export const COMMAND = "ora-async-pi-deliver";
export const RESUME_TYPE = "ora-async-pi.resume";
export const RESUME_NOTE = "[harness] Your turn was stopped. The messages above came in as it stopped.";
const PULL_TIMEOUT_MS = 10000;
const MIME = { ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
  ".webp": "image/webp" };

async function pull(ctx, phase) {
  let value;
  try {
    value = await ctx.ui.input(PULL, JSON.stringify({ phase }), { timeout: PULL_TIMEOUT_MS });
  } catch {
    return [];
  }
  if (!value) return [];
  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed?.reports) ? parsed.reports : [];
  } catch {
    return [];
  }
}

export function reportMessage(report, phase) {
  const content = [{ type: "text", text: String(report.text ?? "") }];
  const images = [];
  for (const path of Array.isArray(report.images) ? report.images : []) {
    try {
      const data = readFileSync(path).toString("base64");
      content.push({ type: "image", data, mimeType: MIME[extname(path).toLowerCase()] ?? "image/png" });
      images.push(path);
    } catch {
      content.push({ type: "text", text: `[image not readable: ${path}]` });
    }
  }
  return {
    customType: CUSTOM_TYPE, content, display: true,
    details: { ora_async_pi: { id: report.id, source: report.source ?? null, phase, images } },
  };
}

function entries(reports, phase) {
  return reports.map((report) => ({ type: "custom_message", ...reportMessage(report, phase) }));
}

export default function (pi) {
  pi.on("turn_end", async (event, ctx) => {
    const message = event.message;
    if (message?.role !== "assistant" || message.stopReason === "error" || message.stopReason === "aborted") return;
    if (ctx.signal?.aborted) return;                      // the run is being aborted: no model call would read them
    const reports = await pull(ctx, "turn_end");
    if (reports.length === 0 || ctx.signal?.aborted) return;  // (the driver takes back what it handed over)
    return { entries: [...(event.entries ?? []), ...entries(reports, "turn_end")], continue: true };
  });

  pi.on("agent_before_settle", async (event, ctx) => {
    if (event.outcome !== "completed") return;
    const reports = await pull(ctx, "before_settle");
    if (reports.length === 0) return;
    return { entries: [...(event.entries ?? []), ...entries(reports, "before_settle")], continue: true };
  });

  pi.registerCommand(COMMAND, {
    description: "ora-async-pi: hand the driver's pending messages to an idle agent (the driver sends it)",
    handler: async (args, ctx) => {
      if (!ctx.isIdle()) return;
      const reports = await pull(ctx, "idle");
      reports.forEach((report, i) => {
        pi.sendMessage(reportMessage(report, "idle"), { triggerTurn: i === reports.length - 1 });
      });
      if (reports.length === 0 && String(args ?? "").trim() === "resume") {
        pi.sendMessage({ customType: RESUME_TYPE, content: [{ type: "text", text: RESUME_NOTE }], display: true,
          details: { ora_async_pi_resume: true } }, { triggerTurn: true });
      }
    },
  });
}
