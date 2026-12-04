// A reply that spends all of max_tokens on reasoning ends with stopReason "length" and no tool call, which ends Pi's
// run. Then, as the run is about to settle (agent_before_settle), a one-line harness note says so and asks for one
// more model request, at most MAX_NOTES (10) times an episode (upstream's agent_run.py names this file for the same
// rule). Entries other handlers gave are kept.

const MAX_NOTES = Number(process.env.ORA_PI_LENGTH_NOTES ?? 10);
export const CUSTOM_TYPE = "ora-async-pi.length";
export const NOTE = "[harness] Your last reply reached its output token limit before it called a tool, so it was cut " +
  "off. Go on from where you were.";

export default function (pi) {
  let notes = 0;
  pi.on("agent_before_settle", (event) => {
    if (event.outcome !== "completed" || notes >= MAX_NOTES) return;
    const messages = event.context?.contextMessages ?? [];
    let last = null;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i]?.role === "assistant") { last = messages[i]; break; }
    }
    if (!last || last.stopReason !== "length") return;
    if ((last.content ?? []).some((c) => c?.type === "toolCall")) return;
    if (messages[messages.length - 1] !== last) return;   // something already follows it
    notes += 1;
    return {
      entries: [...(event.entries ?? []), { type: "custom_message", customType: CUSTOM_TYPE,
        content: [{ type: "text", text: NOTE }], display: true, details: { ora_async_pi_length: notes } }],
      continue: true,
    };
  });
}
