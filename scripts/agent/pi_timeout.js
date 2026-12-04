// Pi's bash tool has no default time limit: a call that passes no timeout gets ORA_PI_BASH_TIMEOUT_S (600 s), one
// that passes a timeout keeps it (upstream's agent_run.py names this file for the same rule, and AGENTS.md says so in
// one line, PI_TIMEOUT_LINE). At the limit Pi kills the command and everything it started.

const DEFAULT_S = Number(process.env.ORA_PI_BASH_TIMEOUT_S ?? 600);

export default function (pi) {
  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash" || !event.input || typeof event.input !== "object") return;
    if (event.input.timeout === undefined || event.input.timeout === null) event.input.timeout = DEFAULT_S;
  });
}
