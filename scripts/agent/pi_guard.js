// Pi's write and edit tools confined to the workspace and /tmp (scripts/agent_run_real.py --agent pi; upstream's
// agent_run.py names this file for the same rule). Pi has no sandbox of its own: a call whose file, resolved as Pi
// resolves it (an @ prefix dropped, ~ the home directory, relative to the working directory) and with the symbolic
// links of its existing part followed, is not under one of ORA_PI_WRITE_ROOTS (default /workspace:/tmp) is blocked,
// and the model gets the reason as the tool's error. Reading is not confined (the sandbox's binds decide what exists).

import { existsSync, realpathSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve, sep } from "node:path";

const ROOTS = (process.env.ORA_PI_WRITE_ROOTS ?? "/workspace:/tmp").split(":").filter(Boolean);

function real(path) {
  let cur = path;
  const rest = [];
  while (!existsSync(cur)) {
    const parent = dirname(cur);
    if (parent === cur) break;
    rest.unshift(basename(cur));
    cur = parent;
  }
  let base = cur;
  try {
    base = realpathSync(cur);
  } catch {
    // unreadable: as written
  }
  return rest.length ? join(base, ...rest) : base;
}

export function resolveLikePi(path, cwd) {
  let p = String(path ?? "").replace(/^@/, "");
  const home = process.env.HOME ?? "/";
  if (p === "~") p = home;
  else if (p.startsWith("~/")) p = join(home, p.slice(2));
  return isAbsolute(p) ? resolve(p) : resolve(cwd, p);
}

export function writable(path, cwd, roots = ROOTS) {
  const target = real(resolveLikePi(path, cwd));
  return roots.some((root) => {
    const r = real(resolve(root));
    return target === r || target.startsWith(r.endsWith(sep) ? r : r + sep);
  });
}

export default function (pi) {
  pi.on("tool_call", (event, ctx) => {
    if (event.toolName !== "write" && event.toolName !== "edit") return;
    const path = event.input?.path;
    if (typeof path === "string" && writable(path, ctx.cwd)) return;
    return { block: true, reason: `${event.toolName}: only ${ROOTS.join(" and ")} are writable (${path})` };
  });
}
