// pi-tui and chalk from Pi's install ($PI_MODULES, else $ROBOT_HOME/pi/node_modules, as scripts/agent_run_real.py
// finds Pi): this repository has no node_modules of its own, and an ES module resolves bare imports only from its own
// directory upward, so they are imported by path.
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

export const MODULES = process.env.PI_MODULES
  || join(process.env.ROBOT_HOME || join(homedir(), "robot-cell"), "pi", "node_modules");
const TUI = join(MODULES, "@earendil-works", "pi-tui", "dist", "index.js");
const CHALK = join(MODULES, "chalk", "source", "index.js");
if (!existsSync(TUI) || !existsSync(CHALK)) {
  throw new Error(`pi-tui is not installed at ${MODULES} (scripts/install.sh installs Pi there; or set PI_MODULES)`);
}

const tui = await import(pathToFileURL(TUI).href);
export const chalk = (await import(pathToFileURL(CHALK).href)).default;
export const {
  Box, CombinedAutocompleteProvider, Container, Editor, Image, Markdown, ProcessTerminal, Spacer, Text, TuiMainScreen,
  matchesKey, setCapabilities, truncateToWidth, visibleWidth, wrapTextWithAnsi,
} = tui;
