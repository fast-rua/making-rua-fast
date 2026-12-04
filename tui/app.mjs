#!/usr/bin/env node
// The terminal UI (docs/TUI.md): pi-tui drawing the operations its backend (python -m tui.backend) writes, as ORA's
// watch front end draws its backend's. Adapted from ORA ora-pi/src/watch/index.mjs at ad39f728e (freemty/ora-dev):
// the layout (header, transcript, status, operator messages, prompt, help, footer, bottom anchor), the child
// process protocol and its handlers, Ctrl+C/Ctrl+D to leave; ORA's evidence model is not used (tui/adapter.py reads
// this harness's own files). The backend owns every number and every operation; this process only draws and sends
// what is typed, so closing it changes nothing in the episode.
//
//   node tui/app.mjs [--python PY] [--snapshot COLSxROWS[:EVERY]] -- live [RUN] | replay RUN [--speed X] | play ...
//
// --snapshot: no terminal; the screen (the last ROWS lines at COLS columns, colours stripped, images as their file
// lines) is printed after every EVERY transcript operations and at the end (tests, and a quick look without a tty).
import { spawn } from "node:child_process";
import { dirname } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath, pathToFileURL } from "node:url";

import {
  CombinedAutocompleteProvider, ProcessTerminal, TuiMainScreen, matchesKey, setCapabilities,
} from "./deps.mjs";
import {
  ActionBlock, Box, Container, Footer, PromptEditor, Reasoning, Report, Spacer, SPINNER, StatusLine, TerminalFill, Text,
  ToolTranscript, TranscriptMarkdown, bg, editorTheme, fg, headerText, imageComponents, spinnerFrame, truncate,
} from "./presentation.mjs";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const TRANSCRIPT = new Set(["user", "reasoning", "assistant", "tool_call", "tool_result", "tool_images", "report",
  "notice", "finish", "verdict", "image", "rule", "panel", "tool_event", "action", "action_event", "event"]);

export function parseArgs(argv) {
  const args = { python: process.env.TUI_PYTHON || "python3", snapshot: null, backend: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--") {
      args.backend = argv.slice(i + 1);
      break;
    } else if (a === "--python") args.python = argv[++i];
    else if (a === "--snapshot") {
      const m = /^(\d+)x(\d+)(?::(\d+))?$/.exec(argv[++i] ?? "");
      if (!m) throw new Error("--snapshot COLSxROWS[:EVERY]");
      args.snapshot = { width: Number(m[1]), height: Number(m[2]), every: Number(m[3] ?? 20) };
    } else throw new Error(`unknown argument: ${a}`);
  }
  if (!["live", "replay", "play"].includes(args.backend[0])) {
    throw new Error("usage: node tui/app.mjs [--python PY] [--snapshot COLSxROWS[:EVERY]] -- live [RUN] | replay RUN | play ...");
  }
  return args;
}

/** A terminal that is never started: a snapshot's size (pi-tui's Terminal interface). */
class SnapshotTerminal {
  constructor(columns, rows) { this.columns = columns; this.rows = rows; this.kittyProtocolActive = false; }
  start() {} stop() {} async drainInput() {} write() {} moveBy() {} hideCursor() {} showCursor() {}
  clearLine() {} clearFromCursor() {} clearScreen() {} setTitle() {} setProgress() {} setProgramStatus() {}
}

// CSI, OSC and APC sequences (colours, hyperlinks, pi-tui's cursor marker).
const ANSI = /\x1b\[[0-9;:?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b_[^\x07\x1b]*(?:\x07|\x1b\\)/g;
export const stripAnsi = (text) => text.replace(ANSI, "");

export function main(argv = process.argv.slice(2), dependencies = {}) {
  const args = parseArgs(argv);
  const mode = args.backend[0];
  const snap = args.snapshot;
  const exit = dependencies.exit || ((code) => process.exit(code));
  const print = dependencies.print || ((text) => process.stdout.write(text));
  if (snap) setCapabilities({ images: null, trueColor: true, hyperlinks: false });
  const terminal = snap ? new SnapshotTerminal(snap.width, snap.height) : dependencies.terminal || new ProcessTerminal();
  const ui = new TuiMainScreen(terminal);
  const view = { expanded: false };
  const header = new Container();
  const chat = new Container();
  const status = new StatusLine(snap ? () => SPINNER[0] : () => spinnerFrame());
  const messages = new Container();
  const editor = new PromptEditor(ui, editorTheme);
  const help = new Text("", 1, 0);
  const footer = new Footer();
  const parts = [header, chat, status, messages, editor, help, footer];
  const stage = new Container();
  for (const part of [header, chat, new TerminalFill(terminal, parts), status, messages, editor, help, footer]) stage.addChild(part);
  ui.addChild(stage);
  ui.setFocus(editor);
  help.setText(fg("dim", mode === "replay"
    ? "Space pause · → next event · /speed N · /seek S · /help · Ctrl+O expand · Ctrl+C leave"
    : "Enter: message to the agent · /stop · /view CAMERA · /help · Ctrl+O expand · Ctrl+C leave (the episode goes on)"));

  const tools = new Map();
  const actions = new Map();
  let root = null;
  let shown = 0;
  let screens = 0;
  let noticeBlock = false;
  const add = (component) => {
    chat.addChild(component);
    noticeBlock = false;
    ui.requestRender();
  };
  const line = (text) => add(new Text(text, 1, 0));

  const child = (dependencies.spawn || spawn)(args.python, ["-m", "tui.backend", ...args.backend], {
    stdio: ["pipe", "pipe", "pipe"], cwd: ROOT,
    env: { ...process.env, PYTHONPATH: [ROOT, process.env.PYTHONPATH].filter(Boolean).join(":") },
  });
  const send = (request) => {
    if (child.stdin.writable && !child.stdin.destroyed) child.stdin.write(JSON.stringify(request) + "\n");
  };
  editor.onSubmit = (text) => {
    if (!text.trim()) return;
    editor.addToHistory(text);
    editor.setText("");
    send({ type: "input", text });
  };

  const screen = (label) => {
    screens += 1;
    const lines = stage.render(snap.width).map(stripAnsi).map((l) => l.replace(/\s+$/, ""));
    print(`──── screen ${screens}${label ? ` (${label})` : ""} ────\n${lines.slice(-snap.height).join("\n")}\n`);
  };

  let stderr = "";
  child.stderr.on("data", (d) => (stderr += d));
  let quitting = false;
  const quit = (code) => {
    if (quitting) return;
    quitting = true;
    clearInterval(ticker);
    child.stdin.end();                                   // the backend exits; a play session's episode goes on
    if (!snap) ui.stop();
    process.removeListener("SIGTERM", onSignal);
    process.removeListener("SIGINT", onSignal);
    if (stderr.trim() && code) process.stderr.write(stderr);
    exit(code);
  };
  const onSignal = () => quit(0);
  process.once("SIGTERM", onSignal);
  process.once("SIGINT", onSignal);
  const ticker = setInterval(() => { if (status.text) ui.requestRender(); }, 120);
  ticker.unref();

  ui.addInputListener((data) => {
    if (matchesKey(data, "ctrl+c") || matchesKey(data, "ctrl+d")) {
      quit(0);                                           // leave the UI, not the episode
      return { consume: true };
    }
    if (matchesKey(data, "ctrl+o")) {
      view.expanded = !view.expanded;
      chat.invalidate?.();
      ui.requestRender(true);
      return { consume: true };
    }
    if (mode === "replay" && !editor.getText()) {
      if (data === " ") {
        send({ type: "key", key: "space" });
        return { consume: true };
      }
      if (matchesKey(data, "right")) {
        send({ type: "key", key: "right" });
        return { consume: true };
      }
    }
    return undefined;
  });

  const handlers = {
    commands(op) {
      editor.setAutocompleteProvider(new CombinedAutocompleteProvider(op.items ?? [], ROOT));
    },
    header(op) {
      root = op.path ?? null;
      header.clear();
      header.addChild(new Text(headerText(op), 1, 1));
      if (op.instruction) header.addChild(new Text(fg("dim", `task: ${op.instruction}`), 1, 0));
      footer.where = [op.task, op.mode].filter(Boolean).join(" · ");
      ui.requestRender();
    },
    clear() {
      chat.clear();
      tools.clear();
      actions.clear();
      ui.requestRender(true);
    },
    user(op) {
      chat.addChild(new Spacer(1));
      const box = new Box(0, 0, bg("userMsgBg"));
      box.addChild(new TranscriptMarkdown(op.operator ? `**operator:** ${op.text}` : op.text, "❯ ", "white"));
      add(box);
    },
    reasoning(op) {
      add(new Reasoning(op.text, view));
    },
    assistant(op) {
      chat.addChild(new Spacer(1));
      add(new TranscriptMarkdown(op.text));
    },
    tool_call(op) {
      const box = new ToolTranscript(op, view);
      tools.set(op.id, box);
      add(box);
    },
    tool_result(op) {
      tools.get(op.id)?.setResult(op);
      ui.requestRender();
    },
    tool_images(op) {
      tools.get(op.id)?.addImages(imageComponents(op.images, root));
      ui.requestRender();
    },
    report(op) {
      add(new Report(op, view, root));
    },
    // the agent's tools (tui/tools.py): inside the bash call or kernel action they happened in, else a line of their own
    tool_event(op) {
      const box = tools.get(op.id);
      if (!box) return handlers.event(op);
      box.addEvent(op);
      ui.requestRender();
    },
    action(op) {
      const block = actions.get(op.action);
      if (op.event === "started") {
        if (!block) {
          const created = new ActionBlock(op, view);
          actions.set(op.action, created);
          add(created);
        }
        return;
      }
      if (!block) return handlers.event(op);
      if (op.event === "ended") block.setEnd(op);
      else block.addEvent(op);
      ui.requestRender();
    },
    action_event(op) {
      const block = actions.get(op.action);
      if (!block) return handlers.event(op);
      block.addEvent(op);
      ui.requestRender();
    },
    event(op) {
      const colour = op.level === "error" ? "error" : op.level === "warning" ? "warning" : "muted";
      add(new Text(fg("dim", "◇ ") + fg(colour, op.text ?? ""), 1, 0));
    },
    image(op) {
      chat.addChild(new Spacer(1));
      line(fg("ora", "◆ ") + fg("text", op.caption ?? "image"));
      for (const component of imageComponents(op.images, root, 48)) {
        const box = new Box(2, 0);
        box.addChild(component);
        add(box);
      }
    },
    notice(op) {
      if (!noticeBlock) chat.addChild(new Spacer(1));
      const colour = op.level === "error" ? "error" : op.level === "warning" ? "warning" : "dim";
      add(new Text(fg(colour, `${op.level === "error" ? "✗" : "·"} ${op.text}`), 1, 0));
      noticeBlock = true;
    },
    finish(op) {
      chat.addChild(new Spacer(1));
      line(`${fg("success", "✓")} ${fg("text", "r.finish()")} ${fg("muted", truncate(op.summary ?? "", 400))}`);
    },
    verdict(op) {
      const outcome = op.success === true ? fg("success", `success (${op.held}/${op.measured})`)
        : op.success === false ? fg("error", `failure (${op.held}/${op.measured})`)
          : op.check ? fg("muted", `check ${JSON.stringify(op.check).slice(0, 120)}`) : fg("muted", "no verdict");
      chat.addChild(new Spacer(1));
      line(`${op.success ? fg("success", "●") : "●"} episode ended (${op.end_reason ?? "?"}) · task check: ${outcome}`);
    },
    rule(op) {
      chat.addChild(new Spacer(1));
      line(fg("dim", `── ${op.text} ──`));
    },
    panel(op) {
      chat.addChild(new Spacer(1));
      line(fg("ora", "▸▸ ") + fg("text", op.title ?? ""));
      add(new Text((op.rows ?? []).map((row) => fg("muted", row)).join("\n"), 3, 0));
    },
    status(op) {
      status.text = op.text ?? "";
      ui.requestRender();
    },
    messages(op) {
      messages.clear();
      const rows = op.rows ?? [];
      if (rows.length) {
        messages.addChild(new Spacer(1));
        messages.addChild(new Text(fg("dim", "Operator messages"), 1, 0));
        for (const row of rows) messages.addChild(new Text(fg("muted", `${row.status}: ${row.text}`), 1, 0));
      }
      ui.requestRender();
    },
    footer(op) {
      footer.state = op;
      ui.requestRender();
    },
    end(op) {
      if (snap) {
        screen("end");
        quit(0);
      } else if (op.mode === "replay") {
        handlers.notice({ text: "replay finished · /seek 0 to watch it again · Ctrl+C to leave" });
      } else if (op.mode === "live") {
        handlers.notice({ text: "the episode has ended · Ctrl+C to leave" });
      }
    },
    quit() {
      quit(0);
    },
  };

  createInterface({ input: child.stdout }).on("line", (raw) => {
    let op;
    try {
      op = JSON.parse(raw);
    } catch {
      return;
    }
    handlers[op.op]?.(op);
    if (snap && TRANSCRIPT.has(op.op) && ++shown % snap.every === 0) screen(`${shown} operations`);
  });
  child.on("error", (error) => {
    stderr += `tui: could not start the backend: ${error.message}\n`;
    quit(2);
  });
  child.on("exit", (code, signal) => {
    if (!quitting) quit(code || (signal ? 1 : 0));
  });
  if (!snap) ui.start();
  return { ui, editor, handlers, quit, stage };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    main();
  } catch (error) {
    process.stderr.write(`tui: ${error.message}\n`);
    process.exit(2);
  }
}
