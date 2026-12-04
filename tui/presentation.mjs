// The terminal UI's look: ORA's, copied (no ORA import at run time; docs/ORA-SOURCES.md). Each block names its source
// in ORA at commit ad39f728e (freemty/ora-dev); what is not marked is this repository's, for this harness's records
// (tui/adapter.py's operations: bash calls, the harness's reports, images by path).
import {
  Box, Container, Editor, Image, Markdown, Spacer, Text, chalk, truncateToWidth, visibleWidth, wrapTextWithAnsi,
} from "./deps.mjs";
import { readFileSync } from "node:fs";
import { relative } from "node:path";

// ---- ORA ora-pi/src/watch/presentation.mjs (ad39f728e): palette, themes, the mark, token counts, the transcript's
// dot and hanging indent, the prompt editor, the footer and the bottom anchor. Changed: the stage paints no background
// (images are drawn on the terminal's own), the footer reads this harness's footer operation.
export const colours = {
  background: "#111216", text: "#d6d8dd", white: "#f6f7f9", args: "#b8bdc6",
  muted: "#adb3bd", dim: "#979da8", borderMuted: "#3a3c43", ora: "#4ecdc4",
  accent: "#d6d8dd", success: "#7fd3a0", error: "#ed9b91", warning: "#e2c78e",
  userMsgBg: "#222329",
};
export const fg = (name, text) => chalk.hex(colours[name])(text);
export const bg = (name) => (text) => chalk.bgHex(colours[name])(text);
export const markdownTheme = {
  heading: (t) => chalk.bold(fg("white", t)), link: (t) => fg("args", t), linkUrl: (t) => fg("dim", t),
  code: (t) => fg("args", t), codeBlock: (t) => fg("args", t), codeBlockBorder: (t) => fg("dim", t),
  quote: (t) => fg("muted", t), quoteBorder: (t) => fg("dim", t), hr: (t) => fg("borderMuted", t),
  listBullet: (t) => fg("muted", t), bold: (t) => chalk.bold(t), italic: (t) => chalk.italic(t),
  underline: (t) => chalk.underline(t), strikethrough: (t) => chalk.strikethrough(t),
};
export const editorTheme = {
  borderColor: (t) => fg("borderMuted", t),
  selectList: {
    selectedPrefix: (t) => fg("white", t), selectedText: (t) => fg("white", t),
    description: (t) => fg("muted", t), scrollInfo: (t) => fg("muted", t), noMatch: (t) => fg("muted", t),
  },
};

// The teaser's exact 13×9 robot-arm pixels (base, column, shoulder joint, arm, two-finger gripper),
// packed into half-height terminal blocks; the odd last pixel row pairs with an empty one.
const robotPixels = [
  "..####.......", ".##..##......", ".##..#######.", "..####....##.", "...##.....##.",
  "...##....####", "...##....#..#", "..####...#..#", ".######......",
];
export const LOGO = robotPixels.filter((_, i) => i % 2 === 0).map((row, i) => [...row].map((upper, x) => {
  const lower = robotPixels[i * 2 + 1]?.[x];
  return upper === "#" ? lower === "#" ? "█" : "▀" : lower === "#" ? "▄" : " ";
}).join(""));

export function tokens(n) {
  if (!n) return "0";
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}

function indented(text, width, first, rest) {
  const prefixWidth = Math.max(visibleWidth(first), visibleWidth(rest));
  return wrapTextWithAnsi(text, Math.max(1, width - prefixWidth)).map((line, i) => (i ? rest : first) + line);
}

/** Keep Pi's Markdown rendering, with the teaser's dot and aligned continuation lines. */
export class TranscriptMarkdown extends Markdown {
  constructor(text, marker = "● ", colour = "text") {
    super(text, 0, 0, markdownTheme, { color: (t) => fg(colour, t) });
    this.marker = marker;
  }
  render(width) {
    return super.render(Math.max(1, width - 2)).map((line, i) => (i ? "  " : fg("white", this.marker)) + line);
  }
}

/** Prefix the real Pi editor, retaining its cursor marker, wrapping and key handling. */
export class PromptEditor extends Editor {
  render(width) {
    return super.render(Math.max(1, width - 2)).map((line, i) => {
      const prefix = i === 0 || i === this.renderedVisibleLineCount + 1 ? fg("borderMuted", "──")
        : i === 1 ? fg("white", "❯ ") : "  ";
      return prefix + line;
    });
  }
  handleMouse(event) {
    if (event.x < 2) return undefined;
    return super.handleMouse({ ...event, x: event.x - 2, width: Math.max(1, event.width - 2) });
  }
}

/** Anchor controls at the terminal bottom while short transcripts leave unused room. */
export class TerminalFill {
  constructor(terminal, parts) { this.terminal = terminal; this.parts = parts; }
  invalidate() {}
  render(width) {
    const used = this.parts.reduce((height, part) => height + part.render(width).length, 0);
    return Array.from({ length: Math.max(0, this.terminal.rows - used) }, () => "");
  }
}

/** The footer: where and how long, the counts; the model on the right (ORA's Footer, this harness's numbers). */
export class Footer {
  state = null;
  where = "";
  invalidate() {}
  render(width) {
    const s = this.state;
    if (!s) return this.where ? wrapTextWithAnsi(fg("muted", `▸▸ ${this.where}`), width) : [];
    const r = s.replay;
    const time = r ? `${clock(r.clock)} of ${clock(r.total)} · ${r.speed > 0 ? `×${r.speed}` : "all at once"}`
      + (r.paused ? " · paused" : "") : s.elapsed ? `${s.elapsed}${s.budget ? ` of ${s.budget}` : ""}` : "";
    const context = s.context ? `context ${tokens(s.context)}` : "";
    const top = fg("ora", "▸▸ ") + [fg("muted", s.where), fg(s.state?.startsWith("done") ? "muted" : "text", s.state),
      fg(r?.paused ? "warning" : "muted", time), fg("muted", context)].filter((x) => visibleWidth(x)).join(fg("muted", " · "));
    const usage = [s.tokens_in && `↑${tokens(s.tokens_in)}`, s.tokens_out && `↓${tokens(s.tokens_out)}`,
      `${s.calls} model call${s.calls === 1 ? "" : "s"}`,
      Number.isFinite(s.last_call_s) && `last call ${s.last_call_s.toFixed(1)}s`,
      s.robot && `${s.robot} robot command${s.robot === 1 ? "" : "s"}`].filter(Boolean).join(" · ");
    const model = [s.model ? s.model.split("/").pop() : "model unknown", s.effort].filter(Boolean).join(" • ");
    const pad = width - visibleWidth(usage) - visibleWidth(model);
    const bottom = pad >= 2 ? [usage + " ".repeat(pad) + model] : wrapTextWithAnsi([usage, model].filter(Boolean).join(" · "), width);
    return [...wrapTextWithAnsi(top, width), ...bottom.map((line) => fg("muted", line))];
  }
}

function clock(s) {
  const t = Math.max(0, Math.floor(s ?? 0));
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
}

// ---- ORA ora-pi/src/tui/theme.ts (ad39f728e): the status line's spinner.
export const SPINNER = ["·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢"];
export function spinnerFrame(now = Date.now(), intervalMs = 120) {
  return SPINNER[Math.floor(now / intervalMs) % SPINNER.length];
}

// ---- ORA ora-pi/src/tui/render.ts (ad39f728e): a call as `name(key=value, …)` (callValue, kwargs, callText without
// ORA's tool-specific cases) and a code-mode command line by line (commandLines, COMMAND_MAX).
const STRING_MAX = 70;
const ARGS_MAX = 300;
export const COMMAND_MAX = 12;

export function truncate(text, width) {
  return text.length > width ? `${text.slice(0, Math.max(0, width - 1)).trimEnd()}…` : text;
}

export function callValue(item) {
  if (typeof item === "number") {
    if (Number.isInteger(item)) return String(item);
    return Math.abs(item) < 10 ? item.toFixed(4).replace(/0+$/, "").replace(/\.$/, "") : item.toFixed(1);
  }
  if (typeof item === "string") return `"${item.length <= STRING_MAX ? item : `${item.slice(0, STRING_MAX - 2)}…`}"`;
  if (Array.isArray(item)) return `[${item.map(callValue).join(", ")}]`;
  if (item && typeof item === "object") return `{${Object.entries(item).map(([key, inner]) => `${key}: ${callValue(inner)}`).join(", ")}}`;
  return item === undefined ? "" : JSON.stringify(item);
}

export function callText(args) {
  const given = args && typeof args === "object" && !Array.isArray(args) ? args : {};
  const text = `(${Object.entries(given).map(([key, value]) => `${key}=${callValue(value)}`).join(", ")})`;
  return text.length > ARGS_MAX ? `${text.slice(0, ARGS_MAX - 1)}…` : text;
}

export function commandLines(args, expanded = false) {
  const command = args && typeof args === "object" ? args.command : undefined;
  if (typeof command !== "string") return null;
  const lines = command.replace(/\s+$/, "").split("\n");
  const timeout = typeof args.timeout === "number" ? [`# timeout ${args.timeout} s`] : [];
  if (expanded || lines.length <= COMMAND_MAX) return [...lines, ...timeout];
  return [...lines.slice(0, COMMAND_MAX - 1), `… +${lines.length - COMMAND_MAX + 1} lines (ctrl+o)`, ...timeout];
}

// ---- this repository: a command's output, the harness's lines in it, reasoning, reports, images.
export const OUTPUT_HEAD = 2;
export const OUTPUT_TAIL = 4;
export const EXPANDED_MAX = 400;

/** A line of output or of a report, in the colour of what it says: an action done, stopped or failed, the arms. */
export function harnessColour(line) {
  if (/^\[action [^\]]*\] .*\b(error|failed|Traceback)/.test(line) || /^(Traceback|\w*Error\b)/.test(line)) return "error";
  if (/^\[action [^\]]*\] .*\b(stopped|dropped|timeout)/.test(line) || /^\[queue\] dropped/.test(line)) return "warning";
  if (/^\[action [^\]]*\] done/.test(line) || /^\[(look|watch|push)[^\]]*\]/.test(line)) return "success";
  if (/^\[(state|view|views attached|queue)/.test(line)) return "dim";
  return null;
}

/** A command's output as a collapsed result shows it: its first lines and its last ones (Ctrl+O: all). */
export function outputLines(text, expanded = false) {
  const lines = String(text ?? "").replace(/\s+$/, "").split("\n")
    .filter((line) => !/^Command exited with code \d+$/.test(line) && !/^\[views\] \[/.test(line));
  while (lines.length && !lines[lines.length - 1].trim()) lines.pop();
  if (lines.length === 1 && !lines[0]) return [];
  if (expanded) return lines.length > EXPANDED_MAX ? [...lines.slice(0, EXPANDED_MAX), `… +${lines.length - EXPANDED_MAX} lines`] : lines;
  if (lines.length <= OUTPUT_HEAD + OUTPUT_TAIL + 1) return lines;
  return [...lines.slice(0, OUTPUT_HEAD), `… ${lines.length - OUTPUT_HEAD - OUTPUT_TAIL} lines (ctrl+o)`,
    ...lines.slice(-OUTPUT_TAIL)];
}

const MIME = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", gif: "image/gif", webp: "image/webp" };

/**
 * Each image under its caption, drawn inline by pi-tui (kitty, iTerm2, WezTerm, Ghostty), else a line naming its
 * file (ORA ora-pi/src/tui/chrome.ts addImages, ad39f728e, with images read from their files).
 */
export function imageComponents(images, root, maxWidthCells = 40) {
  const out = [];
  for (const image of images ?? []) {
    const label = image.label ?? (image.path && root && image.path.startsWith(root) ? relative(root, image.path) : image.path);
    out.push(new Text(fg("dim", truncate(image.caption ?? label ?? "image", 100)), 0, 0));
    let data = null;
    try {
      data = image.path ? readFileSync(image.path).toString("base64") : null;
    } catch {
      data = null;
    }
    if (data === null) {
      out.push(new Text(fg("muted", `${label} (not readable)`), 0, 0));
      continue;
    }
    const ext = String(image.path).split(".").pop().toLowerCase();
    out.push(new Image(data, MIME[ext] ?? "image/png", { fallbackColor: (text) => fg("muted", text) },
      { maxWidthCells, filename: label }));
  }
  return out;
}

// ---- this repository: the agent's tools (tui/tools.py's typed lines: vision calls, robot commands, kernel actions)
// inside the bash call or kernel action they happened in, condensed as ORA condenses a long output.
export const EVENTS_HEAD = 2;
export const EVENTS_TAIL = 3;
const LEVEL_COLOUR = { error: "error", warning: "warning", more: "borderMuted" };

/** Equal lines in a row as one (×N); collapsed, the first and the last few and every highlighted one (Ctrl+O: all). */
export function eventLines(events, expanded = false) {
  const rows = [];
  for (const e of events ?? []) {
    const last = rows[rows.length - 1];
    if (last && last.base === e.text && last.level === (e.level ?? null)) {
      last.n += 1;
      last.text = `${last.base} ×${last.n}`;
    } else rows.push({ base: e.text, text: e.text, level: e.level ?? null, n: 1 });
  }
  if (expanded || rows.length <= EVENTS_HEAD + EVENTS_TAIL + 1) return rows;
  const out = [];
  let skipped = 0;
  rows.forEach((row, i) => {
    if (i < EVENTS_HEAD || i >= rows.length - EVENTS_TAIL || row.level) {
      if (skipped) out.push({ text: `… +${skipped} line${skipped === 1 ? "" : "s"} (ctrl+o)`, level: "more" });
      skipped = 0;
      out.push(row);
    } else skipped += 1;
  });
  return out;
}

export function eventRows(events, expanded, width, prefix = "  ┊ ") {
  return eventLines(events, expanded).map(({ text, level }) => truncateToWidth(
    fg("borderMuted", prefix) + fg(LEVEL_COLOUR[level] ?? "muted", text), width));
}

/** Insert a typed line in time order (its start: a long motion is placed where it began). */
function insertByTime(list, op) {
  const t = op.t ?? op.wall ?? 0;
  let i = list.length;
  while (i > 0 && (list[i - 1].t ?? list[i - 1].wall ?? 0) > t) i -= 1;
  list.splice(i, 0, op);
}

/** A kernel action: its start, the robot commands its connection sent, its pushes and stops, how it ended. */
export class ActionBlock {
  constructor(op, view) {
    this.op = op;
    this.view = view;
    this.events = [];
    this.end = null;
  }
  invalidate() {}
  addEvent(op) { insertByTime(this.events, op); }
  setEnd(op) { this.end = op; }
  render(width) {
    const end = this.end;
    const mark = !end ? fg("ora", "▶ ") : end.level === "error" ? fg("error", "✗ ") : fg("success", "■ ");
    const [name, ...rest] = String(this.op.text ?? "").split(" · ");
    const rows = ["", truncateToWidth(mark + chalk.bold(fg("text", name)) + (rest.length ? fg("muted", ` · ${rest.join(" · ")}`) : ""), width)];
    rows.push(...eventRows(this.events, this.view.expanded, width));
    if (end) rows.push(truncateToWidth(fg("dim", "  └ ") + fg(end.level === "error" ? "error" : "success", end.text ?? "ended"), width));
    return rows;
  }
}

/** A bash call or another tool call, its result under it and the images it brought (ORA's ToolTranscript, reshaped). */
export class ToolTranscript {
  constructor(op, view) {
    this.op = op;
    this.view = view;
    this.result = null;
    this.images = [];
    this.events = [];
  }
  invalidate() { for (const image of this.images) image.invalidate?.(); }
  setResult(op) { this.result = op; }
  addImages(components) { this.images.push(...components); }
  addEvent(op) { insertByTime(this.events, op); }
  render(width) {
    const { op, result } = this;
    const expanded = this.view.expanded;
    const dot = fg(!result ? "dim" : result.error ? "error" : "white", "● ");
    const command = op.name === "bash" ? commandLines(op.args, expanded) : null;
    const title = chalk.bold(fg("white", op.name ?? "tool")) + (command === null ? fg("args", callText(op.args)) : "");
    const rows = ["", ...indented(title, width, dot, "  ")];
    for (const line of command ?? []) {
      rows.push(truncateToWidth(`  ${fg("borderMuted", "│ ")}${fg("muted", line)}`, width));
    }
    rows.push(...eventRows(this.events, expanded, width));
    if (result) {
      const head = [result.exit_code !== null && result.exit_code !== undefined ? `exit ${result.exit_code}`
        : result.error ? "failed" : "done",
      Number.isFinite(result.duration_s) && result.duration_s !== null ? `${result.duration_s.toFixed(1)} s` : null,
      result.images ? `${result.images} image${result.images > 1 ? "s" : ""} to the model` : null].filter(Boolean).join(" · ");
      const lines = [{ text: head, colour: result.error ? "error" : "dim" },
        ...outputLines(result.text, expanded).map((text) => ({ text, colour: harnessColour(text) ?? "muted" }))];
      lines.forEach(({ text, colour }, i) => {
        const prefix = fg("dim", i ? "     " : "  └  ");
        rows.push(...(expanded ? indented(fg(colour, text), width, prefix, "     ")
          : [truncateToWidth(prefix + fg(colour, text), width)]));
      });
    }
    for (const image of this.images) rows.push(...image.render(Math.max(8, width - 5)).map((line) => `     ${line}`));
    return rows;
  }
}

/** The model's reasoning, collapsed to its first lines (Ctrl+O: all of it), dim and italic. */
export class Reasoning {
  constructor(text, view, lines = 3) { this.text = text; this.view = view; this.lines = lines; }
  invalidate() {}
  render(width) {
    const wrapped = wrapTextWithAnsi(this.text, Math.max(8, width - 2));
    const shown = this.view.expanded || wrapped.length <= this.lines + 1 ? wrapped : wrapped.slice(0, this.lines);
    const rows = ["", ...shown.map((line, i) => (i ? "  " : fg("dim", "✻ ")) + chalk.italic(fg("dim", line)))];
    if (shown.length < wrapped.length) rows.push(`  ${fg("borderMuted", `… +${wrapped.length - shown.length} lines (ctrl+o)`)}`);
    return rows;
  }
}

// What a report is, from its first line's tag (robot/kernel.py, agent_run_real.py's events), else who sent it.
const KINDS = { action: "action report", look: "look", push: "kernel.push", watch: "watch", queue: "queue",
  operator: "operator", program: "program" };

/** A message the harness put in the agent's session (an action's report, a program's, the robot's): its lines, each in
 * the colour of what it says, and the images it carried. */
export class Report {
  constructor(op, view, root) {
    this.op = op;
    this.view = view;
    this.images = imageComponents(op.images, root);
  }
  invalidate() { for (const image of this.images) image.invalidate?.(); }
  render(width) {
    const lines = String(this.op.text ?? "").replace(/\s+$/, "").split("\n").filter((line) => !/^\[views\] \[/.test(line));
    const tag = /^\[(\w+)/.exec(lines[0] ?? "")?.[1];
    const label = KINDS[tag] ?? KINDS[this.op.source] ?? this.op.source ?? "harness";
    const rows = ["", truncateToWidth(`${fg("ora", "◆ ")}${chalk.bold(fg("text", label))}`, width)];
    const shown = this.view.expanded || lines.length <= 12 ? lines : [...lines.slice(0, 11), `… +${lines.length - 11} lines (ctrl+o)`];
    for (const line of shown) rows.push(truncateToWidth(`  ${fg(harnessColour(line) ?? "muted", line)}`, width));
    for (const image of this.images) rows.push(...image.render(Math.max(8, width - 2)).map((line) => `  ${line}`));
    return rows;
  }
}

/** The status line above the prompt: the spinner and what the agent does now. */
export class StatusLine {
  constructor(frame) { this.text = ""; this.frame = frame; }
  invalidate() {}
  render(width) {
    if (!this.text) return [];
    return ["", truncateToWidth(`${fg("ora", this.frame())} ${fg("muted", this.text)}`, width)];
  }
}

/** The header: the mark, then the harness, the model, the task and the run (ORA's header, this harness's facts). */
export function headerText(op) {
  const info = [
    chalk.bold(fg("white", "ora-async-pi")) + fg("dim", `  ${op.mode}`),
    fg("dim", [op.model || "model unknown", op.effort && `${op.effort} effort`, op.agent].filter(Boolean).join(" · ")),
    fg("dim", [op.task, op.seed !== null && op.seed !== undefined ? `seed ${op.seed}` : null,
      op.real ? "real cell" : "simulation", (op.flags ?? []).join(", ")].filter(Boolean).join(" · ")),
    fg("dim", [op.run, op.started].filter(Boolean).join(" · ")),
  ];
  return LOGO.map((l, i) => fg("ora", l) + "  " + (info[i] ?? "")).join("\n");
}

export { Box, Container, Spacer, Text };
