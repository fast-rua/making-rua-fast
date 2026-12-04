"""A run directory as the terminal UI reads it, read only: its files followed as they grow, each line turned into the UI
operations (`ops`, plain dicts with an "op" and the "wall" time they happened) that tui/app.mjs draws. This is the
adapter between this harness's own records and ORA's presentation (docs/TUI.md); nothing here writes to a run.

What it reads (docs/RUNS.md, scripts/agent_run_real.py):

- pi/rpc.jsonl, Pi's RPC stream as pi_driver.py logs it: the prompt, each model reply (reasoning, text, tool calls,
  usage), each tool's start and end (output, exit code), the harness's messages as they enter the session (action
  reports, program and operator messages, with the images they carried: message_end of a custom message, or
  entry_appended when it went in at a boundary of the running turn), each model request (pi_context.js's note);
- pi/driver.jsonl: the images pi_views.js attached to a bash call (--attach-views), the operator's stop (abort, hold);
- pi/events.jsonl: a stand-in's probes (--agent pi-standin and the like: no RPC);
- robotd's request log (meta.json robotd.record, from robotd.requests_offset): r.finish() and the robot commands;
- vision/calls.jsonl (the vision proxy's calls) and workspace/.robot/events/queue.jsonl (the kernel's queue): with the
  robot commands, the agent's tools as typed lines inside the bash call or kernel action they happened in (tui/tools.py);
- meta.json: the header (task, seed, agent, model, instruction) and the episode's state, end and verdict.

The agent's paths are the sandbox's (/workspace/..., /tmp/...): SandboxPaths maps them to the host through the binds
in sandbox/bwrap.json. A shown image is overwritten when the agent shows another under its name; Views picks the
version a record saw (workspace/.robot/views/index.jsonl and history/)."""
from __future__ import annotations

import glob
import json
import os
import re

from tui.tools import Tools

CUSTOM_TYPE = "ora-async-pi.report"                     # scripts/agent/pi_reports.js
RESUME_TYPE = "ora-async-pi.resume"
REQUEST_NOTE = "ora-async-pi:request"                   # scripts/agent/pi_driver.py
RUNS = os.path.join(os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell")), "agent-runs")


def read_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def resolve_run(arg: str, runs: str = RUNS) -> str | None:
    """A run directory: a path, or a tag under RUNS."""
    for p in (arg, os.path.join(runs, arg)):
        if os.path.isfile(os.path.join(p, "meta.json")):
            return os.path.abspath(p)
    return None


def newest_running(runs: str = RUNS) -> str | None:
    """The run started last among those whose meta.json says starting or running, else None."""
    best = None
    for meta in glob.glob(os.path.join(runs, "*", "meta.json")):
        m = read_json(meta, {}) or {}
        if m.get("state") in ("starting", "running"):
            key = (m.get("started_utc") or "", os.path.getmtime(meta))
            if best is None or key > best[0]:
                best = (key, os.path.dirname(meta))
    return best[1] if best else None


#: the robotd requests the view shows (self.robot: r.finish() and the robot commands; hello names a connection, wait
#: ends a command sent with wait=False), found before parsing
ROBOT_KEEP = (b'"op": "command"', b'"op": "finish"', b'"op": "hello"', b'"op": "wait"')


class Tail:
    """The new complete lines of a growing JSON-lines file, parsed (a partial last line waits for the next call).
    keep: bytes that a wanted line contains (any of them); other lines are skipped unparsed. robotd's request log on
    the real cell grows by tens of MB in minutes (the dashboard's and camerad's polling), and a view opened late reads
    it from the episode's start."""

    def __init__(self, path: str, start: int = 0, keep: tuple | None = None):
        self.path, self.pos, self.keep = path, start, keep

    def lines(self) -> list:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read()
        except OSError:
            return []
        end = data.rfind(b"\n")
        if end < 0:
            return []
        self.pos += end + 1
        out = []
        for line in data[:end].split(b"\n"):
            if self.keep is not None and not any(k in line for k in self.keep):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
        return out


class SandboxPaths:
    """The agent's paths to the host's: the sandbox's binds (sandbox/bwrap.json, `--bind SRC DST`), else RUN/workspace
    for /workspace and RUN/sandbox/tmp for /tmp (the launcher keeps the sandbox's /tmp there at the end)."""

    def __init__(self, run: str):
        self.run = run
        self.binds = [("/workspace", os.path.join(run, "workspace")), ("/tmp", os.path.join(run, "sandbox", "tmp"))]
        argv = read_json(os.path.join(run, "sandbox", "bwrap.json"), []) or []
        for i, a in enumerate(argv[:-2]):
            if a in ("--bind", "--ro-bind") and argv[i + 2] in ("/workspace", "/tmp"):
                self.binds.insert(0, (argv[i + 2], argv[i + 1]))

    def host(self, path: str) -> str | None:
        if not isinstance(path, str):
            return None
        for dst, src in self.binds:
            if path == dst or path.startswith(dst + "/"):
                p = src + path[len(dst):]
                if os.path.exists(p):
                    return p
        return path if path.startswith(self.run) and os.path.exists(path) else None


class Views:
    """workspace/.robot/views/index.jsonl: each image robot.viz showed (its file, the time, a history copy). A file
    shown again under the same name is overwritten; `at` gives the version a record made at `wall` saw."""

    def __init__(self, run: str, paths: SandboxPaths):
        self.paths = paths
        self.tail = Tail(os.path.join(run, "workspace", ".robot", "views", "index.jsonl"))
        self.shown = {}                                 # host file -> [(wall, history host path)]

    def at(self, host: str, wall: float | None) -> str:
        for rec in self.tail.lines():
            f, h = self.paths.host(rec.get("file")), self.paths.host(rec.get("history"))
            if f and h:
                self.shown.setdefault(f, []).append((float(rec.get("wall") or 0), h))
        versions = self.shown.get(host) or []
        if wall is None or not versions:
            return host
        seen = [h for w, h in versions if w <= wall + 0.5]
        later = [w for w, _ in versions if w > wall + 0.5]
        return seen[-1] if seen and later else host     # overwritten since: the copy it was


def _texts(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or () if isinstance(c, dict) and c.get("type") == "text")


def _caption(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


class Adapter:
    """Lines of the run's files -> UI operations. One instance per run; `ops()` gives what is new since the last call
    (live), in time order."""

    def __init__(self, run: str, tools: bool = True):
        """tools=False: Pi's records only (no robotd log, vision calls or kernel queue; the dashboard's images)."""
        self.run = run
        self.meta = read_json(os.path.join(run, "meta.json"), {}) or {}
        self.paths = SandboxPaths(run)
        self.views = Views(run, self.paths)
        rd = self.meta.get("robotd") or {}
        record = rd.get("record")
        self.tools = Tools()
        self.sources = [                                     # the bash calls' and actions' times before what they hold
            (Tail(os.path.join(run, "pi", "rpc.jsonl")), self.rpc),
            (Tail(os.path.join(run, "pi", "driver.jsonl")), self.driver),
            (Tail(os.path.join(run, "pi", "events.jsonl")), self.standin),
        ]
        if tools:
            self.sources += [
                (Tail(os.path.join(run, "workspace", ".robot", "events", "queue.jsonl")), self.tools.queue),
                (Tail(os.path.join(run, "vision", "calls.jsonl")), self.tools.vision),
                *([(Tail(os.path.join(record, "requests.jsonl"), int(rd.get("requests_offset") or 0), ROBOT_KEEP),
                    self.robot)] if record else []),
            ]
        self.last_wall, self.standins, self.reports, self.calls = None, 0, set(), {}

    def image(self, path: str, wall: float | None, caption: str | None = None) -> dict | None:
        host = self.paths.host(path)
        if host is None:
            return {"path": None, "label": path, "caption": caption or _caption(path)}
        seen = self.views.at(host, wall)
        return {"path": seen, "label": os.path.relpath(seen, self.run) if seen.startswith(self.run + "/") else seen,
                "caption": caption or _caption(path)}

    def ops(self) -> list:
        out = []
        for tail, fold in self.sources:
            for rec in tail.lines():
                for op in fold(rec):
                    w = op.get("wall")
                    if w is None:                            # a stand-in's events carry no time: as they come
                        w = op["wall"] = self.last_wall
                    self.last_wall = w if w is not None else self.last_wall
                    out.append(op)
        out.sort(key=lambda o: o.get("wall") or 0.0)        # stable: each file's order kept
        return out

    # ---- pi/rpc.jsonl
    def rpc(self, rec: dict) -> list:
        m, wall = rec.get("in"), rec.get("wall")
        if not isinstance(m, dict):
            return []
        t = m.get("type")
        if t == "message_end":
            return self._message(m.get("message") or {}, wall)
        if t == "entry_appended" and (m.get("entry") or {}).get("type") == "custom_message":
            return self._message({**m["entry"], "role": "custom"}, wall)     # a message given in the running turn
        if t == "tool_execution_start":
            if m.get("toolName") == "bash":
                self.tools.places.call_started(m.get("toolCallId"), wall)
            return [{"op": "tool_start", "wall": wall, "id": m.get("toolCallId"), "name": m.get("toolName")}]
        if t == "tool_execution_end":
            self.tools.places.call_ended(m.get("toolCallId"), wall)
            res = m.get("result") or {}
            sc = res.get("structuredContent") or {}
            path = (self.calls.get(m.get("toolCallId")) or {}).get("path")
            read = [{"op": "tool_images", "wall": wall, "id": m.get("toolCallId"),       # an image `read` opened
                     "images": [self.image(path if path.startswith("/") else f"/workspace/{path}", wall)]}] \
                if m.get("toolName") == "read" and isinstance(path, str) and any(
                    (c or {}).get("type") == "image" for c in res.get("content") or ()) else []
            return [{"op": "tool_result", "wall": wall, "id": m.get("toolCallId"), "name": m.get("toolName"),
                     "text": _texts(res.get("content")), "error": bool(m.get("isError")),
                     "exit_code": sc.get("exit_code"), "duration_s": (m.get("durationMs") or 0) / 1000.0,
                     "images": sum(1 for c in res.get("content") or () if (c or {}).get("type") == "image")}, *read]
        if t in ("agent_start", "agent_end", "agent_settled"):
            return [{"op": "agent", "wall": wall, "state": {"agent_start": "running", "agent_end": "ending",
                                                             "agent_settled": "idle"}[t],
                     "aborted": bool(m.get("aborted"))}]
        if t == "extension_ui_request" and m.get("method") == "notify" \
                and str(m.get("message") or "").startswith(REQUEST_NOTE):
            try:
                note = json.loads(str(m["message"])[len(REQUEST_NOTE):].strip())
            except ValueError:
                note = {}
            return [{"op": "request", "wall": wall, "seq": note.get("seq"), "bytes": note.get("bytes"),
                     "images": note.get("images_kept")}]
        if t == "auto_retry_start":
            return [{"op": "notice", "wall": wall, "level": "warning",
                     "text": f"model call failed, retrying: {str(m.get('errorMessage') or '')[:200]}"}]
        if t == "extension_error":
            return [{"op": "notice", "wall": wall, "level": "warning",
                     "text": f"extension error ({os.path.basename(str(m.get('extensionPath')))}): "
                             f"{str(m.get('error'))[:200]}"}]
        return []

    def _message(self, msg: dict, wall) -> list:
        role = msg.get("role")
        if role == "user":
            return [{"op": "user", "wall": wall, "text": _texts(msg.get("content")), "operator": False}]
        if role == "assistant":
            out, stop = [], msg.get("stopReason")
            for c in msg.get("content") or ():
                kind = (c or {}).get("type")
                if kind == "thinking" and str(c.get("thinking") or "").strip():
                    out.append({"op": "reasoning", "wall": wall, "text": c["thinking"].strip()})
                elif kind == "text" and str(c.get("text") or "").strip():
                    out.append({"op": "assistant", "wall": wall, "text": c["text"].strip()})
                elif kind == "toolCall" and stop not in ("aborted", "error"):     # cut off: it never ran
                    self.calls[c.get("id")] = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
                    out.append({"op": "tool_call", "wall": wall, "id": c.get("id"), "name": c.get("name"),
                                "args": c.get("arguments") if isinstance(c.get("arguments"), dict) else {}})
            out.append({"op": "reply", "wall": wall, "usage": msg.get("usage") or {}, "stop": stop})
            if stop in ("error", "aborted"):
                out.append({"op": "notice", "wall": wall, "level": "warning" if stop == "aborted" else "error",
                            "text": "model call aborted" if stop == "aborted"
                            else f"model call failed: {str(msg.get('errorMessage') or '')[:300]}"})
            return out
        if role == "custom" and msg.get("customType") == CUSTOM_TYPE:
            d = (msg.get("details") or {}).get("ora_async_pi") or {}
            if d.get("id") is not None:                       # once, whichever way Pi said it entered the session
                if d["id"] in self.reports:
                    return []
                self.reports.add(d["id"])
            text = _texts(msg.get("content"))
            if d.get("source") == "operator":
                return [{"op": "user", "wall": wall, "text": text, "operator": True}]
            names = re.findall(r"^\[view\] ([^:\s]+):", text, re.M)     # the images' names, in order
            images = [self.image(p, wall, names[k] if k < len(names) else None)
                      for k, p in enumerate(d.get("images") or ())]
            return [{"op": "report", "wall": wall, "source": d.get("source") or "harness", "text": text,
                     "images": [i for i in images if i]}]
        if role == "custom" and msg.get("customType") == RESUME_TYPE:
            return [{"op": "notice", "wall": wall, "level": "info", "text": _texts(msg.get("content"))}]
        return []

    # ---- pi/driver.jsonl
    def driver(self, rec: dict) -> list:
        t, wall = rec.get("type"), rec.get("wall")
        if t == "views" and rec.get("tool_call"):
            imgs = [self.image(i.get("path"), wall) for i in rec.get("images") or () if isinstance(i, dict)]
            return [{"op": "tool_images", "wall": wall, "id": rec["tool_call"], "images": [i for i in imgs if i]}]
        if t == "abort":
            return [{"op": "notice", "wall": wall, "level": "warning",
                     "text": "the agent's turn was stopped" + (" and is held until your next message"
                                                               if rec.get("hold") else "")}]
        return []

    # ---- pi/events.jsonl (a stand-in's probes)
    def standin(self, rec: dict) -> list:
        item = rec.get("item") or {}
        if rec.get("type") != "item.completed" or item.get("type") != "command_execution":
            return []
        self.standins += 1
        cid, wall = f"standin-{self.standins}", rec.get("wall")
        return [{"op": "tool_call", "wall": wall, "id": cid, "name": "bash", "args": {"command": item.get("command")}},
                {"op": "tool_result", "wall": wall, "id": cid, "name": "bash",
                 "text": str(item.get("aggregated_output") or ""), "error": item.get("exit_code") not in (0, None),
                 "exit_code": item.get("exit_code"), "duration_s": None, "images": 0}]

    # ---- robotd's request log
    def robot(self, rec: dict) -> list:
        req, wall = rec.get("req") or {}, rec.get("wall")
        if req.get("op") == "finish":
            return [{"op": "finish", "wall": wall, "summary": str(req.get("summary") or "")}]
        typed = self.tools.robot(rec)                        # the command's line, where it happened
        if req.get("op") == "command":
            return [{"op": "robot", "wall": wall}, *typed]
        return typed

    # ---- meta.json
    def header(self, mode: str) -> dict:
        m = self.meta = read_json(os.path.join(self.run, "meta.json"), self.meta) or self.meta
        sim, pi = m.get("sim") or {}, m.get("pi") or {}
        return {"op": "header", "wall": m.get("agent_started_wall"), "mode": mode, "run": m.get("tag"), "path": self.run,
                "task": m.get("task"), "seed": sim.get("seed"), "real": m.get("real"), "agent": m.get("agent"),
                "model": pi.get("model") or (m.get("codex") or {}).get("model"),
                "effort": (pi.get("request_shape") or {}).get("reasoning_effort"),
                "instruction": m.get("instruction"), "started": m.get("started_utc"),
                "flags": [f for f, on in (("pipelined", m.get("staggered")), ("attach-views",
                          (pi.get("attach_views") or {}).get("on")), ("vision", (m.get("vision") or {}).get("on")))
                          if on]}

    def episode(self) -> dict:
        """meta.json's state now: starting, running or done, and at the end how it ended and the verdict."""
        m = self.meta = read_json(os.path.join(self.run, "meta.json"), self.meta) or self.meta
        v = m.get("verdict") if isinstance(m.get("verdict"), dict) else None
        return {"state": m.get("state"), "end_reason": m.get("end_reason"), "started": m.get("agent_started_wall"),
                "wall_s": (m.get("limits") or {}).get("wall_s"), "ended": m.get("ended_utc"),
                "agent_wall_s": m.get("agent_wall_s"),
                "success": v.get("success") if v else None,
                "held": v.get("held") if v else None, "measured": v.get("measured") if v else None,
                "check": m.get("check"), "finished": (m.get("finished") or {}).get("summary")
                if isinstance(m.get("finished"), dict) else None,
                "robot_addr": (m.get("robotd") or {}).get("addr"),
                "steerable": os.path.exists(os.path.join(self.run, "steer", "inbox.jsonl")),
                "controls": os.path.exists(os.path.join(self.run, "steer", "control.jsonl"))}
