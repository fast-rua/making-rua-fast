"""The terminal UI's backend (docs/TUI.md): tui/app.mjs starts it and draws what it writes, one JSON operation per line
on stdout (as ORA's watch front end draws `ora.app.backend`'s), and sends it what the operator types, one JSON request
per line on stdin. It follows or replays a run's files through tui/adapter.py, runs the slash commands
(tui/commands.py) and, in play mode, the episodes (tui/session.py). It holds nothing the episode needs: when the UI
goes, stdin closes and this process exits; the episode goes on.

    python -m tui.backend live [RUN]                         # RUN: a path or a tag; default the newest running run
    python -m tui.backend replay RUN [--speed X] [--max-gap S]
    python -m tui.backend play --sim SCENE [--seed N] [launcher flags...]

Requests: {"type": "input", "text": ...} (a line: a slash command, else a message to the agent) and {"type": "key",
"key": "space" | "right"} (replay: pause or resume, next event)."""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
import time

from tui import commands as cmds
from tui.adapter import Adapter, newest_running, resolve_run
from tui.pacing import Replay
from tui.session import Session
from tui.state import RunState, duration

DRAWN = {"header", "user", "reasoning", "assistant", "tool_call", "tool_result", "tool_images", "report", "notice",
         "finish", "verdict", "image", "rule", "clear", "footer", "status", "messages", "panel", "commands", "end",
         "quit", "tool_event", "action", "action_event", "event"}


class Backend:
    def __init__(self, mode: str, out, run: str | None = None, session: Session | None = None, speed: float = 1.0,
                 max_gap: float | None = 5.0, poll: float = 0.1, inputs: queue.Queue | None = None):
        self.mode, self.out, self.session, self.poll_s = mode, out, session, poll
        self.speed, self.max_gap = speed, max_gap
        self.inputs = inputs or queue.Queue()
        self.state, self.adapter, self.replay, self.header = RunState(), None, None, {}
        self.episode, self.verdict_sent, self.ended = {}, False, False
        self.sent, self.next_meta, self.next_footer, self.last_status = [], 0.0, 0.0, None
        self.tmp = tempfile.mkdtemp(prefix="ora-async-pi-tui-")
        self.pngs, self.failed_start = {}, None
        self.emit({"op": "commands", "mode": mode,
                   "items": [{"name": n, "description": d[1], "argumentHint": d[0]}
                             for n, d in cmds.COMMANDS.items() if mode in d[2]]})
        if run is not None:
            self.attach(run)

    # ---- output
    def emit(self, op: dict):
        if op.get("op") not in DRAWN:
            return
        try:
            self.out.write(json.dumps(op, default=str) + "\n")
            self.out.flush()
        except (BrokenPipeError, ValueError):            # the UI went away
            raise SystemExit(0)

    def png(self, path: str | None) -> str | None:
        """A JPEG (a shown image's history copy) as PNG, which every image protocol takes; the PNG itself else."""
        if not path or not path.lower().endswith((".jpg", ".jpeg")):
            return path
        if path not in self.pngs:
            try:
                from PIL import Image
                dst = os.path.join(self.tmp, f"img-{len(self.pngs)}.png")
                Image.open(path).save(dst)
                self.pngs[path] = dst
            except Exception:                            # noqa: BLE001 -- no Pillow, an odd file: as it is
                self.pngs[path] = path
        return self.pngs[path]

    def show(self, op: dict):
        self.state.apply(op)
        if op.get("op") == "user" and op.get("operator"):
            before = len(self.sent)
            self.sent = [m for m in self.sent if m["text"].strip() != op["text"].strip()]
            if len(self.sent) != before:
                self.emit({"op": "messages", "rows": self.sent})
        if isinstance(op.get("images"), list):
            op = {**op, "images": [{**i, "path": self.png(i.get("path"))} for i in op["images"]]}
        self.emit(op)

    def set_status(self, text: str):
        if text != self.last_status:
            self.last_status = text
            self.emit({"op": "status", "text": text})

    def notice(self, text: str, level: str = "info"):
        self.emit({"op": "notice", "text": text, "level": level, "wall": time.time()})

    # ---- a run
    def attach(self, run: str):
        self.adapter, self.verdict_sent, self.next_meta = Adapter(run), False, 0.0
        self.state.reset()
        self.header = self.adapter.header(self.mode)
        self.episode = self.adapter.episode()
        self.emit(self.header)
        if self.mode == "replay":
            self.replay = Replay(self.adapter.ops(), t0=self.header.get("wall"), speed=self.speed,
                                 max_gap=self.max_gap)

    def now(self) -> float:
        if self.replay is not None:
            return (self.replay.t0 or 0.0) + self.replay.clock
        return time.time()

    def verdict(self):
        ep = self.episode
        self.verdict_sent = True
        self.emit({"op": "verdict", "end_reason": ep.get("end_reason"), "success": ep.get("success"),
                   "held": ep.get("held"), "measured": ep.get("measured"), "check": ep.get("check"),
                   "finished": ep.get("finished"), "wall": self.now()})

    def refresh(self, force: bool = False):
        now = self.now()
        ep = dict(self.episode)
        if self.replay is not None and not self.replay.done:
            ep["state"] = "running"
        status = self.state.status(now, ep) if self.adapter is not None else self.last_status or ""
        if status != self.last_status or force or time.time() >= self.next_footer:
            self.last_status = status
            self.emit({"op": "status", "text": status})
            extra = {"replay": self.replay.status()} if self.replay is not None else {}
            if self.session is not None and self.session.current:
                extra["episode_n"] = self.session.current["n"]
            self.emit(self.state.footer(now, ep, self.header, extra))
            self.next_footer = time.time() + 1.0

    # ---- the loop
    def tick(self) -> bool:
        """One round: requests, new operations, the footer. False once the UI has gone."""
        while True:
            try:
                req = self.inputs.get_nowait()
            except queue.Empty:
                break
            if req is None:
                return False
            self.request(req)
        if self.session is not None:
            self.play()
        if self.adapter is None:
            return True
        if self.replay is not None:
            if self.replay.speed <= 0:                   # all at once, each event at its own time (snapshots)
                while not self.replay.done:
                    for op in self.replay.next():
                        self.show(op)
                        self.refresh(force=True)
            for op in self.replay.tick():
                self.show(op)
            if self.replay.done and not self.verdict_sent:
                self.episode = self.adapter.episode()
                self.verdict()
                self.refresh(force=True)
                self.emit({"op": "end", "mode": "replay"})
        else:
            for op in self.adapter.ops():
                self.show(op)
            if time.time() >= self.next_meta:
                self.episode, self.next_meta = self.adapter.episode(), time.time() + 1.0
                if self.episode.get("state") == "done" and not self.verdict_sent:
                    for op in self.adapter.ops():        # the last lines, written as it ended
                        self.show(op)
                    self.verdict()
                    self.refresh(force=True)
                    if self.session is None:
                        self.emit({"op": "end", "mode": self.mode})
                    elif not self.session.ending:
                        self.notice(f"the episode has ended · /reset starts seed {self.session.current['seed'] + 1}"
                                    " · /quit leaves")
        self.refresh()
        return True

    def run(self):
        while self.tick():
            time.sleep(self.poll_s)
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- play: the session's episodes
    def play(self):
        s, ep = self.session.poll(), self.session.current
        if ep is None:
            return
        if self.adapter is None or self.adapter.run != ep["run"]:
            if s == "running":
                self.attach(ep["run"])
            elif s == "exited" and self.failed_start != ep["n"]:
                self.failed_start = ep["n"]
                self.notice(f"episode {ep['n']} (seed {ep['seed']}) did not start; its launcher said:", "error")
                for line in self.session.log_tail():
                    self.notice(line, "error")
                self.set_status("")
            elif s == "starting":
                self.set_status(f"starting episode {ep['n']} · seed {ep['seed']} · launcher log {ep['log']}")
            return
        if s == "exited" and self.session.ending:        # /reset: this one has ended and is sealed; the next
            for op in self.adapter.ops():
                self.show(op)
            self.episode = self.adapter.episode()
            if not self.verdict_sent:
                self.verdict()
            self.start_next()

    def start_next(self):
        ep = self.session.start()
        self.adapter, self.replay = None, None
        self.state.reset()
        self.emit({"op": "rule", "text": f"episode {ep['n']} · seed {ep['seed']} · {ep['tag']}"})

    # ---- what the operator typed
    def request(self, req: dict):
        if req.get("type") == "key" and self.replay is not None:
            if req.get("key") == "space":
                self.notice("paused" if self.replay.toggle() else "resumed")
            elif req.get("key") == "right":
                for op in self.replay.next():
                    self.show(op)
            self.refresh(force=True)
            return
        if req.get("type") != "input":
            return
        text = str(req.get("text") or "")
        try:
            parsed = cmds.parse(text, self.mode)
            if parsed is None:
                self.message(text)
            else:
                self.command(*parsed)
        except cmds.CommandError as e:
            self.notice(str(e), "warning")
        except Exception as e:                           # noqa: BLE001 -- a robot or camera error: said, not fatal
            self.notice(f"{text.split()[0] if text.split() else text}: {e}", "error")

    def running(self) -> bool:
        return self.adapter is not None and self.adapter.episode().get("state") in ("starting", "running")

    def message(self, text: str):
        if not text.strip():
            return
        if self.mode == "replay":
            raise cmds.CommandError("a replay takes no messages (/help lists its commands)")
        if self.adapter is None:
            raise cmds.CommandError("no episode yet: the message was not sent")
        cmds.steer(self.adapter.run, text.strip(), self.running())
        self.sent.append({"text": text.strip(), "status": "sent · the agent reads it at its next step"})
        self.emit({"op": "messages", "rows": self.sent})

    def command(self, name: str, arg):
        run = self.adapter.run if self.adapter is not None else None
        addr = self.adapter.episode().get("robot_addr") if self.adapter is not None else None
        if name == "quit":
            if self.session is not None and self.session.poll() in ("starting", "running"):
                self.notice(f"the episode goes on; its launcher's log: {self.session.current['log']}")
            self.emit({"op": "quit"})
        elif name == "help":
            self.emit({"op": "panel", "title": f"ora-async-pi · {self.mode}", "rows": cmds.help_rows(self.mode)})
        elif name == "status":
            self.emit({"op": "panel", "title": "status", "rows": self.status_rows()})
        elif name == "stop":
            if run is None:
                raise cmds.CommandError("no episode to stop")
            cmds.control(run, "stop", self.running())
            self.notice("stop sent: the agent's turn is aborted and every motion stopped (the arms hold); "
                        "type a message to go on", "warning")
        elif name in ("park", "freeze", "release"):
            self.notice(cmds.robot_op(addr, name), "warning")
        elif name == "view":
            path = cmds.camera_view(addr, arg, self.tmp)
            self.emit({"op": "image", "wall": time.time(), "caption": f"/view {arg} · now",
                       "images": [{"path": path, "caption": arg}]})
        elif name == "reset":
            state = self.session.poll()
            if state == "exited":
                self.start_next()
            elif state == "running" and self.adapter is not None and not self.running():
                self.session.ending = True                # it has ended; its launcher is still writing the log
                self.notice("the episode has ended; the next seed starts once its launcher has finished")
            elif self.session.end():
                ep = self.session.current
                self.notice(f"ending episode {ep['n']} (seed {ep['seed']}): its check and evidence are written, "
                            f"then seed {ep['seed'] + 1} starts", "warning")
            else:
                raise cmds.CommandError("the episode is still starting: /reset once it runs")
        elif name == "speed":
            self.replay.set_speed(arg)
            self.notice(f"speed ×{arg:g}" if arg > 0 else "speed: all at once")
        elif name == "pause":
            self.notice("paused" if self.replay.toggle() else "resumed")
        elif name == "next":
            for op in self.replay.next():
                self.show(op)
        elif name == "seek":
            rewound, ops = self.replay.seek(arg)
            if rewound:
                self.state.reset()
                self.verdict_sent = False
                self.emit({"op": "clear"})
                self.emit(self.header)
            for op in ops:
                self.show(op)
            self.notice(f"at {duration(self.replay.clock)} of {duration(self.replay.total)}")
        self.refresh(force=True)

    def status_rows(self) -> list:
        if self.adapter is None:
            return ["no episode yet"]
        ep, st, h = self.adapter.episode(), self.state, self.header
        rows = [("run", f"{h.get('run')}  ({self.adapter.run})"),
                ("task", f"{h.get('task')}" + (f" · seed {h['seed']}" if h.get("seed") is not None else "")
                 + (" · real cell" if h.get("real") else " · simulation")),
                ("agent", " · ".join(str(x) for x in (h.get("agent"), h.get("model"), h.get("effort")) if x)),
                ("state", "replaying" if self.replay and not self.replay.done else
                 f"{ep.get('state')}" + (f" · {ep['end_reason']}" if ep.get("end_reason") else "")),
                ("model calls", f"{st.calls} (requests {st.requests})" +
                 (f" · last {st.last_call_s:.1f} s" if st.last_call_s is not None else "")),
                ("tokens", f"{st.tokens_in} in · {st.tokens_out} out · context {st.context}"),
                ("tools", f"{st.tools} calls · {st.reports} reports · {st.robot} robot commands"),
                ("finished", st.finished or (None if self.replay else ep.get("finished")) or "not yet"),
                ("verdict", "—" if ep.get("success") is None or (self.replay and not self.replay.done) else
                 f"{'success' if ep['success'] else 'failure'} ({ep.get('held')}/{ep.get('measured')})"),
                ("files", "pi/rpc.jsonl · pi/driver.jsonl · meta.json · steer/"),
                ]
        if self.replay is not None:
            r = self.replay.status()
            rows.append(("replay", f"{duration(r['clock'])} of {duration(r['total'])} · ×{r['speed']:g}"
                         + (" · paused" if r["paused"] else "")))
        if self.session is not None and self.session.current:
            rows.append(("session", f"episode {self.session.current['n']} · {self.session.dir}"))
        return [f"{k:<13}{v}" for k, v in rows]


def _reader(q: queue.Queue):
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        if isinstance(req, dict):
            q.put(req)
    q.put(None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tui.backend", description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["live", "replay", "play"])
    ap.add_argument("run", nargs="?", help="live, replay: the run (a path or a tag under $ROBOT_HOME/agent-runs)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay: times the recorded pace (0: all at once)")
    ap.add_argument("--max-gap", type=float, default=5.0, help="replay: longer quiet stretches are cut to this (s)")
    ap.add_argument("--poll", type=float, default=0.1, help="seconds between looks at the files")
    argv = sys.argv[1:] if argv is None else list(argv)
    session = run = None
    if argv[:1] == ["play"]:                             # the rest is the launcher's
        a = ap.parse_args(["play"])
        try:
            session = Session(argv[1:])
        except ValueError as e:
            ap.error(str(e))
    else:
        a = ap.parse_args(argv)
        run = resolve_run(a.run) if a.run else (newest_running() if a.mode == "live" else None)
        if run is None:
            ap.error(f"no run {a.run}" if a.run else "live: no episode is running (name one: live RUN)"
                     if a.mode == "live" else "replay RUN")
    out = os.fdopen(os.dup(1), "w")                       # the protocol; anything else printed goes to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    q = queue.Queue()
    threading.Thread(target=_reader, args=(q,), daemon=True).start()
    b = Backend(a.mode, out, run=run, session=session, speed=a.speed, max_gap=a.max_gap, poll=a.poll, inputs=q)
    if session is not None:
        b.start_next()
    b.run()


if __name__ == "__main__":
    main()
