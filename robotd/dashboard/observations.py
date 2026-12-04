"""The images the model received in the episode on this dashboard's driver, for the "Model saw" tab: the browser's
fallback to the terminal UI's inline images. Read only, in a thread of its own: it reads the run's files and never
talks to robotd, so it is never on the control path.

The episode: with --runs DIR (default $ROBOT_HOME/agent-runs), the run whose meta.json names this dashboard's driver
address (robotd.addr, as scripts/agent_run_real.py writes it) and is starting or running, the newest one; when none
runs, the last that did. Its images, from tui/adapter.py (which maps the sandbox's paths to the host's and picks the
version of an image shown again under the same name that the model saw):
- the images attached to a bash call's result (pi/driver.jsonl, --attach-views: the [views] images, after-NAME.png and
  the like), and an image a `read` call opened;
- the images a harness message carried into the session (an action's report, a kernel.push, a look: monitor-K.png).
Each with the call or the message it came with. Only these files are served (by their number in the list)."""
from __future__ import annotations

import glob
import io
import json
import os
import re
import threading
import time

from tui.adapter import Adapter, read_json

MAX_ENTRIES = 300
CALL_CHARS = 160


def _call_text(args) -> tuple:
    """A bash call's command: one short line (its first lines, joined; a heredoc's opening line, the same in every
    code-mode call, left out) and the whole command (shown on hover)."""
    cmd = (args or {}).get("command") if isinstance(args, dict) else None
    if not isinstance(cmd, str):
        text = json.dumps(args or {})
        return text[:CALL_CHARS], text[:2000]
    lines = [ln.strip() for ln in cmd.strip().splitlines() if ln.strip()]
    if len(lines) > 1 and re.search(r"<<-?\s*['\"]?(\w+)['\"]?\s*$", lines[0]):
        end = re.search(r"<<-?\s*['\"]?(\w+)['\"]?\s*$", lines[0]).group(1)
        lines = [ln for ln in lines[1:] if ln != end]
    text = " ⏎ ".join(lines[:4]) + (" …" if len(lines) > 4 else "")
    return (text if len(text) <= CALL_CHARS else text[:CALL_CHARS - 1] + "…"), cmd[:2000]


class Runs:
    """meta.json of each run under DIR, re-read only when it changes: which run is this driver's episode."""

    def __init__(self, runs: str):
        self.dir, self.seen = runs, {}               # meta path -> (mtime, addr, state, started)

    def pick(self, addr: str | None) -> tuple:
        """(run directory or None, its state)."""
        live, last = None, None
        for meta in glob.glob(os.path.join(self.dir, "*", "meta.json")):
            try:
                mtime = os.path.getmtime(meta)
            except OSError:
                continue
            got = self.seen.get(meta)
            if got is None or got[0] != mtime:
                m = read_json(meta, {}) or {}
                got = self.seen[meta] = (mtime, (m.get("robotd") or {}).get("addr"), m.get("state"),
                                         m.get("started_utc") or "")
            if addr is not None and got[1] != addr:
                continue
            key = (got[3], mtime)
            if got[2] in ("starting", "running") and (live is None or key > live[0]):
                live = (key, os.path.dirname(meta), got[2])
            if last is None or key > last[0]:
                last = (key, os.path.dirname(meta), got[2])
        best = live or last
        return (best[1], best[2]) if best else (None, None)


class Observations:
    def __init__(self, runs: str | None, addr: str | None, period: float = 1.0):
        self.runs = Runs(runs) if runs else None
        self.addr, self.period = addr, period
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.run, self.state, self.adapter = None, None, None
        self.entries, self.files, self.calls, self.seq = [], {}, {}, 0
        self.thumbs = {}                             # image number -> JPEG bytes
        self.error = None

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="dash-observations").start()

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.refresh()
            except Exception as e:                   # noqa: BLE001 -- a run's odd file: said on the tab, retried
                with self.lock:
                    self.error = f"{type(e).__name__}: {e}"
            self.stop_event.wait(self.period)

    def refresh(self):
        if self.runs is None:
            return
        run, state = self.runs.pick(self.addr)
        if run != self.run:
            with self.lock:
                self.run, self.adapter = run, (Adapter(run, tools=False) if run else None)
                self.entries, self.files, self.calls, self.thumbs = [], {}, {}, {}
                self.seq += 1
        with self.lock:
            self.state, self.error = state, None
        if self.adapter is None:
            return
        new = [op for op in self.adapter.ops() if op.get("op") in ("tool_call", "tool_images", "report")]
        if new:
            with self.lock:
                for op in new:
                    self._fold(op)
                self.seq += 1

    def _fold(self, op: dict):
        kind = op["op"]
        if kind == "tool_call":
            text, full = _call_text(op.get("args"))
            self.calls[op.get("id")] = {"name": op.get("name"), "text": text, "full": full}
            return
        images = [i for i in op.get("images") or () if isinstance(i, dict) and i.get("path")]
        if not images:
            return
        if kind == "tool_images":
            call = self.calls.get(op.get("id")) or {}
            what, text, full = call.get("name") or "tool", call.get("text") or "", call.get("full") or ""
        else:
            full = str(op.get("text") or "").strip()
            lines = full.splitlines()
            what, text, full = f"{op.get('source') or 'harness'} message", (lines[0] if lines else "")[:CALL_CHARS], \
                full[:2000]
        shown = []
        for img in images:
            n = len(self.files) + 1
            self.files[n] = img["path"]
            shown.append({"n": n, "caption": img.get("caption"), "label": img.get("label")})
        self.entries.append({"wall": op.get("wall"), "kind": what, "call": text, "full": full, "images": shown})
        del self.entries[:-MAX_ENTRIES]

    def snapshot(self) -> dict:
        with self.lock:
            run = self.run
            return {"seq": self.seq, "runs": self.runs.dir if self.runs else None, "addr": self.addr,
                    "run": os.path.basename(run) if run else None, "state": self.state, "error": self.error,
                    "images": sum(len(e["images"]) for e in self.entries), "wall_now": time.time(),
                    "entries": list(reversed(self.entries))}               # newest first

    def image(self, n: int, thumb: bool = False) -> tuple:
        """(bytes, content type) of image n of the list, or (None, None): only files the list names are served."""
        with self.lock:
            path = self.files.get(n)
            cached = self.thumbs.get(n) if thumb else None
        if path is None:
            return None, None
        if cached is not None:
            return cached, "image/jpeg"
        if thumb:
            try:
                from PIL import Image
                im = Image.open(path).convert("RGB")
                im.thumbnail((360, 360))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=80)
                data = buf.getvalue()
                with self.lock:
                    self.thumbs[n] = data
                return data, "image/jpeg"
            except Exception:                        # noqa: BLE001 -- no Pillow, an odd file: the file itself
                pass
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return None, None
        ext = os.path.splitext(path)[1].lower()
        return data, {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                      ".webp": "image/webp"}.get(ext, "application/octet-stream")
