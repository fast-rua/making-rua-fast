"""scripts/tui play: episodes of one simulated task, one seed after the other, each started with the episode launcher
(scripts/agent_run_real.py) as a process of its own: a session of its own (setsid), stdin closed, its output in the
session's directory ($ROBOT_HOME/tui-sessions/<stamp>/), so that closing the UI leaves a running episode as it is.
/reset asks the running episode to end (agent_run_real.Controls: RUN/steer/control.jsonl, `end`), waits until its
launcher has exited (the check, the evidence and the log written as at any end), then starts the next seed.
session.json lists the episodes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from tui.adapter import RUNS, read_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAUNCHER = [sys.executable, "-u", os.path.join(ROOT, "scripts", "agent_run_real.py")]


def split_flags(flags: list) -> tuple:
    """The launcher's flags without --seed and --tag (the session sets them): (flags, seed, tag prefix)."""
    rest, seed, prefix, i = [], 0, None, 0
    while i < len(flags):
        f = flags[i]
        if f in ("--seed", "--tag") and i + 1 < len(flags):
            if f == "--seed":
                seed = int(flags[i + 1])
            else:
                prefix = flags[i + 1]
            i += 2
            continue
        if f.startswith("--seed=") or f.startswith("--tag="):
            k, v = f[2:].split("=", 1)
            seed, prefix = (int(v), prefix) if k == "seed" else (seed, v)
        else:
            rest.append(f)
        i += 1
    return rest, seed, prefix


class Session:
    def __init__(self, flags: list, home: str | None = None, runs: str = RUNS, launcher: list | None = None):
        self.flags, self.seed, prefix = split_flags(flags)
        if "--sim" not in self.flags and not any(f.startswith("--sim=") for f in self.flags):
            raise ValueError("play runs a simulated task: --sim SCENE (the real cell has no seeds to reset to)")
        scene = self.flags[self.flags.index("--sim") + 1] if "--sim" in self.flags else \
            next(f for f in self.flags if f.startswith("--sim="))[6:]
        self.stamp = time.strftime("%Y%m%d-%H%M%S")
        self.prefix = prefix or f"tui-{scene}"
        self.runs, self.launcher = runs, launcher or LAUNCHER
        home = home or os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell"))
        self.dir = os.path.join(home, "tui-sessions", self.stamp)
        os.makedirs(self.dir, exist_ok=True)
        self.episodes, self.proc, self.ending = [], None, False

    @property
    def current(self) -> dict | None:
        return self.episodes[-1] if self.episodes else None

    def start(self) -> dict:
        """The next episode's launcher (the first: the session's seed; then each seed after the one before)."""
        seed = self.seed if not self.episodes else self.current["seed"] + 1
        tag = f"{self.prefix}-s{seed}-{self.stamp}"
        log = os.path.join(self.dir, f"{tag}.log")
        argv = [*self.launcher, *self.flags, "--seed", str(seed), "--tag", tag]
        with open(log, "w") as out:
            self.proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True, cwd=ROOT)
        ep = {"n": len(self.episodes) + 1, "seed": seed, "tag": tag, "run": os.path.join(self.runs, tag),
              "log": log, "pid": self.proc.pid, "argv": argv, "started": round(time.time(), 3), "exited": None,
              "exit_code": None, "reset": False}
        self.episodes.append(ep)
        self.ending = False
        self._save()
        return ep

    def poll(self) -> str:
        """The current episode: starting (no meta.json yet), running, or exited (its launcher is gone)."""
        ep = self.current
        if ep is None or self.proc is None:
            return "none"
        if self.proc.poll() is not None:
            if ep["exited"] is None:
                ep.update(exited=round(time.time(), 3), exit_code=self.proc.returncode)
                self._save()
            return "exited"
        return "running" if os.path.exists(os.path.join(ep["run"], "meta.json")) else "starting"

    def end(self) -> bool:
        """Ask the running episode to end (its control file); False when there is none to ask."""
        ep = self.current
        path = os.path.join(ep["run"], "steer", "control.jsonl") if ep else None
        if ep is None or self.poll() == "exited" or not os.path.exists(path):
            return False
        with open(path, "a") as f:
            f.write(json.dumps({"op": "end", "wall": round(time.time(), 3), "from": "tui reset"}) + "\n")
        ep["reset"], self.ending = True, True
        self._save()
        return True

    def log_tail(self, n: int = 12) -> list:
        try:
            with open(self.current["log"], errors="replace") as f:
                return f.read().splitlines()[-n:]
        except (OSError, TypeError):
            return []

    def meta(self) -> dict:
        if self.current is None:
            return {}
        return read_json(os.path.join(self.current["run"], "meta.json"), {}) or {}

    def _save(self):
        with open(os.path.join(self.dir, "session.json"), "w") as f:
            json.dump({"flags": self.flags, "episodes": self.episodes}, f, indent=1)
