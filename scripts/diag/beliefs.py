"""The agent's belief of where each bowl is, against the simulator's truth (offline analysis, scripts/diag).

Every bowl centre the agent's own code printed (its tool results in pi/session.jsonl: `center [x y z]`,
`center=(x, y, ...)`, `circle fit center x y`, `centre (x, y)`), placed at robot time through robotd's request log
(wall clock against robot time), is matched to the nearest bowl's true centre at that time (within MATCH_M). Per
run: each print's error; per bowl the last print before each grasp (closes.py's rows) and the commanded TCP against
both the belief and the truth.

    python scripts/diag/beliefs.py RUN_DIR [...] [--closes CLOSES.json] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

from robotd.core.recorder import load_ticks
from scipy.spatial.transform import Rotation

MATCH_M = 0.03
NUM = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
PATTERNS = [
    re.compile(r"circle fit center\s+" + NUM + r"\s+" + NUM),
    re.compile(r"cent(?:er|re)s?\s*[:=]?\s*[\[\(]\s*" + NUM + r"[,\s]+" + NUM),
]


class Run:
    """A recorded run's request log and its objects' true poses (robotd/ticks), no simulator."""

    def __init__(self, path: str):
        self.path = path
        self.tag = os.path.basename(path.rstrip("/"))
        self.requests = [json.loads(line) for line in open(os.path.join(path, "robotd", "requests.jsonl"))]
        self.ticks = load_ticks(os.path.join(path, "robotd"))
        self.bowls = [k[4:] for k in self.ticks if k.startswith("obj/")]

    def idx(self, t: float) -> int:
        return int(min(max(np.searchsorted(self.ticks["t"], t), 0), len(self.ticks["t"]) - 1))

    def obj(self, name: str, t: float) -> np.ndarray:
        p = self.ticks[f"obj/{name}"][self.idx(t)]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
        T[:3, 3] = p[:3]
        return T


def load(path: str) -> Run:
    return Run(path)


def wall_offset(run) -> float:
    """Robot time = wall - offset (the median over robotd's replies)."""
    d = [q["wall"] - q["t1"] for q in run.requests if "wall" in q and q.get("t1") is not None]
    return float(np.median(d))


def prints(path: str):
    """(unix time, x, y, the line) for every centre printed in a tool result."""
    out = []
    for line in open(os.path.join(path, "pi", "session.jsonl")):
        d = json.loads(line)
        if d.get("type") != "message" or d["message"].get("role") != "toolResult":
            continue
        ts = datetime.fromisoformat(d["timestamp"].replace("Z", "+00:00")).timestamp()
        for c in d["message"].get("content") or []:
            if c.get("type") != "text":
                continue
            for text_line in c["text"].splitlines():
                for pat in PATTERNS:
                    m = pat.search(text_line)
                    if m:
                        out.append((ts, float(m.group(1)), float(m.group(2)), text_line.strip()[:160]))
                        break
    return out


def analyse(run):
    off = wall_offset(run)
    rows = []
    for ts, x, y, text in prints(run.path):
        t = max(0.0, ts - off)
        best = None
        for b in run.bowls:
            c = run.obj(b, t)[:2, 3]
            e = np.array([x, y]) - c
            if best is None or np.linalg.norm(e) < np.linalg.norm(best[1]):
                best = (b, e, c)
        if best is None or np.linalg.norm(best[1]) > MATCH_M:
            continue
        b, e, c = best
        rows.append({"t": round(t, 2), "bowl": b, "belief": [x, y], "truth": [round(float(v), 4) for v in c],
                     "err_mm": [round(float(v) * 1000, 1) for v in e], "err_norm_mm": round(float(np.linalg.norm(e))
                                                                                        * 1000, 1), "line": text})
    return rows


def per_grasp(run, beliefs, closes):
    """For each grasp row of closes.py: the agent's last belief of its bowl before the close, the commanded TCP's
    offset from the belief and from the truth (xy, mm)."""
    out = []
    for r in closes:
        if not str(r.get("role", "")).startswith("grasp"):
            continue
        prior = [b for b in beliefs if b["bowl"] == r["bowl"] and b["t"] <= r["t0"]]
        cmd = (r.get("motion") or {}).get("cmd")
        g = {"n": r["n"], "t0": r["t0"], "arm": r["arm"], "bowl": r["bowl"], "role": r["role"],
             "outcome": r.get("outcome"), "miss": r.get("miss")}
        truth = run.obj(r["bowl"], r["t0"])[:2, 3]
        if prior:
            bel = np.asarray(prior[-1]["belief"])
            g["belief_t"] = prior[-1]["t"]
            g["belief_minus_truth_mm"] = [round(float(v) * 1000, 1) for v in bel - truth]
            if cmd is not None:
                g["cmd_minus_belief_mm"] = [round(float(v) * 1000, 1) for v in np.asarray(cmd[:2]) - bel]
        if cmd is not None:
            g["cmd_minus_truth_mm"] = [round(float(v) * 1000, 1) for v in np.asarray(cmd[:2]) - truth]
        out.append(g)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--closes", help="closes.py's --json output (per-grasp beliefs)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    closes = json.load(open(a.closes)) if a.closes else {}
    out = {}
    for path in a.runs:
        run = load(path)
        rows = analyse(run)
        grasps = per_grasp(run, rows, closes.get(run.tag, []))
        out[run.tag] = {"prints": rows, "grasps": grasps}
        print(f"== {run.tag}: {len(rows)} centre prints matched")
        for b in run.bowls:
            e = np.array([r["err_mm"] for r in rows if r["bowl"] == b])
            if len(e):
                print(f"  {b:12s} n={len(e):3d} mean err x {e[:, 0].mean():6.1f} y {e[:, 1].mean():6.1f} mm, "
                      f"|err| median {np.median(np.linalg.norm(e, axis=1)):5.1f} max {np.linalg.norm(e, axis=1).max():5.1f}")
        for g in grasps:
            print(f"  n{g['n']:5d} t{g['t0']:6.0f} {g['arm'][0]} {g['bowl'][:6]:6s} {g['role'][6:]:7s} "
                  f"{str(g['outcome']):15s} {str(g.get('miss') or ''):22s} belief-truth {g.get('belief_minus_truth_mm')} "
                  f"cmd-belief {g.get('cmd_minus_belief_mm')} cmd-truth {g.get('cmd_minus_truth_mm')}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
