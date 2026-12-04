"""Example 05's guarded descent replayed in this fork's simulated station (offline, scripts/diag): the stand-in's
targets (agent-runs/test-planner-standin-*: seed 0, the left arm, hover z 0.102, grasp [0.2447, 0.1166, 0.022]), the
approach as a joint move of the stand-in's duration, then the line down at 0.05 m/s until
force(-z) > 4 N or deflection(z) > 4 mm, as the example writes it. Variants:

- as_example: the jaws opened to 0.09 as the approach starts (the example's order);
- zero_force: as_example, and r.zero_force before the descent (MANUAL: "just before contact");
- jaws_closed: the approach with the jaws closed, opened only at the hover (to see whether the open jaws move the
  force estimate).

Per variant: the wrench estimate before the approach, at the hover, every 0.1 s down the line, and where (TCP z,
deflection z) the descent stopped and why.

    python scripts/diag/ex05_probe.py [--out OUT.json] [--recorded RUN_DIR]

With --recorded, also the recorded stand-in run's own descent: the TCP's deflection (reference minus measured, true
kinematics of q_ref and q) and the wrench estimate every 0.1 s from the descent's start to where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.core.controller import Controller
from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.description import description
from robotd.robots.yam_station.model_files import with_model_files
from tasks import stack_bowls

ARM = "left"
GRASP = [[-0.6100908777616012, -0.7923314463481044, 0.0, 0.24470225109569774],
         [-0.7923314463481044, 0.6100908777616012, 0.0, 0.11658060575621237],
         [-0.0, 0.0, -1.0, 0.02204102512809486], [0.0, 0.0, 0.0, 1.0]]
HOVER_DZ = 0.08
APPROACH_S = 2.24
UNTIL = {"touch": {"c": "or",
                   "a": {"c": "gt", "a": {"m": "force", "ee": ARM, "axis": "-z", "frame": "world"},
                         "b": {"m": "const", "v": 4.0}},
                   "b": {"c": "gt", "a": {"m": "deflection", "target": ARM, "axis": "z", "frame": "world"},
                         "b": {"m": "const", "v": 0.004}}}}


def run_until_done(c, spec, tmax=20.0, trace=None):
    cmd = c.submit(spec)
    t0 = c.t
    k = 0
    while not cmd.chain_finished() and c.t - t0 < tmax:
        c.tick()
        k += 1
        if trace is not None and k % 25 == 0:
            trace.append(sample(c))
    return cmd.last().result


def sample(c):
    w = c.wrench(ARM)
    return {"t": round(c.t, 2), "tcp_z": round(float(c.T[ARM][2, 3]), 4),
            "defl_z_mm": round(float(c.T_nom[ARM][2, 3] - c.T[ARM][2, 3]) * 1000, 2),
            "force_xyz": [round(float(v), 2) for v in w[:3]]}


def variant(name):
    b = MujocoYamBackend(stack_bowls.scene(0))
    c = Controller(b, with_model_files(description(1.0), b.kinematics_model()))
    for _ in range(100):
        c.tick()
    out = {"variant": name, "start": sample(c)}
    hover = np.array(GRASP)
    hover[2, 3] += HOVER_DZ
    if name != "jaws_closed":
        c.submit({"op": "gripper", "name": ARM, "width": 0.09})          # wait=False: opens while the arm travels
    run_until_done(c, {"op": "move_to", "ee": ARM, "target": hover.tolist(), "duration": APPROACH_S})
    if name == "jaws_closed":
        out["hover_jaws_closed"] = sample(c)
        run_until_done(c, {"op": "gripper", "name": ARM, "width": 0.09})
    out["hover"] = sample(c)
    if name == "zero_force":
        c.zero_force(ARM)
        out["after_zero"] = sample(c)
    trace = []
    res = run_until_done(c, {"op": "move_to", "ee": ARM, "target": GRASP, "line": True, "speed": 0.05,
                             "until": UNTIL}, trace=trace)
    out["descent"] = {"status": res["status"], "reason": res["reason"], "duration_s": round(res["duration"], 3)}
    out["stop"] = sample(c)
    out["trace"] = trace
    top = max(float(np.asarray(b.object_pose(n))[2, 3]) + 0.018 for n in ("blue_bowl", "white_bowl", "orange_bowl"))
    out["stop_tcp_above_bowl_top_mm"] = round((out["stop"]["tcp_z"] - top) * 1000, 1)
    return out


def recorded(path):
    """The recorded run's guarded descent (the move_to with until=): deflection z and the wrench every 0.1 s."""
    from scripts.diag.runlib import commands, load
    run = load(path)
    q, s, res = next((q, s, res) for q, s, res in commands(run) if s.get("op") == "move_to" and s.get("until"))
    t1 = float(res["t"])
    t0 = t1 - float(res["duration"])
    rows = []
    for t in list(np.arange(t0, t1, 0.1)) + [t1]:
        run.pose(t, ref=True)
        z_ref = float(run.tcp(ARM)[2, 3])
        run.pose(t)
        z = float(run.tcp(ARM)[2, 3])
        w = run.ticks[f"wrench_{ARM}"][run.idx(t)]
        rows.append({"t": round(float(t), 2), "tcp_z": round(z, 4), "defl_z_mm": round((z_ref - z) * 1000, 2),
                     "force_xyz": [round(float(v), 2) for v in w[:3]]})
    return {"n": q["n"], "reason": res["reason"], "t0": round(t0, 2), "t1": round(t1, 2), "trace": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--recorded")
    a = ap.parse_args(argv)
    if a.recorded:
        rec = recorded(a.recorded)
        print("recorded", json.dumps(rec))
    rows = [variant(n) for n in ("as_example", "zero_force", "jaws_closed")]
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}))
        print("   trace (t, tcp z, defl z mm, force):",
              [(s["t"], s["tcp_z"], s["defl_z_mm"], s["force_xyz"]) for s in r["trace"]])
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
