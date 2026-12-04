"""An inside grasp held in this fork's simulated station (offline, scripts/diag): s2's orange-bowl grasp replayed from
the bowl's true pose. The closed jaws go down the bowl's axis to the run's grasp height (TCP 12 mm above the table),
open to 0.062 (speed 0.02, force 30, as the agent asked), lift 60 mm and hold; every second the bowl's tilt and the
jaws' width. Variants of the hold after the open stalls:

- as_run: robotd's own hold of a stalled opening (its reference stays at the 0.062 asked: it pushes out by stiffness
  times the gap, up to force=);
- bounded: a second gripper command to the stalled width + 2 mm (1 mm a finger past where the jaws stopped, as ORA's
  GRIPPER_HOLD_SQUEEZE_M holds a stalled grip), same force.

    python scripts/diag/inside_hold_probe.py [--seed 2] [--bowl orange_bowl] [--arm left] [--hold-s 40] [--out OUT.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

from robot import pose
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.core.controller import Controller
from robotd.robots.yam_station.description import description
from robotd.robots.yam_station.model_files import with_model_files
from tasks import stack_bowls

GRASP_Z = 0.012


def run_until_done(c, spec, tmax=30.0):
    cmd = c.submit(spec)
    t0 = c.t
    while not cmd.chain_finished() and c.t - t0 < tmax:
        c.tick()
    return cmd.last().result


def tilt_deg(T):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(T[2, 2])))))


def variant(seed, bowl, arm, hold_s, name):
    b = MujocoYamBackend(stack_bowls.scene(seed))
    c = Controller(b, with_model_files(description(1.0), b.kinematics_model()))
    for _ in range(100):
        c.tick()
    centre = np.asarray(b.object_pose(bowl), float)[:3, 3]
    T = pose([float(centre[0]), float(centre[1]), 0.10], rpy=[math.pi, 0.0, math.pi / 2])
    run_until_done(c, {"op": "gripper", "name": arm, "width": 0.0})
    run_until_done(c, {"op": "move_to", "ee": arm, "target": T.tolist(), "duration": 3.0})
    G = T.copy()
    G[2, 3] = GRASP_Z
    run_until_done(c, {"op": "move_to", "ee": arm, "target": G.tolist(), "line": True, "speed": 0.03})
    res = run_until_done(c, {"op": "gripper", "name": arm, "width": 0.062, "speed": 0.02, "force": 30})
    out = {"variant": name, "open": {"reason": res["reason"], "width_mm": round(res["width"] * 1000, 2)}}
    if name == "bounded" and res["reason"] == "stalled":
        r2 = run_until_done(c, {"op": "gripper", "name": arm, "width": res["width"] + 0.002, "force": 30})
        out["squeeze"] = {"reason": r2["reason"], "width_mm": round(r2["width"] * 1000, 2)}
    L = G.copy()
    L[2, 3] = GRASP_Z + 0.06
    run_until_done(c, {"op": "move_to", "ee": arm, "target": L.tolist(), "line": True, "speed": 0.05})
    trace = []
    t0 = c.t
    while c.t - t0 < hold_s:
        for _ in range(250):
            c.tick()
        Tb = np.asarray(b.object_pose(bowl), float)
        trace.append((round(c.t - t0, 1), round(tilt_deg(Tb), 1), round(c.gripper_state[arm]["width"] * 1000, 1),
                      round(float(Tb[2, 3]) * 1000, 1)))
    out["trace_t_tilt_width_z"] = trace
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--bowl", default="orange_bowl")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--hold-s", type=float, default=40.0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rows = [variant(a.seed, a.bowl, a.arm, a.hold_s, n) for n in ("as_run", "bounded")]
    for r in rows:
        print(json.dumps(r))
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
