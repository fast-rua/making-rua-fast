"""A scripted bowl grasp in this fork's simulated station, the same grasp ORA's physics cell is given
(scripts/diag/ora_grasp_grid.py): offline, the bowls' true poses, no agent.

The grasp is ORA's settle-compensation A/B's (ORA branch `yuanbo/end-correction-D-keep`,
`tests/support/cell/rim_grasp_ab.py`): top down, the TCP `GRASP_DEPTH_M` under the rim's top,

- `wall`: the TCP on the middle of the wall at that height, the closing line radial (one finger in, one out);
- `across`: the TCP on the bowl's axis, a finger outside each side of the rim;

the turn the first of `RIM_TURNS_DEG` (from the one facing the arm's base) at which the pre-grasp, the grasp and the
lift all solve. Open fully, a move to `PRE_GRASP_M` above, a straight descent at `DESCEND_M_S` (ORA's
`contact_approach`), the close to 0 at a speed (m/s of the opening, as `r.gripper` takes it) and a force (each
pad's), a straight lift `LIFT_M` at `LIFT_M_S` (ORA's `precision`). Lifted: the bowl's centre `ROSE_M` higher.
An offset moves the grasp point in the table plane: `5` 5 mm along the closing line (outward for `wall`), `5p` 5 mm
across it (for `across`, the closing line then a chord off the bowl's axis).

Per attempt: the TCP reached against the one commanded at the grasp (the true kinematics, as the close starts),
the close's reason and width, the bowl's movement during the descent and the close, whether it rose.

    python scripts/diag/grasp_grid.py --out OUT.jsonl [--seeds 0,1,2] [--kinds wall,across]
        [--laws 0.02:15,0.02:30,0.08:50,0.04:15] [--offsets 0,5,5p] [--plans PLANS.json]

`--plans` writes (or, when the file exists, reads) the grasp targets so ORA's run uses the same ones.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

from robot import pose
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.core.controller import Controller
from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.description import description
from robotd.robots.yam_station.model_files import with_model_files
from scripts.diag.runlib import FINGERTIP_BELOW_TCP
from tasks import stack_bowls

GRASP_DEPTH_M = 0.010
PRE_GRASP_M = 0.06
LIFT_M = 0.05
ROSE_M = 0.02          # the bowl rose with the gripper (ORA's 50 mm lift ends ~12 mm short)
RIM_TURNS_DEG = (0.0, 180.0, 90.0, -90.0, 45.0, -45.0, 135.0, -135.0)
DESCEND_M_S = 0.025          # ORA's contact_approach
LIFT_M_S = 0.05              # ORA's precision
BASES = {"left": (0.0, 0.305), "right": (0.0, -0.305)}
OPEN_W = 2 * S.FINGER_OPEN_M


def _down(jaw_rad: float) -> np.ndarray:
    """TCP straight down, its closing line (the site's y axis here) along jaw_rad in the table plane."""
    return pose([0.0, 0.0, 0.0], rpy=[math.pi, 0.0, jaw_rad + math.pi / 2])


def plan(c: Controller, arm: str, item: dict, T_bowl: np.ndarray, kind: str) -> dict | None:
    """ORA's _rim_grasp on this station: the TCP's three positions and the closing line's angle, or None."""
    rim, base, height, wall = (float(item[k]) for k in ("rim_radius_m", "base_radius_m", "height_m", "wall_m"))
    up = height - GRASP_DEPTH_M
    radius = base + (rim - base) / height * up - wall / 2.0
    centre = T_bowl[:3, 3]
    toward = math.atan2(BASES[arm][1] - centre[1], BASES[arm][0] - centre[0])
    for degrees in RIM_TURNS_DEG:
        angle = toward + math.radians(degrees)
        radial = np.array([math.cos(angle), math.sin(angle), 0.0])
        local = radial * (0.0 if kind == "across" else radius)
        grasp = centre + local + np.array([0.0, 0.0, up - height / 2.0])
        points = {"pre_grasp": grasp + [0, 0, PRE_GRASP_M], "grasp": grasp, "lift": grasp + [0, 0, LIFT_M]}
        ok = True
        for p in points.values():
            T = _down(angle)
            T[:3, 3] = p
            if not c.solve_ik(arm, T.tolist()).get("ok"):
                ok = False
                break
        if ok:
            return {"rim_turn_deg": degrees, "jaw_rad": angle, "radial": radial.tolist(),
                    **{k: [round(float(v), 6) for v in p] for k, p in points.items()}}
    return None


def run_until_done(c: Controller, spec: dict, tmax: float = 30.0):
    cmd = c.submit(spec)
    t0 = c.t
    while not cmd.chain_finished() and c.t - t0 < tmax:
        c.tick()
    return cmd.last().result if cmd.chain_finished() else {"status": "timeout", "reason": "script"}


def tcp(c: Controller, arm: str) -> np.ndarray:
    s = c.b.data.site(S.TCP_SITES[arm])
    T = np.eye(4)
    T[:3, :3] = s.xmat.reshape(3, 3)
    T[:3, 3] = s.xpos
    return T


def bowl_pose(b: MujocoYamBackend, name: str) -> np.ndarray:
    return np.asarray(b.object_pose(name), float)


def parse_offset(label: str) -> tuple[float, bool]:
    """'5' -> (5.0, False): along the closing line; '5p' -> (5.0, True): across it."""
    label = str(label)
    return (float(label[:-1]), True) if label.endswith("p") else (float(label), False)


def offset_vector(jaw_rad: float, label: str) -> np.ndarray:
    mm, perp = parse_offset(label)
    d = np.array([-math.sin(jaw_rad), math.cos(jaw_rad), 0.0]) if perp else \
        np.array([math.cos(jaw_rad), math.sin(jaw_rad), 0.0])
    return d * mm / 1000.0


def attempt(seed: int, bowl: str, arm: str, kind: str, law: tuple, offset: str, plans: dict) -> dict:
    cfg = stack_bowls.scene(seed)
    b = MujocoYamBackend(cfg)
    desc = with_model_files(description(1.0), b.kinematics_model())
    c = Controller(b, desc)
    for _ in range(100):                                   # 0.4 s: the scene settles
        c.tick()
    item = next(i for i in stack_bowls.layout(seed) if i["name"] == bowl)
    before = bowl_pose(b, bowl)
    key = f"{seed}/{bowl}/{arm}/{kind}"
    if key not in plans:
        plans[key] = plan(c, arm, item, before, kind)
    p = plans[key]
    row = {"sim": "fork", "seed": seed, "bowl": bowl, "arm": arm, "kind": kind, "speed": law[0], "force": law[1],
           "offset": offset, "plan": p}
    if p is None:
        return {**row, "attempted": False}
    shift = offset_vector(p["jaw_rad"], offset)         # (for both kinds the closing line is the radial)
    R = _down(p["jaw_rad"])

    def T_at(point):
        T = R.copy()
        T[:3, 3] = np.asarray(point) + shift
        return T.tolist()

    res = {}
    res["open"] = run_until_done(c, {"op": "gripper", "name": arm, "width": OPEN_W})
    res["pre"] = run_until_done(c, {"op": "move_to", "ee": arm, "target": T_at(p["pre_grasp"]), "duration": 3.0})
    pre_err = tcp(c, arm)[:3, 3] - np.asarray(T_at(p["pre_grasp"]))[:3, 3]
    b_pre = bowl_pose(b, bowl)
    res["descend"] = run_until_done(c, {"op": "move_to", "ee": arm, "target": T_at(p["grasp"]), "line": True,
                                        "speed": DESCEND_M_S})
    at = tcp(c, arm)
    cmd = np.asarray(T_at(p["grasp"]))[:3, 3]
    b_close0 = bowl_pose(b, bowl)
    res["close"] = run_until_done(c, {"op": "gripper", "name": arm, "width": 0.0, "speed": law[0], "force": law[1]})
    b_close1 = bowl_pose(b, bowl)
    at_close_end = tcp(c, arm)
    res["lift"] = run_until_done(c, {"op": "move_to", "ee": arm, "target": T_at(p["lift"]), "line": True,
                                     "speed": LIFT_M_S})
    for _ in range(125):                                   # 0.5 s held up
        c.tick()
    after = bowl_pose(b, bowl)
    e = at[:3, 3] - cmd
    close = res["close"]
    rose = float(after[2, 3] - before[2, 3])
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(after[2, 2])))))
    row.update(attempted=True,
               reached_minus_cmd_mm=[round(float(v) * 1000, 2) for v in e],
               reached_err_mm=round(float(np.linalg.norm(e)) * 1000, 2),
               pre_minus_cmd_mm=[round(float(v) * 1000, 2) for v in pre_err],
               close_end_minus_cmd_mm=[round(float(v) * 1000, 2) for v in at_close_end[:3, 3] - cmd],
               descend={"status": res["descend"]["status"], "reason": res["descend"]["reason"]},
               close={"status": close["status"], "reason": close["reason"], "width_mm": round(close["width"] * 1000, 2),
                      "duration_s": round(close["duration"], 3)},
               bowl_moved_descent_mm=round(float(np.linalg.norm((b_close0 - b_pre)[:2, 3])) * 1000, 2),
               bowl_moved_close_mm=round(float(np.linalg.norm((b_close1 - b_close0)[:2, 3])) * 1000, 2),
               rose_mm=round(rose * 1000, 2), lifted=bool(rose >= ROSE_M), tilt_after_deg=round(tilt, 1),
               tip_h_mm=round(float(at[2, 3] - FINGERTIP_BELOW_TCP - (before[2, 3] - float(item["height_m"]) / 2))
                              * 1000, 2))
    return row


def targets(seed: int) -> list:
    """Each bowl of the seed with the arm on its side (the left for y > 0)."""
    return [(it["name"], "left" if it["position_m"][1] > 0 else "right") for it in stack_bowls.layout(seed)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--kinds", default="wall,across")
    ap.add_argument("--laws", default="0.02:15,0.02:30,0.08:50,0.04:15")
    ap.add_argument("--offsets", default="0,5,5p")
    ap.add_argument("--plans")
    a = ap.parse_args(argv)
    plans = json.load(open(a.plans)) if a.plans and os.path.exists(a.plans) else {}
    laws = [tuple(float(x) for x in s.split(":")) for s in a.laws.split(",")]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["seed"], r["bowl"], r["arm"], r["kind"], r["speed"], r["force"], r["offset"]))
    with open(a.out, "a") as f:
        for seed in (int(s) for s in a.seeds.split(",")):
            for bowl, arm in targets(seed):
                for kind in a.kinds.split(","):
                    for law in laws:
                        for off in a.offsets.split(","):
                            if (seed, bowl, arm, kind, law[0], law[1], off) in done:
                                continue
                            t = time.time()
                            row = attempt(seed, bowl, arm, kind, law, off, plans)
                            row["wall_s"] = round(time.time() - t, 1)
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                            print(seed, bowl, arm, kind, law, off, row.get("close"), row.get("rose_mm"),
                                  row.get("reached_minus_cmd_mm"), row["wall_s"], flush=True)
    if a.plans:
        json.dump(plans, open(a.plans, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
