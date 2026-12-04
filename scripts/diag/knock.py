"""What moved or tipped a bowl in a recorded run (offline analysis, scripts/diag): the bowl's true tilt and position
over the run, each episode in which it moved, and at the ticks of that episode what touched it (the posed model's
contacts with the bowl's collision geoms) and which robotd command was running for each arm.

    python scripts/diag/knock.py RUN_DIR BOWL [--tilt-deg 5] [--move-mm 3] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from scripts.diag.runlib import load


def tilt_deg(q):
    """Tilt of a body's z axis from vertical, from its quaternion w x y z (rows)."""
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))


def owner(m, g):
    """A geom's owner: an object part's object, else its body's name."""
    name = m.geom(g).name
    if "_part" in name:
        return name.rsplit("_part", 1)[0]
    return m.body(m.geom_bodyid[g]).name or name or f"geom{g}"


def touching(run, bowl, t):
    run.pose(t)
    m, d = run.model, run.data
    out = {}
    for c in d.contact[:d.ncon]:
        n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
        for a, b, gb in ((n1, n2, c.geom2), (n2, n1, c.geom1)):
            if a.startswith(bowl + "_part"):
                who = owner(m, gb)
                if who != bowl:
                    out[who] = min(out.get(who, 1.0), float(c.dist))
    return {k: round(v * 1000, 2) for k, v in sorted(out.items())}


def robot_touches(run, t):
    """Contacts of any robot geom (bodies left_*/right_*) with any object at time t: {(robot body, object): dist mm}."""
    run.pose(t)
    m, d = run.model, run.data
    out = {}
    for c in d.contact[:d.ncon]:
        for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            body = m.body(m.geom_bodyid[ga]).name
            other = m.geom(gb).name
            if body.startswith(("left_", "right_")) and "_part" in other:
                k = (body, other.rsplit("_part", 1)[0])
                out[k] = min(out.get(k, 1.0), float(c.dist))
    return {f"{a}~{b}": round(v * 1000, 2) for (a, b), v in sorted(out.items())}


def running(run, t):
    """The commands running at robot time t: [(n, arm/ee, op, reason, line of the agent's code)]."""
    out = []
    for q in run.requests:
        if q["req"].get("op") != "command" or not q["rep"].get("ok"):
            continue
        res = q["rep"].get("result") or {}
        if "t" not in res:
            continue
        t1 = float(res["t"])
        t0 = t1 - float(res.get("duration", 0.0))
        if t0 - 1e-6 <= t <= t1 + 1e-6:
            s = q["req"]["spec"]
            src = (q["req"].get("src") or [[None, None]])[0]
            out.append({"n": q["n"], "who": s.get("ee") or s.get("name") or s.get("target") and "both",
                        "op": s.get("op"), "reason": res.get("reason"), "src": f"{src[0]}:{src[1]}" if src[0] else None,
                        "until": bool(s.get("until")), "line": s.get("line")})
    return out


def episodes(run, bowl, tilt_th, move_mm, gap_s=0.5):
    tt = run.ticks["t"]
    P = run.ticks[f"obj/{bowl}"]
    tilt = tilt_deg(P[:, 3:7])
    xy = P[:, :2]
    z = P[:, 2]
    step = 25                                                       # every 0.1 s
    idx = np.arange(0, len(tt), step)
    moving = []
    for a, b in zip(idx[:-1], idx[1:]):
        if (np.linalg.norm(xy[b] - xy[a]) * 1000 > move_mm / 4 or abs(tilt[b] - tilt[a]) > tilt_th / 4
                or abs(z[b] - z[a]) * 1000 > move_mm / 4):
            moving.append((a, b))
    eps = []
    for a, b in moving:
        if eps and tt[a] - tt[eps[-1][1]] <= gap_s:
            eps[-1][1] = b
        else:
            eps.append([a, b])
    out = []
    for a, b in eps:
        dxy = float(np.linalg.norm(xy[b] - xy[a]) * 1000)
        if dxy < move_mm and abs(tilt[b] - tilt[a]) < tilt_th and abs(z[b] - z[a]) * 1000 < move_mm:
            continue
        out.append({"t0": round(float(tt[a]), 2), "t1": round(float(tt[b]), 2), "moved_xy_mm": round(dxy, 1),
                    "dz_mm": round(float(z[b] - z[a]) * 1000, 1), "tilt_before": round(float(tilt[a]), 1),
                    "tilt_after": round(float(tilt[b]), 1), "max_z_rise_mm": round(float((z[a:b + 1].max() - z[a])
                                                                                         * 1000), 1)})
    return out, tilt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("bowl")
    ap.add_argument("--tilt-deg", type=float, default=5.0)
    ap.add_argument("--move-mm", type=float, default=3.0)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    run = load(a.run)
    eps, tilt = episodes(run, a.bowl, a.tilt_deg, a.move_mm)
    print(f"== {run.tag} {a.bowl}: final tilt {tilt[-1]:.1f} deg, {len(eps)} episodes")
    for e in eps:
        # the first contact of the episode: scan from 0.3 s before it at every tick until something touches
        tt = run.ticks["t"]
        i0, i1 = run.idx(e["t0"] - 0.3), run.idx(e["t1"])
        first = None
        for i in range(i0, i1 + 1, 2):
            c = touching(run, a.bowl, float(tt[i]))
            c = {k: v for k, v in c.items() if k not in ("table",) and not k.startswith("world")}
            if c:
                first = (round(float(tt[i]), 3), c)
                break
        e["first_touch"] = first
        robot_first = None                  # the robot's first contact with any object in the episode's lead-up
        for i in range(run.idx(e["t0"] - 1.0), i1 + 1, 2):
            c = robot_touches(run, float(tt[i]))
            if c:
                robot_first = (round(float(tt[i]), 3), c)
                break
        e["robot_first_touch"] = robot_first
        e["running_at_first_touch"] = running(run, first[0]) if first else running(run, e["t0"])
        samples = {}
        for t in np.linspace(e["t0"], e["t1"], 6):
            samples[round(float(t), 2)] = touching(run, a.bowl, float(t))
        e["touching"] = samples
        print(json.dumps(e, indent=None, default=str))
    if a.json:
        json.dump(eps, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    sys.exit(main())
