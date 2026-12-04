"""Every gripper command of recorded stack_bowls runs, placed against the bowls' true poses (offline analysis).

For each gripper command: the arm, its width/speed/force, the width it started from (closing or opening), how it
ended (robotd's reason, width). At its start: the TCP and both fingertips (the pad faces' lower ends: TCP +- w/2
along the jaw axis, 2 mm past the TCP along the tool axis) in the nearest bowl's frame (radius from its axis,
height above its base), the jaw axis's angle to that bowl's radial direction, the bowl's tilt. At its end: the pads'
contacts and the pads' distance to the bowl. The bowl's movement before (since the arm's previous gripper command)
and during the close; whether it rose with the gripper afterwards. The arm's last motion before it: the commanded
TCP position against the one reached (robotd's result) and the one at the close's start (true kinematics).

    python scripts/diag/closes.py RUN_DIR [...] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from robotd.robots.yam_station import scene as S
from scripts.diag.runlib import FINGERTIP_BELOW_TCP, commands, in_bowl, load

CLOSE_BELOW_W = 0.08


def last_motion(run, arm, t0):
    """The arm's last motion command that ended at or before t0: (spec, result)."""
    best = None
    for q, s, res in commands(run):
        if res is None or s.get("op") not in ("move_to", "follow", "move_at"):
            continue
        if s.get("ee") != arm and not (isinstance(s.get("target"), dict) and arm in s["target"]):
            continue
        if res["t"] <= t0 + 1e-6:
            best = (q, s, res)
    return best


def commanded_position(spec, arm):
    if spec.get("op") == "move_to" and spec.get("joints") is None and spec.get("target") is not None:
        tgt = spec["target"][arm] if isinstance(spec["target"], dict) else spec["target"]
        T = np.asarray(tgt, float)
        if T.shape == (4, 4) and spec.get("frame", "world") == "world" and spec.get("tcp") is None:
            return T[:3, 3]
    if spec.get("op") == "follow" and spec.get("joints") is None and not spec.get("relative"):
        pts = spec.get("points")
        T = np.asarray(pts[-1], float)
        if T.shape == (4, 4) and spec.get("tcp") is None:
            return T[:3, 3]
    return None


def nearest_bowl(run, p, t):
    """The bowl point p is at: among bowls whose axis is within its rim + 30 mm of p, the highest whose base is below
    p (the top of a stack under the fingers); else the one whose axis is nearest."""
    near, best = [], None
    for b in run.bowls:
        r, h, tilt, radial = in_bowl(run, b, p, t)
        if best is None or r < best[1]:
            best = (b, r, h, tilt, radial)
        if r < run.bowls[b].rim + 0.03 and h > -0.005:
            near.append((run.obj(b, t)[2, 3], (b, r, h, tilt, radial)))
    return max(near, key=lambda x: x[0])[1] if near else best


def material_between(run, t, a, b_pt, heights=np.linspace(0.0, 0.015, 7), n=60):
    """Whether bowl material (a wall at its height, or a floor) lies on the segment a..b_pt (world), repeated at the
    given heights above it: [(bowl, kind)] for each bowl it crosses."""
    hits = set()
    for name, bowl in run.bowls.items():
        T = run.obj(name, t)
        for dz in heights:
            for s in np.linspace(0.0, 1.0, n):
                p = a + s * (b_pt - a) + np.array([0, 0, dz])
                loc = T[:3, :3].T @ (p - T[:3, 3])
                r, h = np.hypot(loc[0], loc[1]), loc[2] + bowl.height / 2
                if 0.001 <= h <= bowl.height and bowl.inner_r(h) <= r <= bowl.outer_r(h):
                    hits.add((name, "wall"))
                elif 0.0 <= h <= bowl.floor and r <= bowl.base:
                    hits.add((name, "floor"))
    return sorted(hits)


def analyse(run):
    rows = []
    prev_end = {}
    grip = [(q, s, res) for q, s, res in commands(run) if s.get("op") == "gripper"]
    for k, (q, s, res) in enumerate(grip):
        arm = s["name"]
        t0 = float(q["t0"])
        if res is None:
            rows.append({"n": q["n"], "arm": arm, "error": q["rep"]["error"]["message"]})
            continue
        t1 = float(res["t"])
        t0 = t1 - float(res["duration"])
        w0 = run.width(arm, t0)
        row = {"n": q["n"], "t0": round(t0, 3), "t1": round(t1, 3), "arm": arm, "width": s["width"],
               "speed": s.get("speed"), "force": s.get("force"), "w0": round(w0, 4),
               "dir": "close" if s["width"] < w0 - 0.001 else ("open" if s["width"] > w0 + 0.001 else "hold"),
               "reason": res["reason"], "status": res["status"], "w1": round(float(res.get("width", np.nan)), 4),
               "empty": res.get("empty")}
        run.pose(t0)
        T = run.tcp(arm)
        b, r, h, tilt, radial = nearest_bowl(run, T[:3, 3], t0)
        bowl = run.bowls[b]
        jaw = T[:3, 1]
        jaw_h = jaw - np.dot(jaw, run.obj(b, t0)[:3, 2]) * run.obj(b, t0)[:3, 2]
        ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(jaw_h / max(np.linalg.norm(jaw_h), 1e-9), radial)), 0,
                                                 1))))
        tips = {}
        for side, sign in (("L", 1.0), ("R", -1.0)):
            p = T[:3, 3] + sign * w0 / 2 * jaw + FINGERTIP_BELOW_TCP * T[:3, 2]
            rr, hh, _, _ = in_bowl(run, b, p, t0)
            tips[side] = (round(rr * 1000, 1), round(hh * 1000, 1))
        row.update({"bowl": b, "tcp_r_mm": round(r * 1000, 1), "tcp_h_mm": round(h * 1000, 1),
                    "tool_down_deg": round(float(np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1)))), 1),
                    "jaw_vs_radial_deg": round(ang, 1), "tips_r_h_mm": tips, "bowl_tilt_deg": round(tilt, 1),
                    "wall_outer_r_at_tip_mm": round(float(bowl.outer_r(h)) * 1000, 1),
                    "tcp_world": [round(float(v), 4) for v in T[:3, 3]],
                    "bowl_world": [round(float(v), 4) for v in run.obj(b, t0)[:3, 3]]})
        tip0 = T[:3, 3] + FINGERTIP_BELOW_TCP * T[:3, 2]
        if row["dir"] == "close":       # what the pad faces sweep as they close: between the tips, tip pad high
            row["between_jaws"] = material_between(run, t0, tip0 + w0 / 2 * jaw, tip0 - w0 / 2 * jaw)
        elif row["dir"] == "open":      # what the pads' backs sweep as they open (12 mm deep pads)
            reach = s["width"] / 2 + 2 * S.PAD_HALF_T
            row["between_jaws"] = (material_between(run, t0, tip0 + reach * jaw, tip0 + (w0 / 2) * jaw)
                                   + material_between(run, t0, tip0 - reach * jaw, tip0 - (w0 / 2) * jaw))
        near = [nb for nb in run.bowls
                if np.linalg.norm(run.obj(nb, t0)[:2, 3] - T[:2, 3]) < run.bowls[nb].rim + 0.025]
        tip_z = min(float((T[:3, 3] + sg * w0 / 2 * jaw + FINGERTIP_BELOW_TCP * T[:3, 2])[2]) for sg in (1, -1))
        tops = []
        for nb in near:                 # the highest point of each near bowl, upright or not (world)
            Tb, bb = run.obj(nb, t0), run.bowls[nb]
            c = abs(float(Tb[2, 2]))
            tops.append(float(Tb[2, 3]) + bb.height / 2 * c + bb.rim * np.sqrt(max(0.0, 1 - c * c)))
        row["tips_above_bowl_top_mm"] = round((tip_z - max(tops)) * 1000, 1) if tops else None
        places = []                     # the near bowls' places: a stack is one place
        for nb in near:
            xy = run.obj(nb, t0)[:2, 3]
            if all(np.linalg.norm(xy - q_) > 0.02 for q_ in places):
                places.append(xy)
        row["bowls_within_rim_25mm"] = near
        row["places_within_rim_25mm"] = len(places)
        # the bowl's movement before and during
        tp = prev_end.get(arm, 0.0)
        p_before = run.obj(b, tp)[:3, 3]
        p0 = run.obj(b, t0)[:3, 3]
        p1 = run.obj(b, t1)[:3, 3]
        row["bowl_moved_before_mm"] = round(float(np.linalg.norm((p0 - p_before)[:2])) * 1000, 1)
        row["bowl_moved_during_mm"] = round(float(np.linalg.norm((p1 - p0)[:2])) * 1000, 1)
        # at the end: contacts and distance
        run.pose(t1)
        row["contacts_end"] = sorted({c[1].rsplit("_part", 1)[0] for c in run.pad_contacts(arm)})
        row["pad_dist_end_mm"] = round(run.pad_distance(arm, b) * 1000, 1)
        # afterwards: did the bowl rise with the gripper before the arm's next gripper command
        t_next = float(grip[k + 1][0]["t0"]) if k + 1 < len(grip) else run.ticks["t"][-1]
        for j in range(k + 1, len(grip)):
            if grip[j][1]["name"] == arm:
                t_next = float(grip[j][0]["t0"])
                break
        i1, i2 = run.idx(t1), run.idx(t_next)
        z = run.ticks[f"obj/{b}"][i1:i2 + 1, 2]
        row["bowl_rise_after_mm"] = round(float(z.max() - z[0]) * 1000, 1) if len(z) else 0.0
        # the TCP's rise over the same span (true kinematics, every 25th tick), the bowl's at the TCP's highest, and
        # the bowl's largest tilt: lifted without the bowl (slipped), or never lifted
        tz, steps = [], range(i1, i2 + 1, 25)
        for i in steps:
            run.pose(float(run.ticks["t"][i]))
            tz.append(float(run.tcp(arm)[2, 3]))
        if tz:
            top = int(np.argmax(tz))
            row["tcp_rise_after_mm"] = round((max(tz) - tz[0]) * 1000, 1)
            row["bowl_rise_at_tcp_top_mm"] = round(float(z[min(top * 25, len(z) - 1)] - z[0]) * 1000, 1)
            q = run.ticks[f"obj/{b}"][i1:i2 + 1, 3:7]
            row["bowl_tilt_max_after_deg"] = round(float(np.degrees(np.arccos(np.clip(
                (1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)), -1, 1))).max()), 1) if len(q) else 0.0
        # the arm's last motion: commanded vs reached
        lm = last_motion(run, arm, t0)
        if lm is not None:
            lq, ls, lres = lm
            cmd = commanded_position(ls, arm)
            at = lres.get("at", {}).get("T", {}).get(arm)
            row["motion"] = {"n": lq["n"], "op": ls["op"], "reason": lres["reason"], "line": ls.get("line"),
                             "until": bool(ls.get("until")), "free": ls.get("free"),
                             "gap_to_close_s": round(t0 - float(lres["t"]), 3)}
            if cmd is not None:
                row["motion"]["cmd"] = [round(float(v), 4) for v in cmd]
                if at is not None:
                    e = np.asarray(at, float)[:3, 3] - cmd
                    row["motion"]["at_minus_cmd_mm"] = [round(float(v) * 1000, 1) for v in e]
                e0 = T[:3, 3] - cmd
                row["motion"]["close_start_minus_cmd_mm"] = [round(float(v) * 1000, 1) for v in e0]
                cr, ch, _, _ = in_bowl(run, b, cmd, t0)
                row["motion"]["cmd_in_bowl_r_h_mm"] = [round(cr * 1000, 1), round(ch * 1000, 1)]
        prev_end[arm] = t1
        rows.append(row)
    return rows


KNOCK_MOVE_M, KNOCK_TILT_DEG = 0.008, 10.0
AIR_ABOVE_RIM_MM = 30.0                 # jaws this far over the nearest bowl's top (or, with no bowl near, a TCP
AIR_Z_M = 0.075                         # this high over the table: a three-bowl stack is 56 mm) shape in the air
LIFT_MM = 20.0


def classify(rows):
    """Each gripper command's role, from the arm's state before it: an outside grasp (closing on nothing held), an
    inside grasp (opening from closed jaws, pads' backs out against a wall), a release (closing what an inside grasp
    held, opening what an outside one held), a pre-shape (jaws closed in the air before an inside grasp), a plain
    open; for grasps the outcome (held and lifted, held, missed) and, for a miss, where the fingers were."""
    holding = {}
    for i, r in enumerate(rows):
        if "error" in r:
            continue
        arm = r["arm"]
        held = holding.get(arm)
        # on something: stalled, or kept from its target by more than a millimetre with a pad in contact (a close
        # that ends within robotd's STALL_GAP of its target reads "reached" though the jaws are on a wall)
        kept = (r["w1"] - r["width"] if r["dir"] == "close" else r["width"] - r["w1"]) > 0.001
        touched = r["reason"] == "stalled" or (r["pad_dist_end_mm"] <= 0.5 and kept)
        nxt = next((x for x in rows[i + 1:] if "error" not in x and x["arm"] == arm), None)
        above = r["tips_above_bowl_top_mm"]
        prev = next((x for x in reversed(rows[:i]) if "error" not in x and x["arm"] == arm), None)
        after_miss = (prev is not None and prev.get("outcome") in ("missed", "held_not_lifted")
                      and prev["role"] in ("grasp_inside", "grasp_outside"))
        if r["dir"] == "hold":
            role = "noop"
        elif (above is not None and above > AIR_ABOVE_RIM_MM) or (above is None and r["tcp_world"][2] > AIR_Z_M):
            role = "air"                # nowhere near a bowl: shaping the jaws on the way
        elif after_miss and ((r["dir"] == "close" and prev["role"] == "grasp_inside" and r["width"] <= 0.002)
                             or (r["dir"] == "open" and prev["role"] == "grasp_outside")):
            role = "reset"              # undoing a grasp that held nothing
        elif r["dir"] == "close" and held == "inside":
            role = "release_inside"
        elif r["dir"] == "open" and held == "outside":
            role = "release_outside"
        elif r["dir"] == "close":
            preshape = (r["width"] <= 0.002 and not touched and nxt is not None and nxt["dir"] == "open"
                        and above is not None and above > 10.0)
            role = "preshape" if preshape else "grasp_outside"
        elif r["w0"] < 0.006 and (r["speed"] is not None or r["force"] is not None
                                  or (above is not None and above < 10.0)):
            role = "grasp_inside"
        else:
            role = "open"
        r["role"] = role
        if role.startswith("grasp"):
            r["outcome"] = ("held_lifted" if touched and r["bowl_rise_after_mm"] >= LIFT_MM else
                            "held_not_lifted" if touched else "missed")
            if r["outcome"] != "held_lifted":
                r["miss"] = miss_category(r)
            holding[arm] = ("outside" if role == "grasp_outside" else "inside") if touched else None
        elif role.startswith("release") or role in ("open", "preshape", "reset"):
            holding[arm] = None
    return rows


RIM_LIP_MM = 3.0                        # pads on no more than the top 3 mm of the bowl (its rounded rim): too high
GRIPPER_KP_PER_PAD = 1000.0             # robotd's finger stiffness (scene.GRIPPER_KP), N/m per pad
TANGENTIAL_DEG = 45.0


def miss_category(r):
    """Why a grasp did not lift its bowl, the first that applies:

    - knocked: the bowl had moved more than 8 mm since the arm's previous gripper command, or was tilted over 10 deg;
    - too_high: the lowest fingertip less than RIM_LIP_MM under the top of the bowl (or stack) under the jaws;
    - nothing of a bowl between the jaws as they started: between_bowls (two places within rim + 25 mm of the TCP),
      lateral_offset (one), empty_spot (none);
    - material between the jaws: target_too_wide (the jaws stopped at the width asked, short of the material),
      weak_squeeze (pads on it, robotd 'reached': the width asked was within 1.5 mm a finger of the material's, so
      the squeeze is the finger stiffness times that overlap, not force=), tangential_pinch (an outside pinch with
      the closing line more than 45 deg off the wall's radial: the curved wall is squeezed out sideways),
      slipped (held, stalled, not lifted)."""
    if r["bowl_tilt_deg"] > KNOCK_TILT_DEG or r["bowl_moved_before_mm"] > KNOCK_MOVE_M * 1000:
        return "knocked"
    if r["tips_above_bowl_top_mm"] is not None and r["tips_above_bowl_top_mm"] > -RIM_LIP_MM:
        return "too_high"
    if not r["between_jaws"]:
        if r["places_within_rim_25mm"] >= 2:
            return "between_bowls"
        if r["places_within_rim_25mm"]:
            return "lateral_offset"
        return "empty_spot"
    touching = r["pad_dist_end_mm"] <= 0.5
    if not touching:
        return "target_too_wide"
    if r["role"] == "grasp_outside" and r["jaw_vs_radial_deg"] > TANGENTIAL_DEG \
            and r["tcp_r_mm"] > 0.5 * r["wall_outer_r_at_tip_mm"]:
        return "tangential_pinch"
    if r["reason"] != "stalled":
        return "weak_squeeze"
    return "slipped"


def task_terms(rows):
    """The caller's terms: a close is a gripper command to a width under 0.08; held = robotd 'stalled', to_width =
    'reached'. Also the truth at its end (a pad within 0.5 mm of the bowl) and the squeeze robotd held with: the force
    asked when stalled, else the finger stiffness times the gap left to the width asked (per pad)."""
    for r in rows:
        if "error" in r:
            continue
        r["task_close"] = r["width"] < 0.08
        r["task_label"] = "held" if r["reason"] == "stalled" else "to_width"
        r["pad_on_bowl_end"] = r["pad_dist_end_mm"] <= 0.5
        f = r["force"] if r["force"] is not None else 50.0
        gap = abs(r["w1"] - r["width"]) / 2
        r["squeeze_n_est"] = round(float(f if r["reason"] == "stalled" else min(f, GRIPPER_KP_PER_PAD * gap)), 2)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = {}
    for path in a.runs:
        run = load(path)
        rows = task_terms(classify(analyse(run)))
        out[run.tag] = rows
        print(f"== {run.tag} (seed {run.seed})")
        for r in rows:
            if "error" in r:
                continue
            mo = r.get("motion", {})
            print(f"{r.get('role','?')[:14]:14s} {r.get('outcome',''):15s} {r.get('miss',''):21s} "
                  f"n{r['n']:5d} t{r['t0']:7.1f} {r['arm'][0]} {r['dir']:5s} w{r['width']:.3f} v{r['speed']} "
                  f"f{r['force']} w0={r['w0']:.3f} -> {r['reason']:7s} w1={r['w1']:.4f} | {r['bowl'][:6]} "
                  f"r{r['tcp_r_mm']:5.1f} h{r['tcp_h_mm']:5.1f} jaw{r['jaw_vs_radial_deg']:4.0f} "
                  f"tips{r['tips_r_h_mm']} tilt{r['bowl_tilt_deg']:4.0f} | mvB{r['bowl_moved_before_mm']:5.1f} "
                  f"mvD{r['bowl_moved_during_mm']:4.1f} rise{r['bowl_rise_after_mm']:5.0f} "
                  f"cont{r['contacts_end']} d{r['pad_dist_end_mm']} btw{r.get('between_jaws')} | {mo.get('op')} "
                  f"{mo.get('reason')} cmd_rh{mo.get('cmd_in_bowl_r_h_mm')} at-cmd{mo.get('at_minus_cmd_mm')} "
                  f"c0-cmd{mo.get('close_start_minus_cmd_mm')}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
