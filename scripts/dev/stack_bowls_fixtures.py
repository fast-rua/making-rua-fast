"""Write tests/data/stack_bowls/*.json from ORA itself, at the commit tasks/stack_bowls_ora.py was copied from.

Run once, on 2026-12-04, while a checkout of ORA at that commit existed; the fixtures it wrote are committed and are
what tests/test_stack_bowls.py holds the copy (and the ports beside it) to, with no ORA. It needs ORA only here:

    python scripts/dev/stack_bowls_fixtures.py --ora $ORA_PIN --runs $ROBOT_HOME/agent-runs

- layout.json: for seeds 0-19, ORA's `scenes.build("stack_bowls", seed=, world=sim_cell.DEFAULT_WORLD)` objects
  (names, sizes, materials, start places), each one's `start_quat_xyzw` and colour, and the preset's instruction
  and task facts;
- scoring.json: ORA's `checks.check` and `rubrics.stack_bowls` on (1) the end state of every recorded stack_bowls run
  under --runs whose verdict.json ORA scored (the verdict at the end and the one at r.finish()): the bowls' poses as
  the verdict holds them (what ORA read), the table, and the arms' start (the scene's, `READY_Q`) and end (the joint
  readings of the recorded tick at the verdict's time whose bowl positions are nearest the verdict's: robotd
  records no joint readings with a verdict); and (2) synthetic cases at each
  tolerance's edge. Each recorded case also says whether ORA's parts now are the recorded ones (the five pose parts
  and the rubric exactly; the arms' part, whose end is the nearest tick's, within the recorded rounding);
- ported.json: ORA's parts of a bowl, a bowl upside down and two cups (robotd/robots/yam_station/vessel.py ports
  them; meshes by their points' and faces' sha256), the builder's constants, and the physics cell's front camera,
  table top, field of view, image size, K and pose (robotd/robots/yam_station/scene.py copies them).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tasks import stack_bowls_ora as C  # noqa: E402

SEEDS = range(20)
WHICH = ("verdict", "at_finish", "at_end")          # the verdicts a verdict.json may hold


def load_ora(path: str):
    head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    changed = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], check=True,
                             capture_output=True, text=True).stdout.strip()
    if head != C.ORA_COMMIT or changed:
        raise SystemExit(f"{path}: at {head[:9]}, changes {changed.splitlines()[:3]}; need {C.ORA_COMMIT[:9]}, clean")
    sys.path.insert(0, path)
    from ora.environment.backends.yam import scene as ora_scene
    from ora.environment.backends.yam import scene_look, scene_objects, scenes, sim_cell
    from ora.environment.backends.yam.scenes import checks, rubrics
    return dict(scene=ora_scene, scene_look=scene_look, scene_objects=scene_objects, scenes=scenes,
                sim_cell=sim_cell, checks=checks, rubrics=rubrics)


# ------------------------------------------------------------------------------------------------------- layout
def layout(ora) -> dict:
    preset, world = ora["scenes"].preset(C.NAME), ora["sim_cell"].DEFAULT_WORLD
    seeds = {}
    for seed in SEEDS:
        laid = ora["scenes"].build(C.NAME, seed=seed, world=world)
        seeds[str(seed)] = [{"entry": item, "start_quat_xyzw": list(ora["scene_objects"].start_quat_xyzw(item)),
                             "rgba": ora["scene_look"].MATERIALS[item["material"]]["rgba"]}
                            for item in laid["objects"]]
    return {"table_top_z_m": world["table"]["top_z_m"], "instruction": preset["instruction"], "task": preset["task"],
            "objects": preset["objects"], "seeds": seeds}


# ------------------------------------------------------------------------------------------------------ scoring
def ora_report(ora, poses: dict, table: float, arms, seed: int = 0) -> dict:
    """ORA's check and rubric of the bowls at `poses`, as tasks/stack_bowls.check called them: the world's objects
    are the preset's entries at the seed's start places (which the stack_bowls parts never read), its rest the arms'
    start, no zero error."""
    preset = ora["scenes"].preset(C.NAME)
    laid = {item["name"]: item for item in ora["scenes"].build(C.NAME, seed=seed, world={"table": {"top_z_m": table}})
            ["objects"]}
    world = {"scene": {"name": C.NAME, "seed": seed}, "objects": [laid[item["name"]] for item in preset["objects"]],
             "table": {"top_z_m": table}, "joint_zero_offsets": {arm: [0.0] * 6 for arm in ("left", "right")},
             "rest_q": {arm: q["start"] for arm, q in (arms or {}).items()}}
    physics = {"objects": poses}
    report = ora["checks"].check(world, physics, arms)
    rubric = ora["rubrics"].stack_bowls(preset["task"], ora["checks"].things(world, physics), table)
    return {"parts": report["parts"], "all_held": report["all_held"], "held": report["held"],
            "measured": report["measured"], "rubric": rubric}


def recorded(ora, runs: str) -> tuple[list, list]:
    import numpy as np

    from robotd.core.recorder import load_ticks
    from robotd.robots.yam_station import scene as S
    ready = {arm: [float(v) for v in S.READY_Q[arm]] for arm in S.ARMS}
    cases, skipped = [], []
    for run in sorted(glob.glob(os.path.join(runs, "*", "verdict.json"))):
        run = os.path.dirname(run)
        name = os.path.basename(run)
        record = json.load(open(os.path.join(run, "verdict.json")))
        verdicts = [(which, record[which]["verdict"] if which == "at_finish" else record[which])
                    for which in WHICH if isinstance(record.get(which), dict)]
        verdicts = [(which, v) for which, v in verdicts if isinstance(v, dict) and "ora" in v and "poses" in v]
        # when each was taken (robotd's clock): the end's after its settling, the finish's at r.finish()
        at_finish = (record.get("at_finish") or {}).get("t")
        when = {"verdict": at_finish if record.get("verdict_from") == "finish" else record.get("t"),
                "at_finish": at_finish, "at_end": record.get("t")}
        if not verdicts:
            continue                                    # another task, or not scored by ORA
        try:
            meta = json.load(open(os.path.join(run, "robotd", "run.json")))
            ticks = load_ticks(os.path.join(run, "robotd"))
        except Exception as e:                          # noqa: BLE001 -- no robotd record: the arms' inputs are gone
            skipped.append(f"{name}: no robotd record ({e})")
            continue
        seed, table = int(meta["task"]["seed"]), float(meta["scene"]["table_top_z"])
        index = {joint: k for k, joint in enumerate(meta["joints"])}
        for which, v in verdicts:
            poses = v["poses"]
            off = np.max([np.abs(ticks[f"obj/{bowl}"][:, :3] - np.asarray(pose[:3])).max(axis=1)
                          for bowl, pose in poses.items()], axis=0)
            # the tick at the verdict's time (within three of robotd's 4 ms ticks) whose bowls are nearest the
            # verdict's: bowls at rest match many ticks, the arms only those at that time
            near = np.abs(ticks["t"] - when[which]) <= 0.0125 if when.get(which) is not None else \
                np.zeros(len(off), bool)
            if not near.any():
                skipped.append(f"{name}:{which}: no tick at its time {when.get(which)}")
                continue
            i = int(np.flatnonzero(near)[off[near].argmin()])
            arms = {arm: {"start": ready[arm],
                          "end": [float(ticks["q"][i, index[joint]]) for joint in meta["arm_joints"][arm]]}
                    for arm in ("left", "right")}
            got = ora_report(ora, poses, table, arms, seed)
            same = {"pose_parts": got["parts"][:5] == v["parts"][:5], "rubric": got["rubric"] == v["rubric"],
                    "arms_back_held": got["parts"][5]["held"] == v["parts"][5]["held"],
                    "arms_back_value_off": abs(got["parts"][5]["value"] - v["parts"][5]["value"]),
                    "held": got["held"] == v["held"] and got["measured"] == v["measured"]}
            cases.append({"name": f"{name}:{which}", "kind": "recorded", "seed": seed, "table_top_z": table,
                          "poses": poses, "arms": arms,
                          "arms_end_from": {"tick_t": float(ticks["t"][i]), "bowls_off_m": float(off[i])},
                          "recorded": same, "ora": got})
    return cases, skipped


def _quat_x(deg: float) -> list:
    half = math.radians(deg) / 2
    return [math.sin(half), 0.0, 0.0, math.cos(half)]


def synthetic(ora) -> list:
    item = ora["scenes"].preset(C.NAME)["objects"][0]
    half, step = item["height_m"] / 2, ora["scene_objects"].nesting_step_m(item)
    ready = [0.0, 1.0, 0.9, -0.5, 0.0, 0.0]
    still = {arm: {"start": list(ready), "end": list(ready)} for arm in ("left", "right")}
    x, y, flat = 0.30, 0.0, [0.0, 0.0, 0.0, 1.0]

    def stack(**moved):
        """orange on the table at (x, y), blue nested in it, white in blue; `moved`: a bowl's pose instead."""
        poses = {"orange_bowl": [x, y, half, *flat], "blue_bowl": [x, y, half + step, *flat],
                 "white_bowl": [x, y, half + 2 * step, *flat]}
        return {**poses, **moved}

    laid = {item["name"]: [*item["position_m"][:2], item["position_m"][2] + 0.093, *flat]
            for item in ora["scenes"].build(C.NAME, seed=0, world=ora["sim_cell"].DEFAULT_WORLD)["objects"]}

    def arm_off(rad):
        end = list(ready)
        end[1] += rad
        return {"left": {"start": list(ready), "end": end}, "right": {"start": list(ready), "end": list(ready)}}

    top = half + 2 * step
    cases = {
        "untouched seed 0": (laid, still),
        "untouched seed 0, no action ran": (laid, {}),
        "untouched seed 0, arms not measured": (laid, None),
        "stacked exactly": (stack(), still),
        "centred: white 9.9 mm off blue": (stack(white_bowl=[x + 0.0099, y, top, *flat]), still),
        "centred: white 10.1 mm off blue": (stack(white_bowl=[x + 0.0101, y, top, *flat]), still),
        "centred: white 7 mm off along y and x": (stack(white_bowl=[x + 0.007, y - 0.007, top, *flat]), still),
        "rise: white 4.9 mm high": (stack(white_bowl=[x, y, top + 0.0049, *flat]), still),
        "rise: white 5.1 mm high": (stack(white_bowl=[x, y, top + 0.0051, *flat]), still),
        "rise: blue 4.9 mm low": (stack(blue_bowl=[x, y, half + step - 0.0049, *flat]), still),
        "rise: blue 5.1 mm low": (stack(blue_bowl=[x, y, half + step - 0.0051, *flat]), still),
        "upright: white leans 9.9 degrees": (stack(white_bowl=[x, y, top, *_quat_x(9.9)]), still),
        "upright: white leans 10.1 degrees": (stack(white_bowl=[x, y, top, *_quat_x(10.1)]), still),
        "base flat: orange leans 2.9 degrees": (stack(orange_bowl=[x, y, half, *_quat_x(2.9)]), still),
        "base flat: orange leans 3.1 degrees": (stack(orange_bowl=[x, y, half, *_quat_x(3.1)]), still),
        "base flat: the stack 4.9 mm over the table": ({k: [p[0], p[1], p[2] + 0.0049, *p[3:]]
                                                       for k, p in stack().items()}, still),
        "base flat: the stack 5.1 mm over the table": ({k: [p[0], p[1], p[2] + 0.0051, *p[3:]]
                                                       for k, p in stack().items()}, still),
        "a tipped bowl on its side apart": (stack(white_bowl=[x, 0.15, item["rim_radius_m"], *_quat_x(90.0)]),
                                            still),
        "a bowl upside down apart": (stack(white_bowl=[x, 0.15, half, *_quat_x(180.0)]), still),
        "a bowl upside down on the stack": (stack(white_bowl=[x, y, top, *_quat_x(180.0)]), still),
        "arms: a joint 0.099 rad off": (stack(), arm_off(0.099)),
        "arms: a joint 0.101 rad off": (stack(), arm_off(0.101)),
        "arms: a joint 0.3 rad off the other way": (stack(), arm_off(-0.3)),
        "two stacked, one apart": (stack(white_bowl=[x, 0.15, half, *flat]), still),
        "white leaning on the stack's rim": (stack(white_bowl=[x + 0.045, y, half + 0.03, *_quat_x(25.0)]), still),
        "blue leaning on orange's rim, white apart": (stack(blue_bowl=[x + 0.045, y, half + 0.02, *_quat_x(25.0)],
                                                            white_bowl=[x, 0.15, half, *flat]), still),
        "two bowls level side by side under one": ({"orange_bowl": [x, y, half, *flat],
                                                    "blue_bowl": [x, 0.1, half, *flat],
                                                    "white_bowl": [x, y, half + step, *flat]}, still),
    }
    return [{"name": name, "kind": "synthetic", "seed": 0, "table_top_z": 0.0, "poses": poses, "arms": arms,
             "ora": ora_report(ora, poses, 0.0, arms)} for name, (poses, arms) in cases.items()]


# ------------------------------------------------------------------------------------------------------ ported
def _part(p) -> dict:
    mesh = None
    if p.mesh is not None:
        text = json.dumps({"vertices": p.mesh.vertices, "faces": p.mesh.faces})
        mesh = {"vertices": len(p.mesh.vertices), "faces": len(p.mesh.faces),
                "sha256": hashlib.sha256(text.encode()).hexdigest()}
    return {"kind": p.kind, "size": list(p.size), "pos": list(p.pos), "quat": list(p.quat), "seen": p.seen,
            "collides": p.collides, "mass_share": p.mass_share, "wall": p.wall, "friction": p.friction, "mesh": mesh}


def ported(ora) -> dict:
    so, scenes, sim_cell = ora["scene_objects"], ora["scenes"], ora["sim_cell"]
    bowl = {item["name"]: item for item in scenes.preset(C.NAME)["objects"]}["white_bowl"]
    items = {"bowl": bowl, "bowl upside down": {**bowl, "upside_down": True},
             "cup 1": scenes.preset("nesting_cups")["objects"][0], "cup 2": scenes.preset("nesting_cups")["objects"][1]}
    front = sim_cell.DEFAULT_WORLD["fixed_cameras"]["front"]
    top = sim_cell.DEFAULT_WORLD["table"]["top_z_m"]
    raised = {**front, "position_m": [*front["position_m"][:2], front["position_m"][2] - top],
              "look_at_m": [*front["look_at_m"][:2], front["look_at_m"][2] - top]}
    width, height = ora["scene"].SIM_IMAGE_SIZE
    return {"vessels": {label: {"item": item, "parts": [_part(p) for p in so.parts(item)],
                                "nesting_step_m": so.nesting_step_m(item)} for label, item in items.items()},
            "constants": {name: getattr(so, name) for name in ("SECTORS_SEEN", "WALL_WEDGES", "RIM_CAPSULES",
                                                               "WALL_ABOVE_BASE_M", "VESSEL_FRICTION", "HIDDEN_GROUP",
                                                               "WALL_CONTYPE", "WALL_CONAFFINITY")},
            "front_camera": {"spec": front, "table_top_z_m": top, "raised": raised,
                             "fovy_deg": ora["scene"].SIM_FOVY_DEG["fixed"], "size_px": [width, height],
                             "K": ora["scene"].camera_intrinsic(ora["scene"].SIM_FOVY_DEG["fixed"], width, height),
                             "T": sim_cell.fixed_camera_pose(raised).tolist()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ora", default=os.environ.get("ORA_PIN"), help="a clean checkout of ORA at ORA_COMMIT")
    ap.add_argument("--runs", default=os.path.join(os.environ.get("ROBOT_HOME", "~/robot-cell"), "agent-runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "tests", "data", "stack_bowls"))
    a = ap.parse_args()
    if not a.ora:
        raise SystemExit("--ora (or $ORA_PIN): a checkout of ORA at " + C.ORA_COMMIT[:9])
    ora = load_ora(os.path.abspath(os.path.expanduser(a.ora)))
    head = {"ora_commit": C.ORA_COMMIT, "written_by": "scripts/dev/stack_bowls_fixtures.py"}
    os.makedirs(a.out, exist_ok=True)
    rec, skipped = recorded(ora, os.path.expanduser(a.runs))
    syn = synthetic(ora)
    out = {"layout.json": {**head, **layout(ora)}, "scoring.json": {**head, "cases": rec + syn},
           "ported.json": {**head, **ported(ora)}}
    for name, data in out.items():
        with open(os.path.join(a.out, name), "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
    differ = [c["name"] for c in rec if not (c["recorded"]["pose_parts"] and c["recorded"]["rubric"]
                                             and c["recorded"]["arms_back_held"] and c["recorded"]["held"]
                                             and c["recorded"]["arms_back_value_off"] <= 1e-4)]
    print(f"layout: {len(SEEDS)} seeds; scoring: {len(rec)} recorded verdicts from "
          f"{len({c['name'].split(':')[0] for c in rec})} runs, {len(syn)} synthetic; recorded verdicts ORA does not "
          f"read the same now: {differ or 'none'}; worst tick match "
          f"{max((c['arms_end_from']['bowls_off_m'] for c in rec), default=0):.3g} m, worst arms_back value off "
          f"{max((c['recorded']['arms_back_value_off'] for c in rec), default=0):.3g} rad; "
          f"skipped: {skipped or 'none'}")


if __name__ == "__main__":
    main()
