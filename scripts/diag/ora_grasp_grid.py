"""The scripted bowl grasp of scripts/diag/grasp_grid.py in ORA's physics cell, with ORA's own code and interpreter
(offline; the experimenter reads the truth, no policy runs).

Run with ORA's YAM interpreter and an ORA checkout on PYTHONPATH (read-only):

    PYTHONPATH=$ORA MUJOCO_GL=egl $YAM_PYTHON scripts/diag/ora_grasp_grid.py --out OUT_DIR \
        [--plans PLANS.json] [--seeds 0,1,2] [--kinds wall,across] [--laws 0.02:15,...] [--offsets 0,5,5p]
        [--compensate]

As ORA's own scripted episodes run it (tests/ora/environment/backends/yam/test_physics_episode.py; the settle
A/B tests/support/cell/rim_grasp_ab.py on ORA branch yuanbo/end-correction-D-keep): a private simulated cell with
physics in OUT_DIR/cell (its truth ORA's default world, model error included; its calibration the truth), the
stack_bowls scene laid with the seed, and one YamSession (rig_mode on, auto-approved) per attempt: motion_action_v3
proposals through YamSession.execute, set_gripper as ORA closes (grippers.ramp, force control, the stall rule, the
hold squeeze). The physics world runs against the wall clock and takes the machine's physics lock itself (it refuses
beside the real cell).

The grasp: the same kinds, depth, heights and speeds as grasp_grid.py (ORA's rim_grasp_ab: GRASP_DEPTH_M, PRE_GRASP_M,
LIFT_M, ROSE_M, RIM_TURNS_DEG), from the bowl's true pose in this world, trying first the turn grasp_grid.py used
(--plans). A close law (speed, force) is set by ORA's own constants in this process before the session starts:
GRIPPER_CLOSE_SPEED_M_S is per finger in ORA, so it is set to half the opening's speed grasp_grid.py gives
r.gripper; GRIPPER_FORCE_LIMIT_N to the force; GRIPPER_TICKS raised so a slow close can cross the whole travel.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

GRASP_DEPTH_M = 0.010
PRE_GRASP_M = 0.06
LIFT_M = 0.05
ROSE_M = 0.02          # the bowl rose with the gripper (ORA's 50 mm lift ends ~12 mm short)
RIM_TURNS_DEG = (0.0, 180.0, 90.0, -90.0, 45.0, -45.0, 135.0, -135.0)
COMPENSATE = False             # --compensate: the descent corrected once by the error it ended at (a hand-made settle
                               # compensation, so the fingers reach the grasp the fork's arm reaches)
FORK_TABLE_DZ = 0.093          # the fork lays ORA's scene raised by this (its table top on the bases' plane)

CONFIG = """schema: ora.cell-config.v1
cell_id: gd-grasp-grid
robot:
  environment: yam
  model: yam_station_linear_4310_d405
  sim: {physics: true}
  buses: {left: sim_left, right: sim_right}
cameras:
  overhead:    {serial: "sim-overhead", mount: fixed_world}
  front:       {serial: "sim-front", mount: fixed_world}
  wrist_left:  {serial: "sim-wrist-left", mount: end_effector}
  wrist_right: {serial: "sim-wrist-right", mount: end_effector}
calibration: CALIBRATION
safety:
  operator_present_required: true
"""


def make_cell(root: Path) -> Path:
    """A private simulated physics cell under root: its config, state directory and the truth as calibration. The
    cell's lock, approvals and alerts are pointed into its state directory before ora.cell is imported."""
    root.mkdir(parents=True, exist_ok=True)
    path, state = root / "cell.yaml", root / "cell.sim"
    state.mkdir(exist_ok=True)
    for name, leaf in {"ORA_CELL_LOCK": "cell.lock", "ORA_CELL_APPROVALS": "approvals",
                       "ORA_CELL_ALERTS": "alerts.json"}.items():
        os.environ.setdefault(name, str(state / leaf))
    if not path.exists():
        path.write_text(CONFIG.replace("CALIBRATION", str(root / "calibration.json")))
    from ora.cell import calibration as cell_calibration
    from ora.cell import config as cell_config
    from ora.environment.backends.yam.sim_cell import SimState, truth_calibration
    config = cell_config.load(path)
    if not config.calibration_path.exists():
        cell_calibration.save(config.calibration_path, truth_calibration(SimState(config.sim_state).world()))
    return path


def _down(jaw_rad: float) -> list:
    """ORA's TCP straight down, its closing line (public x) along jaw_rad (rim_grasp_ab._down)."""
    from scipy.spatial.transform import Rotation
    return (Rotation.from_euler("z", jaw_rad) * Rotation.from_quat([1.0, 0.0, 0.0, 0.0])).as_quat().tolist()


def _act(session, action: str, arguments: dict) -> dict:
    return session.execute({"schema": "ora-motion-action.v3", "observation_id": "o",
                            "action_id": f"action-{session.action_sequence}", "bound_observation_sha256": "0" * 64,
                            "action": action, "arguments": arguments})


def _truth(session) -> dict:
    return session.rig.adapter.world().snapshot()["objects"]


def _true_tcp(session, arm: str) -> np.ndarray:
    """The TCP site's true position in yam_station_world: the physics model posed at the world's qpos, moved by the
    offset between the model's frame and the world's, read off an object (its body's position in the model against
    the world's snapshot of it; the station's MJCF is in the left base's frame)."""
    import mujoco
    from ora.environment.controllers import yam_station as Y
    world = session.rig.adapter.world()
    data = mujoco.MjData(world.model)
    data.qpos[:] = world.pose_for_render()[0]
    mujoco.mj_kinematics(world.model, data)
    objects = world.snapshot()["objects"]
    name = next(iter(objects))
    offset = np.asarray(objects[name][:3], float) - np.array(data.body(f"ora_object_{name}").xpos, float)
    return np.array(data.site(Y.TCP_SITES[arm]).xpos, float) + offset


def _plan(session, arm: str, item: dict, pose: list, kind: str, first_turn: float | None) -> dict | None:
    """rim_grasp_ab._rim_grasp with main's kinematics, the fork's turn tried first."""
    from scipy.spatial.transform import Rotation
    from ora.environment.backends.yam.kinematics import pose_matrix
    from ora.environment.controllers import yam_station as Y
    rim, base, height, wall = (float(item[k]) for k in ("rim_radius_m", "base_radius_m", "height_m", "wall_m"))
    up = height - GRASP_DEPTH_M
    radius = base + (rim - base) / height * up - wall / 2.0
    centre, turn = np.asarray(pose[:3], float), Rotation.from_quat(pose[3:])
    toward = math.atan2(Y.BASE_IN_WORLD_XYZ_M[arm][1] - centre[1], Y.BASE_IN_WORLD_XYZ_M[arm][0] - centre[0])
    kin, home = session.kinematics, session.rig.arm_q(arm)
    turns = ([first_turn] if first_turn is not None else []) + [d for d in RIM_TURNS_DEG if d != first_turn]
    found = None
    for degrees in turns:
        angle = toward + math.radians(degrees)
        local = turn.inv().apply([math.cos(angle), math.sin(angle), 0.0])
        local = np.array([local[0], local[1], 0.0]) / math.hypot(local[0], local[1]) * radius
        if kind == "across":
            local = local * 0.0
        grasp = centre + turn.apply([local[0], local[1], up - height / 2.0])
        quat = _down(angle)
        points = {"pre_grasp": grasp + [0.0, 0.0, PRE_GRASP_M], "grasp": grasp, "lift": grasp + [0.0, 0.0, LIFT_M]}
        seed, solved = home, True
        for point in points.values():
            result = kin.ik(arm, pose_matrix(point.tolist(), quat), seed, max_iterations=400, start=home,
                            give_up=True)
            if not result.ok:
                solved = False
                break
            seed = result.q
        if solved:
            found = {"rim_turn_deg": degrees, "jaw_rad": angle, "orientation_xyzw": [float(v) for v in quat],
                     "radial": [math.cos(angle), math.sin(angle), 0.0],
                     **{name: [float(v) for v in point] for name, point in points.items()}}
            break
    kin.set_state({name: session.rig.arm_q(name) for name in Y.ARMS}, session.finger_state())
    return found


def _set_law(speed_opening: float, force: float) -> None:
    from ora.environment.controllers import yam_station as Y
    Y.GRIPPER_CLOSE_SPEED_M_S = speed_opening / 2.0                     # ORA's speeds are per finger
    Y.GRIPPER_FORCE_LIMIT_N = float(force)
    Y.GRIPPER_TICKS = max(160, int(math.ceil(2 * Y.FINGER_OPEN_M / speed_opening / Y.CONTROL_PERIOD_S)) + 40)


def attempt(cell: Path, out: Path, seed: int, bowl: str, arm: str, kind: str, law: tuple, offset: str,
            fork_plans: dict) -> dict:
    from ora.cell import config as cell_config
    from ora.environment.backends.yam.session import YamSession
    from ora.environment.backends.yam.sim_cell import SimState

    config = cell_config.load(cell)
    for tries in range(15):                     # the last session's world may still be writing physics.json
        try:
            (config.sim_state / "physics.json").unlink(missing_ok=True)
            SimState(config.sim_state).set_scene("stack_bowls", seed=seed)
            break
        except Exception:                       # noqa: BLE001 - retried, then raised
            if tries == 14:
                raise
            time.sleep(1.0)
    _set_law(*law)
    name = f"{kind}-s{seed}-{bowl}-{arm}-v{law[0]}-f{law[1]:g}-o{offset}"
    row = {"sim": "ora", "seed": seed, "bowl": bowl, "arm": arm, "kind": kind, "speed": law[0], "force": law[1],
           "offset": offset}
    session = YamSession(config={"rig_mode": "on", "cell_config": str(cell), "auto_approve": True,
                                 "close_timeout_s": 120.0, "task_instruction": "grasp grid"},
                         output_root=out / "runs" / name / "native")
    session.start()
    try:
        world = json.loads((config.sim_state / "world.json").read_text())
        item = next(e for e in world["objects"] if e["name"] == bowl)
        before = _truth(session)[bowl]
        fork = fork_plans.get(f"{seed}/{bowl}/{arm}/{kind}")
        p = _plan(session, arm, item, before, kind, fork["rim_turn_deg"] if fork else None)
        row["plan"] = p
        if fork is not None and p is not None:
            row["same_turn_as_fork"] = p["rim_turn_deg"] == fork["rim_turn_deg"]
            f_grasp = np.asarray(fork["grasp"]) - [0.0, 0.0, FORK_TABLE_DZ]
            row["grasp_vs_fork_plan_mm"] = [round(float(v) * 1000, 2) for v in np.asarray(p["grasp"]) - f_grasp]
        if p is None:
            return {**row, "attempted": False}
        quat = p["orientation_xyzw"]
        perp = str(offset).endswith("p")
        mm = float(str(offset)[:-1] if perp else offset)
        jaw = p["jaw_rad"]                                   # for both kinds the closing line is the radial
        direction = np.array([-math.sin(jaw), math.cos(jaw), 0.0]) if perp else np.array(
            [math.cos(jaw), math.sin(jaw), 0.0])
        shift = direction * mm / 1000.0

        def move(point, interaction):
            target = (np.asarray(point) + shift).tolist()
            receipt = _act(session, "move_pose", {"targets": {arm: {"position_m": target, "orientation_xyzw": quat}},
                                                  "interactions": {arm: interaction}})
            return receipt, np.asarray(target)

        opened = _act(session, "set_gripper", {"targets": {arm: "open"}})
        pre, pre_target = move(p["pre_grasp"], "free_space")
        if pre["execution_status"] == "plan_rejected":         # ORA's planner refuses the pre-grasp: no attempt
            return {**row, "attempted": False, "why": pre["failure_code"]}
        pre_true = _true_tcp(session, arm)
        b_pre = np.asarray(_truth(session)[bowl], float)
        descend, target = move(p["grasp"], "contact_approach")
        if COMPENSATE:                                          # one correction: the grasp less the error it ended at
            first = _true_tcp(session, arm) - target
            row["first_descent_minus_cmd_mm"] = [round(float(v) * 1000, 2) for v in first]
            descend, _ = move(np.asarray(p["grasp"]) - first, "contact_approach")
        measured = np.asarray(descend["after"][arm]["pose_xyz_xyzw"][:3], float)
        true_tcp = _true_tcp(session, arm)
        b_close0 = np.asarray(_truth(session)[bowl], float)
        close = _act(session, "set_gripper", {"targets": {arm: "close"}})
        outcome = close["arms"][arm].get("gripper_outcome") or {}
        b_close1 = np.asarray(_truth(session)[bowl], float)
        tcp_close_end = _true_tcp(session, arm)
        lift, _ = move(p["lift"], "precision")
        tcp_lifted = _true_tcp(session, arm)
        after = np.asarray(_truth(session)[bowl], float)
        from scipy.spatial.transform import Rotation
        up = Rotation.from_quat(after[3:]).apply([0.0, 0.0, 1.0])
        rose = float(after[2] - before[2])
        row.update(attempted=True,
                   reached_minus_cmd_mm=[round(float(v) * 1000, 2) for v in true_tcp - target],
                   reached_err_mm=round(float(np.linalg.norm(true_tcp - target)) * 1000, 2),
                   pre_minus_cmd_mm=[round(float(v) * 1000, 2) for v in pre_true - pre_target],
                   measured_minus_cmd_mm=[round(float(v) * 1000, 2) for v in measured - target],
                   descend={"status": descend["execution_status"], "code": descend["failure_code"]},
                   pre={"status": pre["execution_status"], "code": pre["failure_code"]},
                   lift={"status": lift["execution_status"], "code": lift["failure_code"]},
                   open={"status": opened["execution_status"], "code": opened["failure_code"]},
                   close={"status": close["execution_status"], "code": close["failure_code"],
                          "state": outcome.get("state"), "width_mm": outcome.get("measured_aperture_mm"),
                          "ticks": int(close["steps_used"])},
                   bowl_moved_descent_mm=round(float(np.linalg.norm((b_close0 - b_pre)[:2])) * 1000, 2),
                   bowl_moved_close_mm=round(float(np.linalg.norm((b_close1 - b_close0)[:2])) * 1000, 2),
                   rose_mm=round(rose * 1000, 2), lifted=bool(rose >= ROSE_M),
                   tcp_rise_mm=round(float(tcp_lifted[2] - tcp_close_end[2]) * 1000, 2),
                   tilt_after_deg=round(math.degrees(math.acos(max(-1.0, min(1.0, float(up[2]))))), 1),
                   guards=[e.get("code") for r in (pre, descend, close, lift) for e in r.get("guard_events", [])])
        return row
    finally:
        session.close()


def targets(seed: int) -> list:
    from ora.environment.backends.yam import scenes
    laid = scenes.build("stack_bowls", seed=seed, world={"table": {"top_z_m": -FORK_TABLE_DZ}})
    return [(it["name"], "left" if it["position_m"][1] > 0 else "right") for it in laid["objects"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--plans")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--kinds", default="wall,across")
    ap.add_argument("--laws", default="0.02:15,0.02:30,0.08:50,0.04:15")
    ap.add_argument("--offsets", default="0,5,5p")
    ap.add_argument("--compensate", action="store_true")
    a = ap.parse_args(argv)
    global COMPENSATE
    COMPENSATE = a.compensate
    out = Path(a.out).resolve()
    cell = make_cell(out / "cell")
    plans = json.load(open(a.plans)) if a.plans else {}
    laws = [tuple(float(x) for x in s.split(":")) for s in a.laws.split(",")]
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["bowl"], r["arm"], r["kind"], r["speed"], r["force"], r["offset"]))
    jobs = [(seed, bowl, arm, kind, law, off) for seed in (int(s) for s in a.seeds.split(","))
            for bowl, arm in targets(seed) for kind in a.kinds.split(",") for law in laws
            for off in a.offsets.split(",")]
    for seed, bowl, arm, kind, law, off in jobs:
        if (seed, bowl, arm, kind, law[0], law[1], off) in done:
            continue
        t = time.time()
        try:
            row = attempt(cell, out, seed, bowl, arm, kind, law, off, plans)
        except Exception as exc:                                   # noqa: BLE001 - kept as the row's outcome
            row = {"sim": "ora", "seed": seed, "bowl": bowl, "arm": arm, "kind": kind, "speed": law[0],
                   "force": law[1], "offset": off, "attempted": False, "error": f"{type(exc).__name__}: {exc}"}
        row["wall_s"] = round(time.time() - t, 1)
        with rows_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(seed, bowl, arm, kind, law, off, row.get("close"), row.get("rose_mm"), row.get("reached_minus_cmd_mm"),
              row.get("error"), row["wall_s"], flush=True)


if __name__ == "__main__":
    sys.exit(main())
