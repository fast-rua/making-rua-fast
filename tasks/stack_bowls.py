"""`stack_bowls`: ORA's three bowls on the station's table, laid as ORA lays them for a seed, scored by ORA's reading.

The bowls (sizes, colours), their start places for a seed and the instruction are ORA's `stack_bowls` scene
(`scenes/stack_bowls.py`, laid out by ORA's own sampler, `scenes.build`); each bowl is built by ORA's vessel builder,
ported (robotd/robots/yam_station/vessel.py). The check runs in robotd's evaluator (never returned to the agent) and
reads the end state with ORA's `scenes/checks.py`: one stack, each centred over the one below, each a floor higher,
every bowl upright, the lowest flat on the table, and both arms back where they started (ORA's "6/6"); beside them
RoboCurve's level from `scenes/rubrics.stack_bowls`. Success: all six parts hold.

Frames: ORA's `yam_station_world` and this station's world share the origin midway between the arm bases, +x forward
and +z up. ORA's physics cell has its table top 93 mm below the bases (`ORA_TABLE_TOP_Z_M`), this station has it on
them (`SceneConfig.table_top_z`). The scene is laid on ORA's table and raised by the difference, so each bowl stands
where ORA's does on the table, and the check reads it against this table's top.
"""
from __future__ import annotations

import math

import numpy as np

from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.vessel import vessel
from tasks import ora_pin

SCENE = "stack_bowls"                    # ORA's preset
ORA_TABLE_TOP_Z_M = -0.093               # ORA's physics cell: sim_cell.DEFAULT_WORLD["table"]["top_z_m"]
# ORA's instruction (its preset's "instruction"), then how an episode here ends.
INSTRUCTION = ("Stack the three bowls into one pile: each bowl upright inside the one below and centred on it, the "
               "lowest flat on the table. When it is done, bring both arms back to where they started."
               " Then call r.finish() with a short summary.")


def layout(seed: int = 0, table_top_z: float = 0.0) -> list:
    """ORA's entries of the scene's objects, laid out with `seed` by ORA's sampler on ORA's table, then raised onto a
    table whose top is at `table_top_z`: `position_m` in this station's world."""
    scenes = ora_pin.modules()[0]
    laid = scenes.build(SCENE, seed=int(seed), world={"table": {"top_z_m": ORA_TABLE_TOP_Z_M}})
    dz = table_top_z - ORA_TABLE_TOP_Z_M
    return [{**item, "position_m": [item["position_m"][0], item["position_m"][1],
                                    round(item["position_m"][2] + dz, 6)]} for item in laid["objects"]]


def scene(seed: int = 0) -> S.SceneConfig:
    _, _, _, scene_objects, scene_look = ora_pin.modules()
    cfg = S.SceneConfig()
    objects = []
    for item in layout(seed, cfg.table_top_z):
        x, y, z, w = scene_objects.start_quat_xyzw(item)
        rgba = scene_look.MATERIALS[item["material"]]["rgba"] if item.get("material") else \
            item.get("rgba", scene_objects.DEFAULT_RGBA)
        objects.append(vessel(item["name"], item, item["position_m"], (w, x, y, z), tuple(rgba)))
    cfg.objects = objects
    cfg.noise_info = {"ora": {"scene": SCENE, "seed": int(seed), "pin": ora_pin.PIN}}   # what the scene drew
    return cfg


def _quat_xyzw(R: np.ndarray) -> list:
    """A rotation matrix's unit quaternion, (x, y, z, w) as ORA's physics.json has it."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat().tolist()


def check(backend) -> dict:
    """ORA's reading of the end state (see the module docstring). Arms: each arm joint's start (the scene's, where
    the episode begins) and its reading now; the cell's rest is its start."""
    scenes, checks, rubrics, _, _ = ora_pin.modules()
    cfg = backend.cfg
    preset = scenes.preset(SCENE)
    entries = {item["name"]: item for item in preset["objects"]}
    items, poses = [], {}
    for o in cfg.objects:
        yaw = math.degrees(2 * math.atan2(o.quat[3], o.quat[0]))
        items.append({**entries[o.name], "position_m": list(map(float, o.pos)), "yaw_deg": round(yaw, 6)})
        T = backend.object_pose(o.name)
        poses[o.name] = [*map(float, T[:3, 3]), *_quat_xyzw(T[:3, :3])]
    m, d = backend.model, backend.data
    start = {arm: [float(backend.initial_q[n]) for n in S.ARM_JOINTS[arm]] for arm in S.ARMS}
    end = {arm: [float(d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in S.ARM_JOINTS[arm]] for arm in S.ARMS}
    world = {"scene": {"name": SCENE, "seed": (cfg.noise_info.get("ora") or {}).get("seed")}, "objects": items,
             "table": {"top_z_m": float(cfg.table_top_z)},
             "joint_zero_offsets": {arm: [0.0] * 6 for arm in S.ARMS}, "rest_q": start}
    physics = {"objects": poses}
    report = checks.check(world, physics, {arm: {"start": start[arm], "end": end[arm]} for arm in S.ARMS})
    rubric = rubrics.stack_bowls(preset["task"], checks.things(world, physics), float(cfg.table_top_z))
    return {"success": bool(report["all_held"] and report["measured"] == len(report["parts"])),
            "held": report["held"], "measured": report["measured"], "parts": report["parts"], "rubric": rubric,
            "poses": poses, "ora": {"pin": ora_pin.PIN, "scene": report["scene"],
                                    "reading": "scenes/checks.py check, scenes/rubrics.py stack_bowls"}}
