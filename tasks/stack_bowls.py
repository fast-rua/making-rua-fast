"""`stack_bowls`: ORA's three bowls on the station's table, laid as ORA lays them for a seed, scored as ORA scores them.

The bowls (sizes, colours), their start places for a seed, the instruction and the check are this repository's own copy
of ORA's at ad39f728e (tasks/stack_bowls_ora.py: `scenes/stack_bowls.py`, its sampler `scenes.build`,
`scenes/checks.py`, `scenes/rubrics.py`), held to fixtures ORA wrote at that commit (tests/data/stack_bowls/); nothing
imports ORA. Each bowl is built by ORA's vessel builder, ported (robotd/robots/yam_station/vessel.py). The check runs in
robotd's evaluator (never returned to the agent) and reads the end state as ORA does: one stack, each centred over the
one below, each a floor higher, every bowl upright, the lowest flat on the table, and both arms back where they started
(ORA's "6/6"); beside them RoboCurve's level (ORA's `rubrics.stack_bowls`). Success: all six parts hold.

Frames: ORA's `yam_station_world` and this station's world share the origin midway between the arm bases, +x forward
and +z up. ORA's physics cell has its table top 93 mm below the bases (`ORA_TABLE_TOP_Z_M`), this station has it on
them (`SceneConfig.table_top_z`). The scene is laid on ORA's table and raised by the difference, so each bowl stands
where ORA's does on the table, and the check reads it against this table's top.
"""
from __future__ import annotations

import numpy as np

from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.vessel import vessel
from tasks import stack_bowls_ora as C

SCENE = C.NAME
ORA_TABLE_TOP_Z_M = -0.093               # ORA's physics cell (ad39f728e): sim_cell.DEFAULT_WORLD["table"]["top_z_m"]
# ORA's instruction (its preset's "instruction"), then how an episode here ends.
INSTRUCTION = C.INSTRUCTION + " Then call r.finish() with a short summary."
# What a verdict names as its reading: the copy, and the ORA files and commit it was copied from.
SOURCE = {"copy": "tasks/stack_bowls_ora.py", "ora_commit": C.ORA_COMMIT, "files": list(C.FILES)}


def layout(seed: int = 0, table_top_z: float = 0.0) -> list:
    """ORA's entries of the scene's objects, laid out with `seed` by ORA's sampler on ORA's table, then raised onto a
    table whose top is at `table_top_z`: `position_m` in this station's world."""
    dz = table_top_z - ORA_TABLE_TOP_Z_M
    return [{**item, "position_m": [item["position_m"][0], item["position_m"][1],
                                    round(item["position_m"][2] + dz, 6)]}
            for item in C.build(int(seed), ORA_TABLE_TOP_Z_M)]


def scene(seed: int = 0) -> S.SceneConfig:
    cfg = S.SceneConfig()
    objects = []
    for item in layout(seed, cfg.table_top_z):
        x, y, z, w = C.start_quat_xyzw(item)
        objects.append(vessel(item["name"], item, item["position_m"], (w, x, y, z), tuple(C.RGBA[item["material"]])))
    cfg.objects = objects
    cfg.noise_info = {SCENE: {"seed": int(seed), "source": SOURCE["copy"], "ora_commit": C.ORA_COMMIT}}   # the draw
    return cfg


def _quat_xyzw(R: np.ndarray) -> list:
    """A rotation matrix's unit quaternion, (x, y, z, w) as ORA's physics.json has it."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat().tolist()


def check(backend) -> dict:
    """ORA's reading of the end state (see the module docstring). Arms: each arm joint's start (the scene's, where
    the episode begins) and its reading now; the station's rest is its start."""
    cfg = backend.cfg
    poses = {}
    for o in cfg.objects:
        T = backend.object_pose(o.name)
        poses[o.name] = [*map(float, T[:3, 3]), *_quat_xyzw(T[:3, :3])]
    m, d = backend.model, backend.data
    start = {arm: [float(backend.initial_q[n]) for n in S.ARM_JOINTS[arm]] for arm in S.ARMS}
    end = {arm: [float(d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in S.ARM_JOINTS[arm]] for arm in S.ARMS}
    report = C.check(poses, float(cfg.table_top_z), {arm: {"start": start[arm], "end": end[arm]} for arm in S.ARMS})
    seed = (cfg.noise_info.get(SCENE) or {}).get("seed")
    return {"success": bool(report["all_held"] and report["measured"] == len(report["parts"])),
            "held": report["held"], "measured": report["measured"], "parts": report["parts"],
            "rubric": report["rubric"], "poses": poses,
            "source": {**SOURCE, "scene": {"name": SCENE, "seed": seed}}}
