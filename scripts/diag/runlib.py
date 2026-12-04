"""Offline readers for recorded agent runs (scripts/diag): the run's requests, its ticks and the scene rebuilt from its
task and seed, posed at any recorded tick with the simulator's true object poses. Never used by an agent.

A run directory is `agent-runs/<tag>/` as scripts/agent_run_real.py writes it: `meta.json` (task, seed),
`robotd/requests.jsonl` and `robotd/ticks/` (q, q_ref, obj/<name> as x y z qw qx qy qz per 4 ms tick)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robotd.core.recorder import load_ticks
from robotd.robots.yam_station import scene as S

FINGERTIP_BELOW_TCP = S.FINGERTIP_BELOW_FACET       # the fingertip's end lies this far past the TCP along tool z


@dataclass
class Bowl:
    """A vessel entry (ORA's schema): its outer radii, height, wall and floor, metres."""
    name: str
    rim: float
    base: float
    height: float
    wall: float
    floor: float

    def outer_r(self, h):
        """Outer wall radius at height h above its base (clipped to the bowl)."""
        h = np.clip(h, 0.0, self.height)
        return self.base + (self.rim - self.base) * h / self.height

    def inner_r(self, h):
        return self.outer_r(h) - self.wall


@dataclass
class Run:
    path: str
    tag: str
    seed: int
    task: str
    requests: list
    ticks: dict
    model: mujoco.MjModel
    data: mujoco.MjData
    bowls: dict = field(default_factory=dict)
    joints: list = field(default_factory=list)

    # ------------------------------------------------------------------ time
    def idx(self, t: float) -> int:
        i = int(np.searchsorted(self.ticks["t"], t))
        return min(max(i, 0), len(self.ticks["t"]) - 1)

    def obj(self, name: str, t: float) -> np.ndarray:
        """4x4 world pose of object `name` at robot time t."""
        p = self.ticks[f"obj/{name}"][self.idx(t)]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
        T[:3, 3] = p[:3]
        return T

    def width(self, arm: str, t: float) -> float:
        j = self.joints.index(f"{arm}_joint7")
        return 2.0 * float(self.ticks["q"][self.idx(t), j])

    # ---------------------------------------------------------------- posing
    def pose(self, t: float, ref: bool = False):
        """Set the model to the recorded state at time t (measured joints, or the reference with ref=True; the true
        object poses either way) and run mj_forward (kinematics and contacts)."""
        m, d = self.model, self.data
        i = self.idx(t)
        q = self.ticks["q_ref" if ref else "q"][i]
        for k, n in enumerate(self.joints):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = q[k]
            if n.endswith("joint7"):
                d.qpos[m.jnt_qposadr[m.joint(n[:-1] + "8").id]] = q[k]
        for name in self.bowls:
            p = self.ticks[f"obj/{name}"][i]
            d.qpos[m.jnt_qposadr[m.joint(f"{name}_free").id]:][:7] = p
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        return d

    def tcp(self, arm: str) -> np.ndarray:
        """4x4 TCP pose of the posed model: x, y (the jaw axis, toward tip_left), z (out of the fingers)."""
        s = self.data.site(S.TCP_SITES[arm])
        T = np.eye(4)
        T[:3, :3] = s.xmat.reshape(3, 3)
        T[:3, 3] = s.xpos
        return T

    def pad_contacts(self, arm: str, tol: float = 0.0005):
        """Contacts of arm's finger pads in the posed model: [(pad geom, other geom, dist)]."""
        m, d = self.model, self.data
        out = []
        for c in d.contact[:d.ncon]:
            n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
            for a, b in ((n1, n2), (n2, n1)):
                if a.startswith(f"{arm}_tip_") and "_pad" in a and c.dist < tol:
                    out.append((a, b, float(c.dist)))
        return out

    def pad_distance(self, arm: str, obj: str, distmax: float = 0.05) -> float:
        """Smallest distance between arm's tip and rail pads and object obj's collision geoms (m; distmax if farther)."""
        m, d = self.model, self.data
        pads = [m.geom(f"{arm}_{side}_pad{k}").id for side in ("tip_left", "tip_right") for k in range(3)]
        geoms = [g for g in range(m.ngeom) if m.geom(g).name.startswith(obj + "_part") and m.geom_contype[g]]
        best = distmax
        ft = np.zeros(6)
        for p in pads:
            for g in geoms:
                dist = mujoco.mj_geomDistance(m, d, p, g, distmax, ft)
                best = min(best, dist)
        return best


def load(path: str) -> Run:
    meta = json.load(open(os.path.join(path, "meta.json")))
    task = meta.get("task")
    seed = int((meta.get("sim") or {}).get("seed", 0))
    reqs = [json.loads(line) for line in open(os.path.join(path, "robotd", "requests.jsonl"))]
    ticks = load_ticks(os.path.join(path, "robotd"))
    run_json = json.load(open(os.path.join(path, "robotd", "run.json")))
    if task == "stack_bowls":
        from tasks import stack_bowls
        cfg = stack_bowls.scene(seed)
        bowls = {it["name"]: Bowl(it["name"], it["rim_radius_m"], it["base_radius_m"], it["height_m"], it["wall_m"],
                                  it.get("floor_m", it["wall_m"])) for it in stack_bowls.layout(seed)}
    else:
        raise SystemExit(f"{path}: task {task!r} not handled")
    model, data = S.build(cfg)
    return Run(path, os.path.basename(path.rstrip("/")), seed, task, reqs, ticks, model, data, bowls,
               list(run_json["joints"]))


def commands(run: Run):
    """Every accepted command request: (request, spec, result) in order."""
    for q in run.requests:
        if q["req"].get("op") != "command":
            continue
        rep = q["rep"]
        res = rep.get("result") if rep.get("ok") else None
        if res is not None and "t" not in res:        # a dry run: a plan, no motion
            continue
        yield q, q["req"]["spec"], res


def in_bowl(run: Run, bowl: str, p: np.ndarray, t: float):
    """Point p (world) in bowl's frame at time t: (radial distance from its axis, height above its base, the
    bowl's tilt in degrees, the unit radial direction in the world)."""
    T = run.obj(bowl, t)
    b = run.bowls[bowl]
    local = T[:3, :3].T @ (p - T[:3, 3])
    r = float(np.hypot(local[0], local[1]))
    h = float(local[2] + b.height / 2)
    tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))
    radial = T[:3, :3] @ np.array([local[0], local[1], 0.0]) / max(r, 1e-9)
    return r, h, tilt, radial
