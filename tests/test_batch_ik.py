"""robot.batch_ik: the client's batched IK on the description's URDF agrees with the driver's kinematics and, as a
coarse filter, with r.reachable."""
import numpy as np

import robot
from robot import batch_ik as BI
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.core.controller import Controller
from robotd.robots.yam_station.description import description
from robotd.robots.yam_station.model_files import with_model_files
import tasks
from test_end_error import _start

DOWN = np.diag([1.0, -1.0, -1.0])
JAWS_DOWN = np.diag([-1.0, 1.0, -1.0])  # rpy=[pi, 0, pi]


def _setup():
    b = MujocoYamBackend(tasks.get("empty").scene())
    desc = with_model_files(description(), b.kinematics_model())
    return desc, Controller(b, desc)


def test_forward_kinematics_and_jacobian_are_the_drivers():
    desc, c = _setup()
    for arm in ("left", "right"):
        ch = BI.chain(desc, arm)
        q = np.random.default_rng(1).uniform(ch.lo, ch.hi, (50, 6))
        T, J = ch.fk(q, jac=True)
        for i in range(len(q)):
            assert np.abs(T[i] - c.kin_plan.fk(arm, q[i])).max() < 1e-7
            assert np.abs(J[i] - c.kin_plan.jac(arm, q[i])).max() < 1e-7


def test_its_verdicts_agree_with_reachable():
    desc, c = _setup()
    kin = c.kin_plan
    ch = BI.chain(desc, "left")
    rng = np.random.default_rng(3)
    Ts = [kin.fk("left", rng.uniform(ch.lo + 0.05 * (ch.hi - ch.lo), ch.hi - 0.05 * (ch.hi - ch.lo)))
          for _ in range(30)]
    for _ in range(30):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = DOWN, rng.uniform([-0.3, -0.6, -0.1], [0.9, 0.9, 0.6])
        Ts.append(T)
    out = BI.ik_batch(desc, "left", np.stack(Ts), c._arm(c.q_ref, "left"))
    rd = np.array([c.reachable("left", [T.tolist()])[0]["ok"] for T in Ts])
    assert (out["ok"] == rd).mean() >= 0.9
    for i in np.flatnonzero(out["ok"]):                   # what it says it reached, it reached, within the limits
        T = kin.fk("left", out["q"][i])
        assert np.linalg.norm(T[:3, 3] - Ts[i][:3, 3]) < 3e-4
        assert np.all(out["q"][i] >= ch.lo - 1e-12) and np.all(out["q"][i] <= ch.hi + 1e-12)
    assert set(out) == {"joints", "ok", "q", "pos_err_m", "rot_err_rad", "limit_margin_rad"}


def test_free_axes_and_far_targets():
    desc, c = _setup()
    q0 = c._arm(c.q_ref, "left")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = JAWS_DOWN, [0.35, 0.3, 0.05]
    far = T.copy()
    far[:3, 3] = [1.5, 0.3, 0.2]
    for free in (None, "yaw", "yaw180", "rotation"):
        out = BI.ik_batch(desc, "left", np.stack([T, far]), q0, free)
        assert out["ok"].tolist() == [True, False] and out["pos_err_m"][1] > 0.5


def test_robot_ik_batch(tmp_path):
    desc, _ = _setup()
    r = _start(tmp_path, arms=desc["arms"], files=desc["files"])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = JAWS_DOWN, [0.35, 0.3, 0.05]
    out = r.ik_batch([T, T], "left")
    assert out["ok"].all() and out["q"].shape == (2, 6)
    r._call("shutdown")
