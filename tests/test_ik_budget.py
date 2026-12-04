"""IK on targets the arm cannot reach: the reach bound answers at once, a stalled seed is given up, a request with many
targets has a budget; and none of it changes an answer for a target IK reaches."""
import time

import numpy as np
import pytest

import robotd.core.controller as C
import robotd.core.kinematics as K
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.core.controller import Controller
from robotd.robots.yam_station.description import description
import tasks

DOWN = np.diag([1.0, -1.0, -1.0])      # jaws down, turned half a turn from the manual's rpy=[pi, 0, pi]: the wrist
                                       # cannot always make it
JAWS_DOWN = np.diag([-1.0, 1.0, -1.0])  # rpy=[pi, 0, pi]


def _ctl():
    return Controller(MujocoYamBackend(tasks.get("empty").scene()), description())


def _limits(kin, arm="left"):
    js = kin.arm_joints[arm]
    return np.array([kin.limits[j][0] for j in js]), np.array([kin.limits[j][1] for j in js])


def _pose(x, y, z, R=DOWN):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [x, y, z]
    return T


def test_the_reach_bound_holds_at_every_sampled_configuration():
    kin = _ctl().kin_plan
    lo, hi = _limits(kin)
    rng = np.random.default_rng(0)
    tcp = np.eye(4)
    tcp[:3, 3] = [0.0, 0.0, 0.12]
    for _ in range(2000):
        q = rng.uniform(lo, hi)
        assert kin.reach_miss("left", kin.fk("left", q)) == 0.0
        assert kin.reach_miss("left", kin.fk("left", q, tcp), tcp) == 0.0


def test_a_target_beyond_reach_is_refused_at_once_in_the_usual_shape():
    c = _ctl()
    T = _pose(1.4, 0.3, 0.2)
    assert c.kin_plan.reach_miss("left", T) > 0.3
    t0 = time.perf_counter()
    r = c.reachable("left", [T.tolist()])[0]
    assert time.perf_counter() - t0 < 0.05
    assert not r["ok"] and "target unreachable" in r["why"] and "beyond the arm's reach" in r["why"]
    assert set(r) >= {"joints", "q", "ok", "error_m", "T", "margin", "why"} and r["error_m"] > 0.3
    assert not c.solve_ik("left", T.tolist())["ok"]


def test_a_stalled_seed_is_given_up(monkeypatch):
    """A target within the reach bound but out of IK's reach (jaws down far below the table): far fewer IK iterations
    than every seed's full 300."""
    c = _ctl()
    T = _pose(0.35, 0.3, -0.25)
    assert c.kin_plan.reach_miss("left", T) == 0.0
    calls = {"n": 0}
    fk = c.kin_plan.fk

    def counting(*a, **k):
        calls["n"] += 1
        return fk(*a, **k)
    monkeypatch.setattr(c.kin_plan, "fk", counting)
    assert not c.reachable("left", [T.tolist()])[0]["ok"]
    assert calls["n"] < 0.4 * 8 * 300


def test_reachable_targets_get_the_same_solutions_with_and_without_giving_up_seeds(monkeypatch):
    kin = _ctl().kin_plan
    lo, hi = _limits(kin)
    rng = np.random.default_rng(5)
    targets = [kin.fk("left", rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo))) for _ in range(25)]
    for _ in range(15):                                   # near a joint limit, where seeds creep
        q = rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo))
        j = rng.integers(6)
        q[j] = lo[j] + 0.02 if rng.random() < 0.5 else hi[j] - 0.02
        targets.append(kin.fk("left", q))

    def run():
        c = _ctl()
        return [c.reachable("left", [T.tolist()])[0] for T in targets]
    fast = run()
    monkeypatch.setattr(K, "PINNED_ITERS", 10 ** 9)
    slow = run()
    assert sum(r["ok"] for r in slow) >= 30
    for a, b in zip(fast, slow):
        assert a["ok"] == b["ok"]
        if b["ok"]:
            assert a["q"] == b["q"]


def test_a_request_past_its_budget_answers_the_rest_not_tried(monkeypatch):
    c = _ctl()
    monkeypatch.setattr(C, "REACHABLE_BUDGET_S", 0.0)
    T = c.kin_plan.fk("left", c._arm(c.q_ref, "left"))
    out = c.reachable("left", [T.tolist()] * 4)
    assert out[0]["ok"] and "tried" not in out[0]
    for r in out[1:]:
        assert not r["ok"] and r["tried"] is False and r["why"].startswith("not tried")
        assert r["error_m"] is None and len(r["q"]) == 6


@pytest.mark.parametrize("free", [None, "yaw"])
def test_ik_answers_a_target_beyond_reach_without_solving(free):
    c = _ctl()
    q0 = c._arm(c.q_ref, "left")
    q, ok, err = c._ik_free("left", _pose(0.0, 0.3, 1.5), q0, None, free)
    assert not ok and err > 0.4 and np.allclose(q, q0)


def test_a_far_miss_is_not_polished(monkeypatch):
    c = _ctl()
    polished = []
    monkeypatch.setattr(c.kin_plan, "ik_polish", lambda *a, **k: polished.append(1) or (a[2], False, 1.0))
    T = _pose(0.7, 0.3, 0.4)                              # within the reach bound, missed by ~28 cm
    assert not c.reachable("left", [T.tolist()])[0]["ok"]
    assert polished == []
