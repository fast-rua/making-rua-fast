"""The agent's planner library (planner/, docs/PLANNER.md): ORA's files bound byte for byte, and planner.timing's
answer the same as ORA's own open_timing run in ORA's own package on the same input. The comparisons with a live ORA
checkout need $ORA_PLANNER and $CUROBO_V2_PYTHON (scripts/planner_service.py); the recorded hashes do not."""
import hashlib
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import planner_service  # noqa: E402

try:
    from planner import timing  # noqa: E402  (the package with ORA's files: tests/conftest.py)
except ImportError as e:
    pytest.skip(f"no planner package with ORA's files ({e})", allow_module_level=True)


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _ora():
    try:
        return planner_service.check()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"no ORA checkout for the planner ({e})")


@pytest.mark.parametrize("ours", sorted(planner_service.ORA_FILES))
def test_oras_files_are_not_copied_into_the_repository(ours):
    assert not os.path.exists(os.path.join(ROOT, ours))


@pytest.mark.parametrize("ours", sorted(planner_service.ORA_FILES))
def test_the_listed_hashes_are_oras_at_the_pin(ours):
    found = _ora()
    src, sha = planner_service.ORA_FILES[ours]
    assert _sha(os.path.join(found["ora"], src)) == sha


def test_the_library_needs_only_the_standard_library_and_numpy():
    import planner
    pkg = os.path.dirname(os.path.dirname(planner.__file__))         # the assembled package (tests/conftest.py)
    code = ("import sys; import planner, planner.timing, planner.transport; "
            "bad = sorted(m.split('.')[0] for m in sys.modules if m.split('.')[0] in "
            "('scipy', 'torch', 'cv2', 'mujoco', 'ora', 'robotd', 'curobo')); print(bad)")
    out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {pkg!r}); {code}"],
                         capture_output=True, text=True, cwd="/")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# ---------------------------------------------------------------------------------------------------- timing vs ORA
def _fk(arm, rows):
    """A fixed, smooth FK of six joints (x, y, z, qx, qy, qz, qw), the same in both processes."""
    rows = np.asarray(rows, dtype=float)
    x = 0.3 + 0.2 * np.cos(rows[:, 0]) * np.sin(rows[:, 1])
    y = 0.2 * np.sin(rows[:, 0]) + 0.05 * rows[:, 3]
    z = 0.2 + 0.15 * np.cos(rows[:, 2]) + 0.02 * rows[:, 4]
    half = (rows[:, 5] + 0.3 * rows[:, 3]) / 2
    return np.stack([x, y, z, np.zeros_like(x), np.zeros_like(x), np.sin(half), np.cos(half)], axis=1)


FK_SOURCE = '''
def _fk(arm, rows):
    rows = np.asarray(rows, dtype=float)
    x = 0.3 + 0.2 * np.cos(rows[:, 0]) * np.sin(rows[:, 1])
    y = 0.2 * np.sin(rows[:, 0]) + 0.05 * rows[:, 3]
    z = 0.2 + 0.15 * np.cos(rows[:, 2]) + 0.02 * rows[:, 4]
    half = (rows[:, 5] + 0.3 * rows[:, 3]) / 2
    return np.stack([x, y, z, np.zeros_like(x), np.zeros_like(x), np.sin(half), np.cos(half)], axis=1)
'''

LIMITS = [[-2.61799, -8.88178e-16, 0.0, -1.69297, -1.5708, -2.0944], [3.14159, 3.66519, 3.14159, 1.5708, 1.5708, 2.0944]]


def _station():
    """A robot description and planner as planner.timing reads them (velocity limits, the planner's dt and limits)."""
    names = {arm: [f"{arm}_joint{i}" for i in range(1, 7)] for arm in ("left", "right")}
    vel = {n: (3.0 if int(n[-1]) <= 3 else 4.0) for arm in names.values() for n in arm}
    r = types.SimpleNamespace(description={"arms": {a: {"joints": j} for a, j in names.items()}, "velocity_limit": vel})
    limits = types.SimpleNamespace(position=np.asarray(LIMITS))
    planner = types.SimpleNamespace(settings={"interpolation_dt_s": 0.02},
                                    kinematics=types.SimpleNamespace(get_joint_limits=lambda: limits))
    return r, planner


def _cases():
    t = np.linspace(0.0, 1.0, 60)[:, None]
    a = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    b = np.array([0.6, 1.4, 0.7, -0.3, 0.4, 0.9])
    curve = a + (b - a) * t + 0.1 * np.sin(np.pi * t) * np.array([1, -1, 1, 0.5, 0, 0.3])
    corner = np.vstack([a + (a + [0.4, 0, 0, 0, 0, 0] - a) * t[::3], (a + [0.4, 0, 0, 0, 0, 0]) +
                        ([0, 0.3, -0.2, 0, 0, 0]) * t[::3]])
    wrist = a + np.outer(np.linspace(0, 1, 40), [0, 0, 0, 0, 0, 3.6])
    out = []
    for name, rows in (("curve", curve), ("corner", corner), ("wrist", wrist)):
        for caps, slow in (("NORMAL", None), ("FAST", None), ("NORMAL", "CAREFUL"), ("CAREFUL", None)):
            out.append({"name": name, "rows": rows.tolist(), "caps": caps, "slow": slow, "budget": None})
    out.append({"name": "curve-cut", "rows": curve.tolist(), "caps": "CAREFUL", "slow": None, "budget": 40})
    return out


ORA_SCRIPT = r'''
import json, sys
import numpy as np
from ora.agent.code_mode.typed import open_timing, timing
%s
data = json.load(sys.stdin)
facts = open_timing.Facts(*data["facts"])
out = []
for case in data["cases"]:
    caps = getattr(timing, case["caps"]).caps()
    slow = None if case["slow"] is None else getattr(timing, case["slow"]).caps()
    answer = open_timing.time_path({"left": np.asarray(case["rows"])}, caps, slow,
                                   budget=timing.UNBOUNDED if case["budget"] is None else case["budget"],
                                   fk=_fk, facts=facts)
    out.append(answer)
print(json.dumps(out))
''' % FK_SOURCE


def test_retime_answers_as_oras_open_timing_on_the_same_input():
    """planner.timing.retime (ORA's open_timing behind this station's facts) against ORA's open_timing.time_path run
    in ORA's own package, by ORA's interpreter: the same rows, paces, facts and FK give the same answer."""
    found = _ora()
    r, planner = _station()
    facts = timing.facts(r, planner)
    cases = _cases()
    payload = {"facts": [facts.tick_s, facts.max_step_rad, facts.joint_limits_rad.tolist(), facts.jerk_rad_s3,
                         facts.joint_accel_ceiling],
               "cases": cases}
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PYTHONPATH"] = found["ora"]
    done = subprocess.run([found["python"], "-c", ORA_SCRIPT], input=json.dumps(payload), capture_output=True,
                          text=True, env=env, cwd=found["ora"], timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    theirs = json.loads(done.stdout)
    statuses = set()
    for case, ora in zip(cases, theirs):
        ours = timing.retime({"left": np.asarray(case["rows"])}, getattr(timing, case["caps"]),
                             None if case["slow"] is None else getattr(timing, case["slow"]), r=r, planner=planner,
                             budget=case["budget"], fk=_fk)
        statuses.add(ora["status"])
        assert ours.status == ora["status"], case["name"]
        assert ours.reason == ora.get("reason"), case["name"]
        if ora["status"] == "timed":
            np.testing.assert_array_equal(ours.knots["left"], np.asarray(ora["path_joints"]["left"]))
            assert ours.ticks == ora["ticks"] and ours.duration_s == ora["duration_s"], case["name"]
            np.testing.assert_allclose(ours.times, 0.02 * np.arange(1, ora["ticks"] + 1))
            assert ours.fraction_of_move == ora["fraction_of_move"]
    assert statuses == {"timed", "refused"}             # the wrist case is refused, the others timed


def test_retime_facts_are_this_stations():
    r, planner = _station()
    facts = timing.facts(r, planner)
    assert facts.tick_s == 0.02
    assert abs(facts.joint_speed_ceiling - 3.0) < 1e-12            # the slowest joint's velocity_limit
    assert abs(facts.joint_accel_ceiling - 12.0) < 1e-12           # ORA's YAM rule: that speed over 0.25 s
    np.testing.assert_array_equal(facts.joint_limits_rad, np.asarray(LIMITS).T)
    path = np.linspace([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.8, 1.6, 0.4, 0.2, -0.3, 0.5], 50)
    t = timing.retime({"left": path}, timing.FAST, r=r, planner=planner, fk=_fk)
    assert t.ok
    speeds = np.abs(np.diff(np.vstack([path[:1], t.knots["left"]]), axis=0)) / 0.02
    assert speeds.max() <= 3.0                                   # r.move's velocity limit holds
    np.testing.assert_allclose(t.knots["left"][-1], path[-1])
