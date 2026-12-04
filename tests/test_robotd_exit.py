"""robotd's exit on the real-robot path (i2rt's kinematic SimRobot, YAM_SIM=1, as a process): the dashboard's OFF,
Ctrl-C or SIGTERM park the arms, close the backend and end the process with status 0, also while another client's
thread is inside an IK solve, and a second signal does not cut the park short.

The cell, 2026-12-04: after the dashboard's OFF robotd closed both arms and died with SIGSEGV, an agent's script being
inside a 30 s r.reachable(). Python 3.11 ends a daemon thread that comes back from MuJoCo (which releases the GIL) during
finalization with pthread_exit, and that unwinding crashed. Here the same OFF during a reachable() died with SIGSEGV
5 times in 5 before robotd/server.py's _exit_process."""
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import robot
from robotd.core.recorder import load_ticks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARK = [0.0, 0.4, 0.4, 0.0, 0.0, 0.0]          # both arms (YAM_PARK_Q); SimRobot starts at zero


def _start(tmp_path, park=None):
    pytest.importorskip("i2rt")
    env = dict(os.environ, YAM_SIM="1", ORA_CELL_LOCK=str(tmp_path / "cell.lock"), YAM_CHANNELS="left=sim_l,right=sim_r",
               PYTHONPATH=os.pathsep.join([ROOT] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    for k in ("YAM_CAMERAS", "YAM_CALIBRATION", "YAM_PARK_Q", "YAM_GRIPPER_LIMITS", "YAM_GRAVITY_FACTORS",
              "YAM_DYNAMICS", "YAM_CALIBRATION_IGNORE"):
        env.pop(k, None)
    if park is not None:
        env["YAM_PARK_Q"] = ",".join(map(str, park))
    addr, ready = f"unix:{tmp_path}/robot.sock", tmp_path / "ready"
    log = open(tmp_path / "robotd.log", "w")
    p = subprocess.Popen([sys.executable, "-m", "robotd.server", "--real", "yam", "--addr", addr,
                          "--ready-file", str(ready), "--record", str(tmp_path / "rec")],
                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while not ready.exists():
        if p.poll() is not None or time.time() - t0 > 90:
            p.kill()
            pytest.fail("robotd did not start:\n" + (tmp_path / "robotd.log").read_text()[-3000:])
        time.sleep(0.05)
    return p, addr


def _finish(p, tmp_path, timeout=60):
    try:
        rc = p.wait(timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = "hung"
    log = (tmp_path / "robotd.log").read_text()
    return rc, "\n".join(ln for ln in log.splitlines() if "leaked" not in ln and not ln.startswith(" - "))


def _parked_at(tmp_path, park):
    ticks = load_ticks(str(tmp_path / "rec"))
    q_ref = ticks["q_ref"][-1]
    arms = [q_ref[0:6], q_ref[7:13]]                  # left_joint1-6 (7: its finger), right_joint1-6
    return all(np.allclose(q, park, atol=0.02) for q in arms), np.round(arms, 3).tolist()


def test_off_while_a_client_solves_ik_exits_0(tmp_path):
    p, addr = _start(tmp_path)
    agent = robot.connect(addr, name="agent")
    T0 = agent.T("left")
    targets = []
    for k in range(1500):                             # several seconds of IK on the agent's connection thread
        T = T0.copy()
        T[:3, 3] += [0.002 * (k % 30), 0.002 * (k // 30) % 0.06, 0.0]
        targets.append(T)

    def solve():
        try:
            agent.reachable(targets, "left", free="yaw")
        except robot.RobotError:                      # the driver went away under it
            pass
    threading.Thread(target=solve, daemon=True).start()
    time.sleep(1.0)
    robot.connect(addr, name="dashboard/control")._call("shutdown")       # the dashboard's OFF
    rc, log = _finish(p, tmp_path)
    assert rc == 0, log[-3000:]
    assert "robotd: closed" in log


def test_ctrl_c_parks_and_a_second_signal_does_not_cut_it_short(tmp_path):
    p, addr = _start(tmp_path, park=PARK)
    time.sleep(0.5)
    p.send_signal(signal.SIGINT)                      # the park: ~1.4 s per arm, one after the other
    time.sleep(0.5)
    p.send_signal(signal.SIGINT)
    time.sleep(0.3)
    p.send_signal(signal.SIGTERM)
    rc, log = _finish(p, tmp_path)
    assert rc == 0, log[-3000:]
    assert "robotd: interrupted" in log and log.count("while closing") == 2 and "Traceback" not in log
    ok, arms = _parked_at(tmp_path, PARK)
    assert ok, arms
