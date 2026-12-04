"""The simulated station's camera process (robotd/camerad.py --sim): robotd --cameras ADDR names it, it renders from the
state robotd's control socket gives (camera_state), its frames are robotd's own render of that state, the state never
reaches the agent, a lockstep grab shows the world as the request found it, and robotd keeps controlling when camerad
fails."""
import os
import signal
import subprocess
import sys
import threading
import time

import mujoco
import numpy as np
import pytest

import robot
from robot import rpc
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.description import description
from robotd.server import Driver, serve, sim_scene

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def start_robotd(tmp_path, scene="pick_cube", seed=None, realtime=False, task=None):
    """robotd in this process, as `robotd.server --sim yam --cameras unix:cam.sock --control-addr unix:ctl.sock`."""
    _, cfg = sim_scene(scene, seed)
    b = MujocoYamBackend(cfg, realtime=realtime)
    desc = description()
    addrs = {k: f"unix:{tmp_path}/{k}.sock" for k in ("agent", "ctl", "cam")}
    desc["camera_addr"] = addrs["cam"]
    d = Driver(b, desc, task=task or {"name": scene, "seed": seed, "args": {}})
    ready = str(tmp_path / "robotd.ready")
    threading.Thread(target=serve, args=(d, addrs["agent"], ready, addrs["ctl"]), daemon=True).start()
    for _ in range(200):
        if os.path.exists(ready):
            break
        time.sleep(0.05)
    return d, b, addrs


def start_camerad(tmp_path, addrs, name="camerad"):
    ready = tmp_path / f"{name}.ready"
    if ready.exists():
        ready.unlink()
    p = subprocess.Popen([sys.executable, "-m", "robotd.camerad", "--sim", "--state", addrs["ctl"], "--addr",
                          addrs["cam"], "--ready-file", str(ready)], cwd=REPO,
                         env=dict(os.environ, PYTHONPATH=REPO, PYTHONUNBUFFERED="1"),
                         stdout=open(tmp_path / f"{name}.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while not ready.exists():
        assert p.poll() is None, (tmp_path / f"{name}.log").read_text()
        assert time.time() - t0 < 120, "camerad was not ready in 120 s"
        time.sleep(0.1)
    return p


@pytest.fixture
def procs():
    out = []
    yield out
    for p in out:
        if p.poll() is None:
            p.kill()
            p.wait(10)


def same_frames(a: dict, b: dict):
    """camerad's frames (robot.Frame) against robotd's own (dicts): depth, K, T and t exactly; colour within the
    renderer's own repeatability. The EGL renderer is not bit-exact in colour: robotd rendering one state twice in one
    context gave up to 18 pixels of 400 000 off by 1 (of 255) on this host (2026-12-03), depth always exact. So: every
    colour value within 1, and fewer than 0.05 % of the pixels different at all."""
    assert sorted(a) == sorted(b)
    for n in a:
        fa, fb = a[n], b[n]
        same_colour(fa.rgb, fb["rgb"], n)
        assert (fa.depth is None and "depth" not in fb) or np.array_equal(fa.depth, fb["depth"]), n
        assert np.array_equal(fa.K, fb["K"]) and np.array_equal(fa.T, fb["T"]) and fa.t == fb["t"], n


def same_colour(x, y, what=""):
    d = np.abs(x.astype(int) - y.astype(int))
    assert d.max() <= 1, f"{what}: a colour value differs by {d.max()}"
    assert np.mean(d.max(axis=2) > 0) < 5e-4, f"{what}: {np.mean(d.max(axis=2) > 0):.4%} of the pixels differ"


def forward(driver, b):
    """robotd's positions for its configuration now. After a physics step MuJoCo's body positions are those the step
    began with (one 2 ms step behind qpos); camerad poses its model from qpos itself."""
    with driver.lock, b.lock:
        mujoco.mj_forward(b.model, b.data)


def test_camerad_frames_are_robotds_own_render(tmp_path, procs):
    """All four cameras of stack_bowls with the arms and a bowl moved: camerad's frames (colour, depth, K, T, t) are the
    ones robotd's own camera path renders for that state (same_frames: depth, K, T, t exact; colour within the
    renderer's own repeatability)."""
    d, b, addrs = start_robotd(tmp_path, "stack_bowls", seed=0)
    procs.append(start_camerad(tmp_path, addrs))
    r = robot.connect(addrs["agent"], name="test")
    q = r.state().q(S.ARM_JOINTS["left"])
    r.move(q + np.array([0.4, 0.1, 0.1, 0.3, 0.3, 0.6]), joints=S.ARM_JOINTS["left"], duration=1.0)
    r.move(r.state().q(S.ARM_JOINTS["right"]) + np.array([-0.3, 0.1, 0.1, 0, 0, 0]), joints=S.ARM_JOINTS["right"],
           duration=1.0)
    bowl = next(o.name for o in b.cfg.objects if not o.fixed)
    with d.lock:
        T = b.object_pose(bowl)
        b.set_object_pose(bowl, T[:3, 3] + [0.03, -0.02, 0.0], quat=(0.9659, 0, 0, 0.2588))
    forward(d, b)
    got = r.cameras(depth=True)
    assert sorted(got) == sorted(S.CAMERA_NAMES)
    own = b.cameras(depth=True)                             # what robotd's `cameras` op returns without --cameras
    same_frames(got, own)
    assert got["front"].rgb.shape == (480, 848, 3) and got["top"].depth.shape == (480, 640)
    r.close()


def test_the_state_never_reaches_the_agent(tmp_path, procs):
    """camera_state (object poses) is served on the control socket only: robotd's agent socket and camerad's socket
    refuse it, and a frame carries rgb, depth, K, T and t, nothing else."""
    d, b, addrs = start_robotd(tmp_path, "pick_cube")
    procs.append(start_camerad(tmp_path, addrs))
    r = robot.connect(addrs["agent"], name="agent")
    for op in ("camera_state", "camera_scene"):
        with pytest.raises(robot.InvalidCommand, match="unknown request"):
            r._call(op)
        s = rpc.connect(addrs["cam"])
        rpc.send(s, {"op": op})
        rep = rpc.recv(s)
        s.close()
        assert rep["ok"] is False and "camerad answers hello, cameras, show and views" in rep["error"]["message"]
    with pytest.raises(robot.NotSupported, match="served by camerad"):     # nor frames from robotd itself
        r._call("cameras")
    s = rpc.connect(addrs["cam"])
    rpc.send(s, {"op": "cameras", "names": None, "depth": True})
    frames = rpc.recv(s)["result"]
    s.close()
    assert all(set(f) == {"rgb", "depth", "K", "T", "t"} for f in frames.values())
    s = rpc.connect(addrs["ctl"])                           # where it is served
    rpc.send(s, {"op": "camera_state"})
    st = rpc.recv(s)["result"]
    s.close()
    assert len(st["qpos"]) == b.model.nq and st["t"] == b.data.time
    r.close()


def test_robotd_in_simulation_needs_the_control_socket_for_camerad(tmp_path):
    p = subprocess.run([sys.executable, "-m", "robotd.server", "--sim", "yam", "--scene", "empty", "--addr",
                        f"unix:{tmp_path}/a.sock", "--cameras", f"unix:{tmp_path}/c.sock"], cwd=REPO,
                       env=dict(os.environ, PYTHONPATH=REPO), capture_output=True, text=True, timeout=120)
    assert p.returncode == 2 and "needs --control-addr" in p.stderr


def test_lockstep_frames_show_the_state_at_the_request(tmp_path, procs):
    """Lockstep: the world moves only inside a blocking request; a grab shows it exactly as the request found it (its t
    is the robot's, and the image robotd's own render of it), however long since the last one."""
    d, b, addrs = start_robotd(tmp_path, "pick_cube")
    procs.append(start_camerad(tmp_path, addrs))
    r = robot.connect(addrs["agent"], name="test")
    assert r.lockstep
    f0 = r.cameras(["left_wrist", "top"], depth=False)
    assert f0["top"].t == f0["left_wrist"].t == b.data.time
    m = r.move(r.state().q(S.ARM_JOINTS["left"]) + np.array([0.5, 0.1, 0.1, 0, 0, 0]), joints=S.ARM_JOINTS["left"],
               duration=2.0, wait=False)                    # started, but nothing advances until a blocking call
    time.sleep(0.3)
    f1 = r.cameras(["left_wrist", "top"], depth=False)
    assert f1["top"].t == f0["top"].t
    same_colour(f1["left_wrist"].rgb, f0["left_wrist"].rgb, "left_wrist again")
    r.step(ticks=10)                                         # 10 x 40 ms of the move
    f2 = r.cameras(["left_wrist", "top"], depth=False)
    assert f2["top"].t == b.data.time and abs(f2["top"].t - f0["top"].t - 0.4) < 1e-6
    assert np.mean(f2["left_wrist"].rgb != f0["left_wrist"].rgb) > 0.05      # the wrist camera moved with the arm
    forward(d, b)
    same_frames(r.cameras(["left_wrist", "top"], depth=False), b.cameras(["left_wrist", "top"], depth=False))
    assert m.result().status == "done"
    r.close()


def test_robotd_keeps_controlling_when_camerad_fails(tmp_path, procs):
    """Wall clock: camerad killed, r.cameras() raises an error naming camerad, robotd's loop and the arms go on; a new
    camerad serves frames again to the same connection."""
    d, b, addrs = start_robotd(tmp_path, "pick_cube", realtime=True)
    cam = start_camerad(tmp_path, addrs)
    procs.append(cam)
    r = robot.connect(addrs["agent"], name="test")
    f = r.cameras(["top"], depth=True)["top"]
    assert f.rgb.shape == (480, 640, 3) and f.t <= r.state().t
    cam.send_signal(signal.SIGKILL)
    cam.wait(10)
    with pytest.raises(robot.RobotError, match=f"camerad at {addrs['cam']}"):
        r.cameras(["top"])
    t0 = r.state().t
    res = r.move(r.state().q(S.ARM_JOINTS["left"]) + np.array([0.3, 0, 0, 0, 0, 0]), joints=S.ARM_JOINTS["left"],
                 duration=1.0)
    assert res.status == "done" and r.state().t - t0 >= 1.0
    with pytest.raises(robot.RobotError, match="camerad"):
        r.cameras(["top"])
    procs.append(start_camerad(tmp_path, addrs, name="camerad2"))
    f = r.cameras(["top"], depth=False)["top"]
    assert f.rgb.shape == (480, 640, 3) and f.t > t0
    assert b.timing["resyncs"] == 0
    r.close()


def test_camerad_refuses_a_scene_other_than_robotds(tmp_path):
    """camerad builds the scene from what robotd says it built; a build that renders differently (here robotd claims
    seed 1 of a seed-0 world) is refused before any frame."""
    from robotd.camerad import SimCameras
    _, _, addrs = start_robotd(tmp_path, "stack_bowls", seed=0, task={"name": "stack_bowls", "seed": 1, "args": {}})
    with pytest.raises(RuntimeError, match="renders a different scene"):
        SimCameras(addrs["ctl"])


def test_camerad_without_robotd_says_so(tmp_path):
    p = subprocess.run([sys.executable, "-m", "robotd.camerad", "--sim", "--state", f"unix:{tmp_path}/none.sock",
                        "--addr", f"unix:{tmp_path}/cam.sock"], cwd=REPO, env=dict(os.environ, PYTHONPATH=REPO),
                       capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "no simulated state from robotd" in p.stderr


@pytest.mark.parametrize("scene", ["stack_bowls", "fold_flat_towel"])
def test_the_state_poses_everything_a_render_reads(scene):
    """A second model posed from camera_state has every position a render reads equal to robotd's for that state:
    bodies, geoms, cameras, lights and (cloth) the flex vertices."""
    _, cfg = sim_scene(scene, 0 if scene == "stack_bowls" else None)
    a, b = MujocoYamBackend(cfg), MujocoYamBackend(cfg)
    for _ in range(200):                                     # objects settle, cloth falls
        a.advance(0.004)
    a.data.qpos[a.qadr[:6]] += [0.2, 0.3, -0.2, 0.1, 0.2, 0.3]
    mujoco.mj_forward(a.model, a.data)
    b.set_camera_state(a.camera_state())
    for k in ("xpos", "xmat", "geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir",
              "flexvert_xpos"):
        assert np.array_equal(getattr(a.data, k), getattr(b.data, k)), k
    assert b.data.time == a.data.time
    if scene == "fold_flat_towel":
        assert b.model.nflex and len(a.camera_state()["qpos"]) == a.model.nq > 1000
