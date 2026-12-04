"""The live check: ORA's SAM3 and Contact-GraspNet services, reached through the vision proxy as an episode reaches
them (bound by ORA's readiness report), on a real r.cameras() frame of stack_bowls seed 0, against the bowl's true
pose from robotd's evaluator. Test-only: the truth comes through the control socket, which no sandbox reaches.

Skipped unless VISION_LIVE=1, with $ORA_PYTHON and $ORA_SERVICE_REPORT (a report or its directory). It starts a
simulated robotd, so run it under the simulation lock:

    VISION_LIVE=1 flock $ROBOT_HOME/sim.lock heavy python -m pytest -q -s tests/test_vision_live.py

It sends five requests to the services, one at a time (ground, segment, ground, grasps; readiness first), and prints
the numbers it checks.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

pytestmark = pytest.mark.skipif(os.environ.get("VISION_LIVE") != "1", reason="VISION_LIVE=1: uses the live services")


@pytest.fixture(scope="module")
def station(tmp_path_factory):
    import agent_run as ar
    import robot
    run = tmp_path_factory.mktemp("live")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctl = tempfile.mkdtemp(prefix="robotd-live-", dir="/tmp")
    os.makedirs(os.path.join(ctl, "ctl"))
    proc = subprocess.Popen([sys.executable, "-m", "robotd.server", "--sim", "yam", "--scene", "stack_bowls",
                             "--seed", "0", "--addr", f"tcp:127.0.0.1:{port}",
                             "--control-addr", f"unix:{ctl}/ctl/control.sock", "--ready-file", f"{ctl}/ctl/ready"],
                            cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT), stdout=open(run / "robotd.log", "w"),
                            stderr=subprocess.STDOUT)
    t0 = time.time()
    while not os.path.exists(f"{ctl}/ctl/ready"):
        assert proc.poll() is None and time.time() - t0 < 180, open(run / "robotd.log").read()[-2000:]
        time.sleep(0.2)
    r = robot.connect(f"tcp:127.0.0.1:{port}", name="vision-live")
    frames = r.cameras()
    poses = ar.control(ctl, {"op": "evaluate", "settle_s": 0.0})["verdict"]["poses"]
    yield r, frames, poses, run
    r.close() if hasattr(r, "close") else None
    try:
        ar.control(ctl, {"op": "shutdown"}, timeout=30)
        proc.wait(60)
    except Exception:                                    # noqa: BLE001
        proc.kill()


@pytest.fixture(scope="module")
def client(station):
    import agent_run_real as arr
    import vision
    _, _, _, run = station
    os.makedirs(run / "logs", exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="vision-live-", dir="/tmp")
    os.makedirs(os.path.join(tmp, "sock"))
    report = arr.vision_report(os.environ.get("ORA_SERVICE_REPORT"))
    proc, info = arr.start_vision(os.environ["ORA_PYTHON"], report, str(run), tmp)
    yield vision.connect(f"unix:{tmp}/sock/vision.sock"), info, run
    arr.stop_vision(proc, None)


def test_a_bowl_grounded_by_text_lies_where_robotd_has_it_and_grasps_land_on_it(station, client):
    r, frames, poses, _ = station
    v, info, run = client
    assert info["bound"] and info["report"]["sha256"]
    top = frames["top"]
    blue = np.asarray(poses["blue_bowl"][:3])
    out = {"true_blue_bowl_xyz": blue.round(4).tolist(), "services": info["services"]}

    t = time.time()
    (b,) = v.ground(top, "blue bowl", k=1)
    out["ground_s"] = round(time.time() - t, 3)
    xy_err = float(np.linalg.norm(np.median(b.points[:, :2], axis=0) - blue[:2]))
    out.update(ground_score=b.score, mask_pixels=int(b.mask.sum()), points=len(b.points),
               points_xy_median_error_m=round(xy_err, 4), center=b.center.round(4).tolist(),
               center_xy_error_m=round(float(np.linalg.norm(b.center[:2] - blue[:2])), 4),
               points_z_range=[round(float(b.points[:, 2].min()), 4), round(float(b.points[:, 2].max()), 4)],
               points_z_p50_p99=[round(float(np.percentile(b.points[:, 2], q)), 4) for q in (50, 99)],
               support_z_m=b.info["localization"]["support_z_m"])

    v_px, u_px = np.argwhere(b.mask).mean(axis=0).round().astype(int)
    t = time.time()
    parts = v.segment(top, [(int(u_px), int(v_px))], k=1)
    out["segment_s"] = round(time.time() - t, 3)
    out["segment_iou_with_ground"] = round(float((parts[0].mask & b.mask).sum() / (parts[0].mask | b.mask).sum()), 3)

    arm = "left" if blue[1] > 0 else "right"
    t = time.time()
    g = v.grasps(top, b.mask, arm, scene=[top, frames[f"{arm}_wrist"]], k=3)
    out["grasps_s"] = round(time.time() - t, 3)
    out.update(arm=arm, grasps=len(g), scores=g.score.round(3).tolist(), widths=g.width.round(4).tolist(),
               rejected=len(g.rejected), scene=g.meta["scene"], latency_ms=g.meta.get("latency_ms"),
               tcp_xyz=[T[:3, 3].round(4).tolist() for T in g.T],
               tcp_xy_from_bowl_axis_m=[round(float(np.linalg.norm(T[:2, 3] - blue[:2])), 4) for T in g.T],
               approach_down_cos=[round(float(-T[2, 2]), 3) for T in g.T],
               approach=[T[:3, 2].round(3).tolist() for T in g.T],
               # a rim pinch closes across the wall: the closing line (local y) about radial from the bowl's axis
               closing_radial_cos=[round(abs(float(T[:2, 1] @ (T[:2, 3] - blue[:2]))) /
                                         max(1e-9, float(np.linalg.norm(T[:2, 1]) * np.linalg.norm(T[:2, 3] - blue[:2]))), 3)
                                   for T in g.T],
               contact_to_tcp_m=[round(float(np.min(np.linalg.norm(
                   (top.T[:3, :3] @ g.raw["contacts"].T).T + top.T[:3, 3] - T[:3, 3], axis=1))), 4) for T in g.T])
    for name, poses in (("contact", g.T), ("pregrasp", g.pre)):     # reported, not checked: grasp_plan leaves it out
        reach = r.reachable(list(poses), ee=arm, free="yaw180") if len(g) else []
        out[f"reachable_{name}"] = [x["why"] or "ok" for x in reach]
    print("\nLIVE " + json.dumps(out, default=str))
    (run / "live.json").write_text(json.dumps(out, indent=1, default=str))
    assert xy_err < 0.015                                 # the bowl's visible points centre on its true place
    # table to rim: the bowl is 36 mm high on the table at z = 0; a few edge pixels may stand a little higher
    assert -0.005 < b.points[:, 2].min() and np.percentile(b.points[:, 2], 99) < 0.045 and b.points[:, 2].max() < 0.06
    assert len(g) >= 1
    for T in g.T:                                         # on the bowl: within its rim (40 mm) plus 2 cm, rim height
        assert np.linalg.norm(T[:2, 3] - blue[:2]) < 0.06 and -0.01 < T[2, 3] < 0.08
        assert np.isclose(np.linalg.det(T[:3, :3]), 1.0, atol=1e-6)
