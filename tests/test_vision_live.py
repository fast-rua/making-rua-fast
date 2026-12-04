"""The live check: the SAM3 and Contact-GraspNet services, reached through the vision proxy as an episode reaches them
(started by the launcher's start_vision, under this Python, the services at $VISION_SERVICES or the proxy's default),
on a real r.cameras() frame of stack_bowls seed 0, against the bowl's true pose from robotd's evaluator. Test-only:
the truth comes through the control socket, which no sandbox reaches.

Skipped unless VISION_LIVE=1. It starts a simulated robotd, so run it under the simulation lock:

    VISION_LIVE=1 flock $ROBOT_HOME/sim.lock heavy python -m pytest -q -s tests/test_vision_live.py

It sends the services a few requests, one at a time (readiness, ground, segment, grasps on the top camera's own
points, grasps on the top and wrist cameras' points, and each again for its latency), and prints the numbers it checks.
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
    proc, info = arr.start_vision(str(run), tmp)
    yield vision.connect(f"unix:{tmp}/sock/vision.sock"), info, run
    arr.stop_vision(proc, None)


def timed(fn, n=3):
    """fn's answer and its wall times (s), n calls."""
    out, times = None, []
    for _ in range(n):
        t = time.time()
        out = fn()
        times.append(round(time.time() - t, 3))
    return out, times


def test_a_bowl_grounded_by_text_lies_where_robotd_has_it_and_grasps_land_on_it(station, client):
    import vision
    r, frames, poses, _ = station
    v, info, run = client
    assert set(info["services"]) == {"sam3", "contact_graspnet"}
    top = frames["top"]
    blue = np.asarray(poses["blue_bowl"][:3])
    out = {"true_blue_bowl_xyz": blue.round(4).tolist(), "services": info["services"], "image": list(top.rgb.shape)}

    found, out["ground_s"] = timed(lambda: v.ground(top, "blue bowl", k=1))
    assert len(found.scores) == 1
    mask = found.masks[0]
    pts = vision.world_points(top, mask)
    xy_err = float(np.linalg.norm(np.median(pts[:, :2], axis=0) - blue[:2]))
    out.update(ground_score=round(float(found.scores[0]), 3), box=np.round(found.boxes[0], 1).tolist(),
               mask_pixels=int(mask.sum()), points=len(pts), points_xy_median_error_m=round(xy_err, 4),
               points_z_range=[round(float(pts[:, 2].min()), 4), round(float(pts[:, 2].max()), 4)],
               points_z_p50_p99=[round(float(np.percentile(pts[:, 2], q)), 4) for q in (50, 99)])
    three, out["ground_k3_s"] = timed(lambda: v.ground(top, "bowl", k=3), 1)
    out["ground_k3_scores"] = np.round(three.scores, 3).tolist()

    v_px, u_px = np.argwhere(mask).mean(axis=0).round().astype(int)
    (point,), out["segment_s"] = timed(lambda: v.segment(top, [(int(u_px), int(v_px))]))
    out["segment_scores"] = np.round(point.scores, 3).tolist()
    out["segment_iou_with_ground"] = [round(float((m & mask).sum() / (m | mask).sum()), 3) for m in point.masks]
    eight, out["segment_8_points_s"] = timed(lambda: v.segment(top, [(int(u_px) + 3 * i, int(v_px)) for i in range(8)]), 1)
    assert len(eight) == 8

    arm = "left" if blue[1] > 0 else "right"
    g, out["grasps_s"] = timed(lambda: v.grasps(top, mask))
    T = vision.tcp_poses(top, g.poses)
    wrist = frames[f"{arm}_wrist"]
    scene = np.vstack([vision.world_points(top), vision.world_points(wrist)])
    g2, out["grasps_two_views_s"] = timed(lambda: v.grasps(top, mask, scene=scene), 1)
    out.update(arm=arm, grasps=len(g.scores), scores=np.round(g.scores[:8], 3).tolist(),
               widths=np.round(g.widths[:8], 4).tolist(), input=g.info, scene_points=len(vision.camera_points(top)),
               two_views=len(g2.scores), two_views_scene_points=len(scene), two_views_input=g2.info,
               tcp_xyz=[x[:3, 3].round(4).tolist() for x in T[:8]],
               tcp_xy_from_bowl_axis_m=[round(float(np.linalg.norm(x[:2, 3] - blue[:2])), 4) for x in T[:8]],
               approach_down_cos=[round(float(-x[2, 2]), 3) for x in T[:8]],
               # a rim pinch closes across the wall: the closing line (local y) about radial from the bowl's axis
               closing_radial_cos=[round(abs(float(x[:2, 1] @ (x[:2, 3] - blue[:2]))) /
                                         max(1e-9, float(np.linalg.norm(x[:2, 1]) * np.linalg.norm(x[:2, 3] - blue[:2]))), 3)
                                   for x in T[:8]])
    pre = T.copy()
    pre[:, :3, 3] -= 0.04 * T[:, :3, 2]
    for name, P in (("contact", T[:8]), ("pregrasp", pre[:8])):     # reported, not checked
        out[f"reachable_{name}"] = [x["why"] or "ok" for x in r.reachable(list(P), ee=arm, free="yaw180")]
    print("\nLIVE " + json.dumps(out, default=str))
    (run / "live.json").write_text(json.dumps(out, indent=1, default=str))
    calls = [json.loads(x) for x in open(run / "vision" / "calls.jsonl")]
    assert all(c["ok"] for c in calls) and {c["op"] for c in calls} == {"hello", "ground", "segment", "grasps"}
    assert xy_err < 0.015                                 # the bowl's visible points centre on its true place
    # table to rim: the bowl is 36 mm high on the table at z = 0; a few edge pixels may stand a little higher
    assert -0.005 < pts[:, 2].min() and np.percentile(pts[:, 2], 99) < 0.045 and pts[:, 2].max() < 0.06
    assert len(g.scores) >= 1 and len(g2.scores) >= 1 and list(g.scores) == sorted(g.scores, reverse=True)
    for x in T:                                           # on the bowl: within its rim (40 mm) plus 2 cm, rim height
        assert np.linalg.norm(x[:2, 3] - blue[:2]) < 0.06 and -0.01 < x[2, 3] < 0.08
        assert np.isclose(np.linalg.det(x[:3, :3]), 1.0, atol=1e-5)
