"""RoboPaint on MuJoCo YAM station: task discovery, upstream truth/grader parity, brush engines,
privilege boundary, MuJoCo texture UV orientation, handle hard-stop, and cross-process camerad --sim sync."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import mujoco
import numpy as np
from PIL import Image
import pytest

import robot
from robot import rpc
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.description import description
from robotd.server import Driver, serve, sim_scene
import tasks
from tasks import robopaint as RP
from tasks.robopaint_engine import Wells, make_painter, sheets_from_inst
from tasks.robopaint_score import score_painter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KAISHU_DIR = os.path.join(REPO, "tasks", "robopaint_data", "kaishu-yongzibafa-i00")
SUNFLOWERS_DIR = os.path.join(REPO, "tasks", "robopaint_data", "acrylic-sunflowers-i00")


def _pose_down(x: float, y: float, z: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = RP.TIP_DOWN_R
    T[:3, 3] = [x, y, z]
    return T


def _start_robotd(tmp_path, scene_name: str, seed: int = 0, with_camerad: bool = True):
    task, cfg = sim_scene(scene_name, seed)
    b = MujocoYamBackend(cfg, realtime=False)
    desc = description()
    for cam, info in (cfg.extra_cameras or {}).items():
        desc["cameras"][cam] = info.get("description") or f"fixed camera ({cam})"
    if cfg.public_spec:
        desc["robopaint"] = cfg.public_spec
    addrs = {k: f"unix:{tmp_path}/{k}.sock" for k in ("agent", "ctl", "cam")}
    if with_camerad:
        desc["camera_addr"] = addrs["cam"]
    d = Driver(b, desc, evaluator=task.evaluate, task={"name": scene_name, "seed": seed, "args": {}})
    ready = str(tmp_path / "robotd.ready")
    threading.Thread(target=serve, args=(d, addrs["agent"], ready, addrs["ctl"]), daemon=True).start()
    for _ in range(200):
        if os.path.exists(ready):
            break
        time.sleep(0.05)
    assert os.path.exists(ready), "robotd did not start"
    return d, b, addrs


def _start_camerad(tmp_path, addrs, name: str = "camerad"):
    ready = tmp_path / f"{name}.ready"
    p = subprocess.Popen(
        [sys.executable, "-m", "robotd.camerad", "--sim", "--state", addrs["ctl"],
         "--addr", addrs["cam"], "--ready-file", str(ready)],
        cwd=REPO,
        env=dict(os.environ, PYTHONPATH=REPO, PYTHONUNBUFFERED="1"),
        stdout=open(tmp_path / f"{name}.log", "w"),
        stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    while not ready.exists():
        assert p.poll() is None, (tmp_path / f"{name}.log").read_text()
        assert time.time() - t0 < 120, "camerad did not start in 120 s"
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


def _same_frames(a: dict, b: dict):
    assert sorted(a) == sorted(b)
    for n in a:
        fa, fb = a[n], b[n]
        diff = np.abs(fa.rgb.astype(int) - fb["rgb"].astype(int))
        assert diff.max() <= 1, f"{n}: max rgb diff {diff.max()}"
        assert float(np.mean(diff.max(axis=2) > 0)) < 5e-4, f"{n}: too many differing pixels"
        assert (fa.depth is None and "depth" not in fb) or np.array_equal(fa.depth, fb["depth"]), n
        assert np.array_equal(fa.K, fb["K"]) and np.array_equal(fa.T, fb["T"]) and fa.t == fb["t"], n


def _collect_keys(obj) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _collect_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            keys |= _collect_keys(v)
    return keys


BUNDLED_TASKS = (
    "robopaint_kaishu_yongzibafa",
    "robopaint_acrylic_rainbow",
    "robopaint_acrylic_tulip",
    "robopaint_acrylic_bauhaus",
    "robopaint_acrylic_sunrise",
    "robopaint_acrylic_sunflowers",
)


def test_task_registration_and_workspace_files():
    all_t = tasks.all_tasks()
    for name in BUNDLED_TASKS:
        assert name in all_t
        t = tasks.get(name)
        assert t.robot == "yam_station"
        assert t.ends_at_finish is True
        files = t.files_for(0)
        assert "target.png" in files and os.path.isfile(files["target.png"])
        assert np.asarray(Image.open(files["target.png"]).convert("RGB")).shape == (1024, 1024, 3)


def test_truth_sha_and_official_target_match():
    truth_k = RP._load_truth_cached(KAISHU_DIR)
    assert truth_k.sha == "f89072f2b02625dd"
    ref_img = np.asarray(Image.open(os.path.join(KAISHU_DIR, "target.png")).convert("RGB"))
    gen_img = truth_k.image()
    assert int(np.abs(ref_img.astype(int) - gen_img.astype(int)).max()) == 0

    truth_s = RP._load_truth_cached(SUNFLOWERS_DIR)
    assert truth_s.sha == "9f5713a348164819"

    for slug in ("acrylic-rainbow-i00", "acrylic-tulip-i00", "acrylic-bauhaus-i00", "acrylic-sunrise-i00"):
        tdir = os.path.join(REPO, "tasks", "robopaint_data", slug)
        inst = RP._load_raw_instance(tdir)
        truth = RP._load_truth_cached(tdir)
        assert truth.sha == inst["target"]["truth_sha"]


def test_no_privileged_leak_in_public_spec():
    forbidden = {
        "center_xy", "surface_z", "plate_center_xy", "plate_top_z",
        "truth", "truth_sha", "preset_json", "width_cm", "drag_cm", "offset_cm",
    }
    for name in BUNDLED_TASKS:
        cfg = tasks.get(name).scene(0)
        assert cfg.public_spec is not None
        leaked = forbidden & _collect_keys(cfg.public_spec)
        assert not leaked, f"{name}: privileged keys leaked into public_spec: {sorted(leaked)}"


def test_calligraphy_engine_and_strict_process_rules():
    inst = RP._yam_instance(KAISHU_DIR)
    truth = RP._load_truth_cached(KAISHU_DIR)
    p = make_painter(inst, sheets_from_inst(inst), Wells(inst["wells"]))
    main = p.sheets["main"]
    pr = p.sheets["practice"]
    cx, cy, z = main.center[0], main.center[1], main.z

    # Dry stroke leaves no ink and counts as a dry stroke
    assert p.brush_rgb() is None
    for s in np.linspace(0, 1, 15):
        p.sample(np.array([cx + 0.03 - 0.06 * s, cy, z - 0.008]), RP.TIP_DOWN_R)
    p.sample(np.array([cx - 0.03, cy, z + 0.03]), RP.TIP_DOWN_R)
    assert p.stats["dry_strokes"] == 1
    assert len(p.strokes) == 1 and p.strokes[0]["inked"] is False
    assert float(p.ink["main"].max()) == 0.0

    # Dip loads ink and changes tuft colour
    wx, wy = p.wells.xy[0]
    p.sample(np.array([wx, wy, p.wells.surface_z - 0.002]), RP.TIP_DOWN_R)
    p.sample(np.array([wx, wy, p.wells.surface_z + 0.03]), RP.TIP_DOWN_R)
    assert p.stats["n_dips"] == 1
    assert p.brush_rgb() is not None and max(p.brush_rgb()) < 0.2

    # Practice stroke does not count as an inked main stroke
    for s in np.linspace(0, 1, 15):
        p.sample(np.array([pr.center[0] + 0.03 - 0.06 * s, pr.center[1], pr.z - 0.008]), RP.TIP_DOWN_R)
    p.sample(np.array([pr.center[0] - 0.03, pr.center[1], pr.z + 0.03]), RP.TIP_DOWN_R)
    assert sum(1 for st in p.strokes if st.get("sheet") == "practice" and st.get("inked")) == 1
    assert sum(1 for st in p.strokes if st.get("sheet") == "main" and st.get("inked")) == 0

    # Scribble (zigzag back-and-forth) on main sheet violates strict scribble rule
    for i in range(250):
        x = cx + 0.015 * np.sin(i * 0.45)
        y = cy + 0.015 * np.cos(i * 0.37)
        p.sample(np.array([x, y, z - 0.006]), RP.TIP_DOWN_R)
    p.sample(np.array([cx, cy, z + 0.03]), RP.TIP_DOWN_R)
    p.finish()
    res = score_painter(p, inst, truth)
    assert res["n_strokes"] == 1.0
    assert res["n_practice_strokes"] == 1.0
    assert res["scribble_ok"] == 0.0
    assert res["strict_ok"] is False
    assert res["success"] is False


def test_mypaint_determinism_and_well_switching():
    inst = RP._yam_instance(SUNFLOWERS_DIR)
    truth = RP._load_truth_cached(SUNFLOWERS_DIR)

    def run_once():
        p = make_painter(inst, sheets_from_inst(inst), Wells(inst["wells"]))
        try:
            main = p.sheets["main"]
            cx, cy, z = main.center[0], main.center[1], main.z
            c_seen = []
            for widx, dy in ((0, 0.03), (5, -0.03)):
                wx, wy = p.wells.xy[widx]
                p.sample(np.array([wx, wy, p.wells.surface_z - 0.002]), RP.TIP_DOWN_R)
                p.sample(np.array([wx, wy, p.wells.surface_z + 0.03]), RP.TIP_DOWN_R)
                c_seen.append(p.brush_rgb())
                for s in np.linspace(0, 1, 25):
                    p.sample(np.array([cx + 0.04 - 0.08 * s, cy + dy, z - 0.006]), RP.TIP_DOWN_R)
                p.sample(np.array([cx - 0.04, cy + dy, z + 0.03]), RP.TIP_DOWN_R)
            p.finish()
            return p.display_u8("main").copy(), c_seen, score_painter(p, inst, truth)
        finally:
            p.close()

    img1, c1, res1 = run_once()
    img2, c2, res2 = run_once()
    assert np.array_equal(img1, img2), "MyPaintPainter output must be bit-for-bit deterministic"
    assert c1[0] != c1[1] and c1 == c2
    assert res1["n_strokes"] == 2.0 and res1["strict_ok"] is True
    assert res1["de_mean"] == res2["de_mean"]


def test_scene_uv_orientation_and_clear_start():
    cfg = tasks.get("robopaint_kaishu_yongzibafa").scene(0)
    be = MujocoYamBackend(cfg)
    try:
        cams0 = be.cameras(["canvas_cam", "practice_cam"])
        # Both overhead cameras start 100% unobstructed by the robot arm
        assert int((cams0["canvas_cam"]["depth"] < 0.55).sum()) == 0
        assert int((cams0["practice_cam"]["depth"] < 0.40).sum()) == 0
        # Depth at center matches z_cam - (z_sheet + 2e-4)
        assert abs(float(cams0["canvas_cam"]["depth"][512, 512]) - 0.5998) < 5e-4

        # Dip and draw strictly in the far-left (+x, +y) quadrant of the main sheet -> top-left of canvas_cam
        p = be.painter
        wx, wy = p.wells.xy[0]
        p.sample(np.array([wx, wy, p.wells.surface_z - 0.002]), RP.TIP_DOWN_R)
        p.sample(np.array([wx, wy, p.wells.surface_z + 0.03]), RP.TIP_DOWN_R)
        main = p.sheets["main"]
        for s in np.linspace(0, 1, 20):
            p.sample(np.array([main.center[0] + 0.06 - 0.03 * s, main.center[1] + 0.06, main.z - 0.008]), RP.TIP_DOWN_R)
        p.sample(np.array([main.center[0] + 0.03, main.center[1] + 0.06, main.z + 0.03]), RP.TIP_DOWN_R)

        cams1 = be.cameras(["canvas_cam"])
        delta = np.abs(cams1["canvas_cam"]["rgb"].astype(int) - cams0["canvas_cam"]["rgb"].astype(int)).max(axis=-1) > 40
        tl = int(delta[:512, :512].sum())
        tr = int(delta[:512, 512:].sum())
        bl = int(delta[512:, :512].sum())
        br = int(delta[512:, 512:].sum())
        assert tl > 500 and tr == 0 and bl == 0 and br == 0, f"wrong UV orientation: TL={tl} TR={tr} BL={bl} BR={br}"
    finally:
        be.close()


def test_robotd_and_camerad_live_painting_and_hard_stop(tmp_path, procs):
    d, b, addrs = _start_robotd(tmp_path, "robopaint_kaishu_yongzibafa")
    procs.append(_start_camerad(tmp_path, addrs))
    try:
        # Control-socket-only guard: agent socket must reject camera_textures
        s_ag = rpc.connect(addrs["agent"])
        rpc.send(s_ag, {"op": "camera_textures"})
        rep = rpc.recv(s_ag)
        s_ag.close()
        assert not rep["ok"]

        r = robot.connect(addrs["agent"], name="test_rp")
        spec = r.description["robopaint"]
        arm = spec["arm"]
        tip = np.asarray(spec["tool"]["tcp_offset"], float)

        # Initial frames from camerad --sim match robotd's own render on all 7 cameras
        cams0 = r.cameras(depth=True)
        assert {"canvas_cam", "practice_cam", "side_cam", "top", "front", "left_wrist", "right_wrist"} <= set(cams0)
        _same_frames(cams0, b.cameras(depth=True))

        # Dip into ink stone, draw a practice stroke and a main stroke via real arm motion
        inst = RP._yam_instance(KAISHU_DIR)
        sh = sheets_from_inst(inst)
        wx, wy = inst["wells"]["wells"][0]["center_xy"]
        wz = inst["wells"]["surface_z"]
        main_cx, main_cy = sh["main"].center
        prac_cx, prac_cy = sh["practice"].center
        z0 = sh["main"].z
        hover = z0 + 0.045

        r.move(_pose_down(wx, wy, hover), ee=arm, tcp=tip, speed=0.8)
        r.move(_pose_down(wx, wy, wz - 0.0025), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(wx, wy, hover), ee=arm, tcp=tip, line=True, speed=0.3)

        # Practice stroke
        r.move(_pose_down(prac_cx + 0.03, prac_cy, hover), ee=arm, tcp=tip, speed=0.8)
        r.move(_pose_down(prac_cx + 0.03, prac_cy, z0 - 0.007), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(prac_cx - 0.03, prac_cy, z0 - 0.007), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(prac_cx - 0.03, prac_cy, hover), ee=arm, tcp=tip, line=True, speed=0.3)

        # Main stroke
        r.move(_pose_down(main_cx + 0.04, main_cy, hover), ee=arm, tcp=tip, speed=0.8)
        r.move(_pose_down(main_cx + 0.04, main_cy, z0 - 0.007), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(main_cx - 0.04, main_cy, z0 - 0.007), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(main_cx - 0.04, main_cy, hover), ee=arm, tcp=tip, line=True, speed=0.3)

        # Park clear of cameras, forward kinematics, verify camerad --sim synced textures & tuft colour identically
        r.move(_pose_down(main_cx - 0.14, main_cy - 0.11, z0 + 0.10), ee=arm, tcp=tip, speed=0.8)
        with d.lock, b.lock:
            mujoco.mj_forward(b.model, b.data)
        cams1 = r.cameras(depth=True)
        _same_frames(cams1, b.cameras(depth=True))

        main_delta = int((np.abs(cams1["canvas_cam"].rgb.astype(int) - cams0["canvas_cam"].rgb.astype(int)).max(axis=-1) > 40).sum())
        prac_delta = int((np.abs(cams1["practice_cam"].rgb.astype(int) - cams0["practice_cam"].rgb.astype(int)).max(axis=-1) > 40).sum())
        assert main_delta > 2000 and prac_delta > 1500

        # Rigid handle hard stop: trying to press 8 mm past bristle_m on practice sheet must physically stop near z0 - bristle_m
        bristle_m = float(inst["brush"]["bristle_m"])
        r.move(_pose_down(prac_cx, prac_cy, hover), ee=arm, tcp=tip, speed=0.8)
        r.move(_pose_down(prac_cx, prac_cy, z0 - bristle_m - 0.008), ee=arm, tcp=tip, line=True, speed=0.05)
        tip_z_now = float((r.state().ee[arm].T @ tip)[2, 3])
        # Physical board collision keeps the tip from sinking far past z0 - bristle_m (tolerance for soft PD compliance)
        assert tip_z_now > z0 - bristle_m - 0.0035, f"handle failed to stop at board: tip_z={tip_z_now:.4f}"
        # Recover if effort guard tripped, lift cleanly
        if r.state().fault:
            r.recover()
        r.move(_pose_down(prac_cx, prac_cy, hover), ee=arm, tcp=tip, line=True, speed=0.2)

        r.finish("done")
        r.close()

        # Control socket evaluate returns strict RoboPaint metrics
        s_ctl = rpc.connect(addrs["ctl"])
        rpc.send(s_ctl, {"op": "evaluate"})
        ev = rpc.recv(s_ctl)
        s_ctl.close()
        assert ev["ok"]
        v = ev["result"]["verdict"]
        assert v["n_strokes"] == 1.0
        assert v["n_practice_strokes"] >= 1.0
        assert v["strict_ok"] is True
        assert v["painter_stats"]["n_dips"] == 1
    finally:
        s_ctl = rpc.connect(addrs["ctl"])
        rpc.send(s_ctl, {"op": "shutdown"})
        rpc.recv(s_ctl)
        s_ctl.close()
        b.close()


def test_acrylic_sunflowers_robotd_e2e(tmp_path):
    d, b, addrs = _start_robotd(tmp_path, "robopaint_acrylic_sunflowers", with_camerad=False)
    try:
        # Direct robotd cameras (without camerad --sim)
        r = robot.connect(addrs["agent"], name="test_acrylic")
        spec = r.description["robopaint"]
        arm = spec["arm"]
        tip = np.asarray(spec["tool"]["tcp_offset"], float)

        inst = RP._yam_instance(SUNFLOWERS_DIR)
        sh = sheets_from_inst(inst)
        wx, wy = inst["wells"]["wells"][4]["center_xy"]
        wz = inst["wells"]["surface_z"]
        main_cx, main_cy = sh["main"].center
        z0 = sh["main"].z
        hover = z0 + 0.045

        cams0 = r.cameras(["canvas_cam"], depth=False)
        r.move(_pose_down(wx, wy, hover), ee=arm, tcp=tip, speed=0.8)
        r.move(_pose_down(wx, wy, wz - 0.0025), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(wx, wy, hover), ee=arm, tcp=tip, line=True, speed=0.3)

        r.move(_pose_down(main_cx + 0.04, main_cy, hover), ee=arm, tcp=tip, speed=0.8)
        r.move(_pose_down(main_cx + 0.04, main_cy, z0 - 0.006), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(main_cx - 0.04, main_cy, z0 - 0.006), ee=arm, tcp=tip, line=True, speed=0.15)
        r.move(_pose_down(main_cx - 0.04, main_cy, hover), ee=arm, tcp=tip, line=True, speed=0.3)
        r.move(_pose_down(main_cx - 0.14, main_cy - 0.11, z0 + 0.10), ee=arm, tcp=tip, speed=0.8)

        cams1 = r.cameras(["canvas_cam"], depth=False)
        delta = int((np.abs(cams1["canvas_cam"].rgb.astype(int) - cams0["canvas_cam"].rgb.astype(int)).max(axis=-1) > 20).sum())
        assert delta > 1500
        r.finish("acrylic stroke done")
        r.close()

        s_ctl = rpc.connect(addrs["ctl"])
        rpc.send(s_ctl, {"op": "evaluate"})
        ev = rpc.recv(s_ctl)
        s_ctl.close()
        assert ev["ok"]
        v = ev["result"]["verdict"]
        assert v["n_strokes"] == 1.0
        assert v["strict_ok"] is True
        assert "de_mean" in v and "ssim_L" in v
    finally:
        s_ctl = rpc.connect(addrs["ctl"])
        rpc.send(s_ctl, {"op": "shutdown"})
        rpc.recv(s_ctl)
        s_ctl.close()
        b.close()
