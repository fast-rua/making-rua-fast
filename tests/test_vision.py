"""vision/ (the sandbox's client) and scripts/vision_proxy.py's server, on a stand-in for ORA's computations: the
messages, the arrays both ways, errors, timeouts, threads and the log; the 93 mm workspace floor; the TCP turn; and,
on this station's own MuJoCo model, that the robot client's TCP closes along its local y and approaches along its z.
No ORA interpreter and no network (tests/test_vision_ora.py runs ORA's code; tests/test_vision_live.py the services).
"""
import json
import os
import socket
import stat
import struct
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import vision                                            # noqa: E402
import vision_proxy as VP                                # noqa: E402
from vision import _wire                                 # noqa: E402


class Frame:
    def __init__(self, h=48, w=64, seed=0):
        g = np.random.default_rng(seed)
        self.rgb = g.integers(0, 255, (h, w, 3), dtype=np.uint8)
        self.depth = np.full((h, w), 0.5, np.float32)
        self.K = np.array([[60.0, 0, w / 2], [0, 60.0, h / 2], [0, 0, 1]])
        self.T = np.eye(4)
        self.T[:3, 3] = [0.3, 0.0, 0.5]


class Stand:
    """Answers as OraVision does (its reply shapes), records what it was given."""

    def __init__(self, delay_s=0.0):
        self.delay_s, self.calls, self.busy, self.most_busy = delay_s, [], 0, 0
        self.lock = threading.Lock()

    def _enter(self, *what):
        with self.lock:
            self.busy += 1
            self.most_busy = max(self.most_busy, self.busy)
            self.calls.append(what)
        time.sleep(self.delay_s)
        with self.lock:
            self.busy -= 1

    def describe(self):
        return {"pin": "stand-in", "functions": ["ground", "segment", "grasps"]}

    def ground(self, rgb, depth, K, T, text, k):
        self._enter("ground", rgb.shape, None if depth is None else depth.shape, text, k)
        if text == "refuse":
            raise VP.Refused("invalid_arguments", "refused text", field="text")
        if text == "crash":
            raise KeyError("a bug")
        mask = np.zeros(rgb.shape[:2], bool)
        mask[10:20, 30:40] = True
        return ({"regions": [{"rank": 0, "source_index": 0, "score": 0.8, "box": [30, 10, 40, 20],
                              "localization": {"center_xyz_m": [0.3, 0.0, 0.02]}, "mask_summary": {}}],
                 "meta": {"request_id": "r1", "latency_ms": {"roundtrip": 5.0}}},
                {"mask0": mask, "points0": np.ones((100, 3))})

    def segment(self, rgb, depth, K, T, points_uv, k):
        self._enter("segment", points_uv, k)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[:5] = True
        return {"regions": [{"point_uv": points_uv[0], "score": 0.5, "sources": [], "normalization": {},
                             "localization": None, "mask_summary": None}], "selection": {}, "meta": {}}, {"mask0": mask}

    def grasps(self, depth, K, T, mask, arm, scene, k, seed, hover_offset_m=0.04):
        self._enter("grasps", mask.shape, mask.dtype.name, arm, [s[0] for s in scene], k, seed)
        Tc, pre = np.eye(4), np.eye(4)
        pre[2, 3] = 0.04
        return ({"candidates": [{"backend_score": 0.9, "gripper_opening_m": 0.05}], "arm": arm,
                 "diagnostics": {"request_id": "g1", "latency_ms": {"roundtrip": 9.0},
                                 "rejected": [{"candidate_id": "x", "reasons": ["aperture"]}], "compiler_rejected": []},
                 "scene": {"admitted": ["target"]}},
                {"T": Tc[None], "pre": pre[None], "poses_camera": np.eye(4)[None]})


@pytest.fixture
def served(tmp_path):
    stand = Stand()
    proxy = VP.Proxy(stand, str(tmp_path / "calls.jsonl"))
    path = str(tmp_path / "vision.sock")
    proxy.serve(path)
    yield stand, proxy, path, tmp_path
    proxy.close()


def log(tmp_path):
    return [json.loads(x) for x in open(tmp_path / "calls.jsonl")]


def test_the_socket_is_the_owners_only(served):
    _, _, path, _ = served
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_ground_sends_the_frame_and_returns_regions(served):
    stand, _, path, tmp = served
    v = vision.connect("unix:" + path)
    f = Frame()
    regions = v.ground(f, "white bowl", k=2)
    assert stand.calls[-1] == ("ground", (48, 64, 3), (48, 64), "white bowl", 2)
    (r,) = regions
    assert r.mask.dtype == bool and r.mask.shape == (48, 64) and r.mask.sum() == 100
    assert r.points.shape == (100, 3) and r.score == 0.8 and list(r.box) == [30, 10, 40, 20]
    np.testing.assert_allclose(r.center, [0.3, 0.0, 0.02])
    entry = [e for e in log(tmp) if e["op"] == "ground"][-1]
    assert entry["ok"] and entry["params"] == {"text": "white bowl", "k": 2} and entry["returned"] == 1
    assert entry["request"]["arrays"]["rgb"]["sha256"] == VP.sha256(f.rgb.tobytes())
    assert entry["request"]["arrays"]["depth"]["shape"] == [48, 64]
    assert entry["service"] == {"request_id": "r1", "latency_ms": {"roundtrip": 5.0}}
    assert set(entry["result"]["arrays"]) == {"mask0", "points0"} and entry["thread"] == "MainThread"


def test_frames_without_depth_or_pose_still_ground(served):
    stand, _, path, _ = served
    f = Frame()
    f.depth = f.T = None
    vision.connect("unix:" + path).ground(f, "cup")
    assert stand.calls[-1][2] is None


def test_segment_takes_integer_points(served):
    stand, _, path, _ = served
    (r,) = vision.connect("unix:" + path).segment(Frame(), [(3.0, 4.0), [5, 6]], k=1)
    assert stand.calls[-1] == ("segment", [[3, 4], [5, 6]], 1)
    assert r.points is None and r.center is None and r.box.tolist() == [0, 0, 64, 5]


def test_grasps_send_the_mask_and_the_scene_and_parse_the_poses(served):
    stand, _, path, _ = served
    v = vision.connect("unix:" + path)
    f = Frame()
    mask = np.zeros((48, 64), np.uint8)
    mask[5:9, 5:9] = 1
    g = v.grasps(f, mask, "left", scene={"top": Frame(seed=1), "left_wrist": Frame(seed=2)}, k=5, seed=7)
    assert stand.calls[-1] == ("grasps", (48, 64), "bool", "left", ["scene0", "scene1"], 5, 7)
    assert len(g) == 1 and g.T.shape == (1, 4, 4) and g.pre.shape == (1, 4, 4)
    np.testing.assert_allclose(g.approach, [0.04])
    assert g.score.tolist() == [0.9] and g.width.tolist() == [0.05]
    assert g.rejected == [{"candidate_id": "x", "reasons": ["aperture"]}] and g.raw["poses"].shape == (1, 4, 4)
    assert g.meta["request_id"] == "g1" and g.meta["arm"] == "left"


def test_a_refusal_is_a_vision_error_with_the_record(served):
    _, _, path, tmp = served
    v = vision.connect("unix:" + path)
    with pytest.raises(vision.VisionError) as e:
        v.ground(Frame(), "refuse")
    assert e.value.code == "invalid_arguments" and e.value.error["field"] == "text"
    with pytest.raises(vision.VisionError) as e:
        v.ground(Frame(), "crash")
    assert e.value.code == "proxy_error" and "KeyError" in e.value.error["message"]
    assert v.ground(Frame(), "fine")                      # the connection survives both
    errors = [e for e in log(tmp) if not e["ok"]]
    assert [e["error"]["code"] for e in errors] == ["invalid_arguments", "proxy_error"]


def test_unknown_ops_and_robotd_requests_are_refused_not_hung(served):
    _, _, path, _ = served
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect(path)
    body = json.dumps({"op": "evaluate", "settle_s": 0}).encode()      # robot.rpc's framing, as a probe sends it
    s.sendall(struct.pack(">I", len(body)) + body)
    reply, arrays = _wire.recv(s)
    assert reply["ok"] is False and reply["error"]["code"] == "unknown_op" and arrays == {}
    s.sendall(struct.pack(">I", 5) + b"nope!")                        # not JSON: refused and closed
    reply, _ = _wire.recv(s)
    assert reply["error"]["code"] == "bad_message"
    assert _wire.recv(s) is None
    s.close()


def test_a_slow_answer_times_out_and_the_next_call_reconnects(served):
    stand, proxy, path, _ = served
    v = vision.Vision("unix:" + path, timeout=0.3)
    stand.delay_s = 1.0
    with pytest.raises(vision.VisionError) as e:
        v.ground(Frame(), "slow")
    assert e.value.code == "timeout"
    stand.delay_s = 0.0
    time.sleep(1.0)                                       # the slow call ends; its answer goes to a closed socket
    assert v.ground(Frame(), "fast")[0].score == 0.8
    assert proxy.connections == 2


def test_threads_each_connect_and_are_served_one_at_a_time(served):
    stand, proxy, path, tmp = served
    v = vision.connect("unix:" + path)
    stand.delay_s = 0.05
    out, errors = {}, []

    def work(i):
        try:
            out[i] = v.ground(Frame(seed=i), f"thing {i}")
        except Exception as e:                            # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=work, args=(i,), name=f"action-a{i}") for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors and len(out) == 4 and stand.most_busy == 1
    assert proxy.connections == 5                         # the hello's, then one per thread
    assert sorted(e["thread"] for e in log(tmp) if e["op"] == "ground") == [f"action-a{i}" for i in range(4)]


def test_the_module_functions_use_vision_addr(served, monkeypatch):
    _, _, path, _ = served
    monkeypatch.setattr(vision, "_DEFAULT", [])
    monkeypatch.setenv("VISION_ADDR", "unix:" + path)
    assert vision.ground(Frame(), "bowl")[0].score == 0.8
    monkeypatch.setattr(vision, "_DEFAULT", [])
    monkeypatch.delenv("VISION_ADDR")
    with pytest.raises(vision.VisionError) as e:
        vision.ground(Frame(), "bowl")
    assert e.value.code == "unavailable"


@pytest.fixture
def quick(tmp_path):
    """A proxy with short idle and message timeouts."""
    proxy = VP.Proxy(Stand(), str(tmp_path / "calls.jsonl"), idle_s=0.3, message_s=0.3)
    path = str(tmp_path / "quick.sock")
    proxy.serve(path)
    yield proxy, path, tmp_path
    proxy.close()


def test_an_idle_connection_is_closed_and_the_client_connects_again(quick):
    proxy, path, _ = quick
    v = vision.connect("unix:" + path)
    assert v.ground(Frame(), "bowl")[0].score == 0.8
    time.sleep(0.8)                                       # the proxy closes the idle connection
    assert v.ground(Frame(), "bowl")[0].score == 0.8      # sent again on a new one
    assert proxy.connections == 2


def test_a_stalled_request_is_dropped_and_logged(quick):
    proxy, path, tmp = quick
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect(path)
    s.sendall(struct.pack(">I", 100) + b'{"op": "gro')     # a header of 100 bytes, 11 of them sent
    assert s.recv(10) == b""                              # closed after message_s
    s.close()
    (entry,) = log(tmp)
    assert entry["ok"] is False and entry["error"] == {"code": "bad_message", "message": "a request stalled for 0.3 s"}


def test_close_closes_the_log(tmp_path):
    proxy = VP.Proxy(Stand(), str(tmp_path / "calls.jsonl"))
    proxy.serve(str(tmp_path / "v.sock"))
    proxy.close()
    assert proxy.log.closed


@pytest.mark.parametrize("count", [5, -1, "2", 1.0, True])
def test_a_scene_count_outside_0_to_4_is_refused(served, count):
    stand, _, path, _ = served
    v = vision.connect("unix:" + path)
    f = Frame()
    arrays = {"K": f.K, "depth": f.depth, "T": f.T, "mask": np.ones((48, 64), bool)}
    before = len(stand.calls)
    with pytest.raises(vision.VisionError) as e:
        v.request("grasps", {"arm": "left", "k": 3, "scene": count}, arrays)
    assert e.value.code == "invalid_arguments" and e.value.error["field"] == "scene"
    assert "an integer in 0..4" in e.value.error["message"] and len(stand.calls) == before


def test_the_proxys_interpreter_has_no_default(tmp_path):
    """--vision fails closed without ORA_PYTHON (or --vision-python), and names the recipe."""
    import agent_run_real as arr
    with pytest.raises(SystemExit) as e:
        arr.vision_python(None)
    assert "ORA_PYTHON is not set" in str(e.value) and "docs/ORA-PIN.md" in str(e.value)
    with pytest.raises(SystemExit) as e:
        arr.vision_python(str(tmp_path / "no-python"))
    assert "is not an executable interpreter" in str(e.value)
    assert arr.vision_python(sys.executable) == os.path.abspath(sys.executable)


def test_the_vision_standins_verdict_reads_the_log_and_its_result(tmp_path):
    import agent_run_real as arr
    (tmp_path / "vision").mkdir()
    (tmp_path / "pi").mkdir()
    rows = [{"op": "hello", "ok": True, "thread": "MainThread"},
            {"op": "ground", "ok": True, "thread": "Thread-1 (handle)", "dur_ms": 120.0},
            {"op": "segment", "ok": True, "thread": "Thread-1 (handle)", "dur_ms": 200.0},
            {"op": "grasps", "ok": True, "thread": "action-vision_grasp", "dur_ms": 900.0}]
    (tmp_path / "vision" / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    msg = {"type": "item.completed", "item": {"type": "agent_message", "text": "vision stand-in: " + json.dumps(
        {"reached": True, "grasps": [{"arm": "left", "n": 9}]})}}
    (tmp_path / "pi" / "events.jsonl").write_text(json.dumps(msg) + "\n")
    v = arr.vision_standin_verdict(str(tmp_path))
    assert v["passed"] and v["checks"] == {"ground": 1, "segment": 1, "grasps": 1, "grasps_from_an_action": 1,
                                           "reached": True}
    assert v["result"]["grasps"][0]["n"] == 9 and v["dur_ms"]["grasps"] == [900.0]
    rows[3]["thread"] = "Thread-1 (handle)"                # grasps not from an action: not passed
    (tmp_path / "vision" / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not arr.vision_standin_verdict(str(tmp_path))["passed"]


def test_no_process_at_the_address_is_unavailable(tmp_path):
    with pytest.raises(vision.VisionError) as e:
        vision.connect(f"unix:{tmp_path}/none.sock")
    assert e.value.code == "unavailable"


def test_wire_refuses_what_it_cannot_carry():
    a, b = socket.socketpair()
    with pytest.raises(_wire.WireError):
        _wire.send(a, {"op": "x"}, {"bad": np.zeros(3, dtype=np.complex64)})
    _wire.send(a, {"op": "x"}, {"m": np.ones((2, 3), bool), "e": np.zeros((0, 4))})
    header, arrays = _wire.recv(b)
    assert header == {"op": "x"} and arrays["m"].all() and arrays["e"].shape == (0, 4)
    a.close(), b.close()


def test_the_workspace_floor_keeps_its_height_over_the_table():
    """ORA's YAM action box (workspace_profiles.yam_station_tabletop_v1) is x 0..0.65, y -0.65..0.65, z -0.10..0.60 in
    ORA's world, whose table top is 93 mm under the bases; this station's table is on them. Same origin and axes, so
    only the floor (7 mm under the table) moves."""
    ora = {"x": [0.0, 0.65], "y": [-0.65, 0.65], "z": [-0.10, 0.60]}
    assert VP.workspace(ora, 0.0) == {"x": [0.0, 0.65], "y": [-0.65, 0.65], "z": [-0.007, 0.60]}
    assert VP.workspace(ora, -0.093)["z"] == [-0.10, 0.60]                # ORA's own table: ORA's own box
    assert ora["z"] == [-0.10, 0.60]                                       # not changed in place


def test_the_workspace_keeps_the_arms_envelope_and_moves_only_the_floor():
    """Against the pinned ORA: its yam_station_tabletop_v1 box is the arms' envelope (WORKSPACE_X_M, WORKSPACE_Y_M,
    WORKSPACE_Z_MAX_M, fixed to the bases both worlds share) with a floor 7 mm under ORA's table. Here the top stays
    at the arms' 0.60 m (not raised by 93 mm: that would admit targets above what the arms are allowed), the floor is 7
    mm under this table."""
    from tasks import ora_pin
    ora_pin.load()
    from ora.environment.backends.yam import sim_cell
    from ora.environment.controllers import yam_station as Y
    from ora.environment.workspace_profiles import YAM_STATION_TABLETOP_V1, resolve_workspace_profile
    ora = resolve_workspace_profile(YAM_STATION_TABLETOP_V1)["bounds_m"]
    ora_table = sim_cell.DEFAULT_WORLD["table"]["top_z_m"]
    assert ora_table == VP.ORA_TABLE_TOP_Z_M
    box = VP.workspace(ora, 0.0)
    assert box["x"] == list(Y.WORKSPACE_X_M) and box["y"] == list(Y.WORKSPACE_Y_M)
    assert box["z"][1] == Y.WORKSPACE_Z_MAX_M == ora["z"][1]
    assert box["z"][0] - 0.0 == pytest.approx(ora["z"][0] - ora_table) == pytest.approx(-0.007)


def _quat_matrix(q):
    x, y, z, w = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def test_the_site_pose_turns_oras_closing_line_from_x_to_y():
    """ORA's public TCP has its closing line on local x; the site (r.move's TCP) on local y. With ORA's
    TCP_AXES_IN_SITE (public x = site y, public y = -site x, z shared) a public pose with x along world +y, z down,
    becomes a site pose with y along world +y and the same point."""
    axes = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    s = np.sqrt(0.5)
    q = [s, s, 0.0, 0.0]          # public: x -> world +y, y -> world +x, z -> world -z
    R_public = np.asarray(_quat_matrix(q))
    np.testing.assert_allclose(R_public, [[0, 1, 0], [1, 0, 0], [0, 0, -1]], atol=1e-12)
    T = VP.site_pose([0.3, 0.1, 0.05], q, axes, _quat_matrix)
    np.testing.assert_allclose(T[:3, 1], R_public[:, 0], atol=1e-12)      # site y = ORA's closing line
    np.testing.assert_allclose(T[:3, 2], R_public[:, 2], atol=1e-12)      # site z = ORA's approach
    np.testing.assert_allclose(T[:3, 0], -R_public[:, 1], atol=1e-12)
    np.testing.assert_allclose(T[:3, 3], [0.3, 0.1, 0.05])
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)


@pytest.mark.parametrize("q", [[0.0, 1.0, 0.9, -0.5, 0.0, 0.0], [0.4, 1.2, 0.6, -0.2, 0.7, 1.1]])
def test_the_robot_clients_tcp_closes_along_y_and_approaches_along_z(q):
    """On this station's model: the finger slides (joint7, joint8) move along the TCP site's local y, and the
    fingers lie behind the TCP along -z, so +z is the approach. So a grasp whose jaw line is J and approach is A is
    the site pose with y = J and z = A: what site_pose makes of ORA's compiled pose."""
    import mujoco
    from robotd.robots.yam_station import scene as S
    m = S.kinematic_model()
    d = mujoco.MjData(m)
    for arm in S.ARMS:
        for i, name in enumerate(S.ARM_JOINTS[arm]):
            d.qpos[m.joint(name).qposadr[0]] = q[i]
    mujoco.mj_forward(m, d)
    for arm in S.ARMS:
        site = d.site(S.TCP_SITES[arm])
        R, p = site.xmat.reshape(3, 3), site.xpos.copy()
        for joint, sign in ((f"{arm}_joint7", 1), (f"{arm}_joint8", -1)):
            np.testing.assert_allclose(R.T @ d.xaxis[m.joint(joint).id], [0, sign, 0], atol=1e-9)
        for side in ("tip_left", "tip_right"):
            assert (R.T @ (d.body(f"{arm}_{side}").xpos - p))[2] < -0.05
