"""vision/ (the sandbox's client and its geometry) and scripts/vision_proxy.py: the socket's messages, errors, timeouts,
threads and log (on a stand-in for the services' calls); the services' wire format against stand-in HTTP services
(tests/vision_mock.py: the requests sent and the answers passed through unchanged); the frame helpers; and
GRASPNET_TO_TCP on a synthetic Contact-GraspNet grasp, on a live answer ORA's grasp compiler turned into TCP poses, and
on this station's MuJoCo model. No network beyond loopback (tests/test_vision_live.py uses the services).
"""
import json
import os
import socket
import stat
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision                                            # noqa: E402
import vision_mock as M                                  # noqa: E402
import vision_proxy as VP                                # noqa: E402
from vision import _wire                                 # noqa: E402
from vision import geometry as G                         # noqa: E402

DATA = os.path.join(ROOT, "tests", "data", "vision")


class Frame:
    def __init__(self, h=48, w=64, seed=0):
        g = np.random.default_rng(seed)
        self.rgb = g.integers(0, 255, (h, w, 3), dtype=np.uint8)
        self.depth = np.full((h, w), 0.5, np.float32)
        self.K = np.array([[60.0, 0, w / 2], [0, 60.0, h / 2], [0, 0, 1]])
        self.T = np.eye(4)
        self.T[:3, 3] = [0.3, 0.0, 0.5]


class Scene:
    """tests/vision_mock.py's scene as a frame."""

    def __init__(self):
        self.rgb, self.depth, self.K, self.T = M.scene()


# ------------------------------------------------------------------------------------- the socket, on a stand-in
class Stand:
    """Answers as Services does (its reply shapes), records what it was given."""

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
        return {"functions": ["ground", "segment", "grasps"], "services": {}}

    def ground(self, params, arrays):
        rgb = arrays["rgb"]
        self._enter("ground", rgb.shape, params["text"], params["k"])
        if params["text"] == "refuse":
            raise VP.Refused("service_request", "refused text", status=422, detail="text")
        if params["text"] == "crash":
            raise KeyError("a bug")
        mask = np.zeros((1, *rgb.shape[:2]), bool)
        mask[0, 10:20, 30:40] = True
        return ({"meta": {"request_id": "r1", "latency_ms": {"roundtrip": 5.0}}},
                {"masks": mask, "boxes": np.array([[29.6, 9.5, 40.2, 20.0]]), "scores": np.array([0.8])})

    def segment(self, params, arrays):
        self._enter("segment", params["points_uv"])
        n = len(params["points_uv"])
        out = {}
        for i in range(n):
            out[f"masks{i}"] = np.zeros((3, *arrays["rgb"].shape[:2]), bool)
            out[f"scores{i}"] = np.array([0.6, 0.5, 0.9])
        return {"queries": [{"point_uv": p, "error": None} for p in params["points_uv"]], "meta": {}}, out

    def grasps(self, params, arrays):
        self._enter("grasps", arrays["target"].shape, arrays["scene"].shape, arrays["target"].dtype.name,
                    params["k"], params["seed"])
        return ({"input": {"status": "region"}, "meta": {"request_id": "g1", "latency_ms": {"roundtrip": 9.0}}},
                {"poses": np.eye(4)[None], "scores": np.array([0.9]), "widths": np.array([0.05]),
                 "contacts": np.zeros((1, 3))})


@pytest.fixture
def served(tmp_path):
    stand = Stand()
    proxy = VP.Proxy(stand, str(tmp_path / "calls.jsonl"))
    path = str(tmp_path / "vision.sock")
    proxy.serve(path)
    yield stand, proxy, path, tmp_path
    proxy.close()


def log(tmp_path, name="calls.jsonl"):
    return [json.loads(x) for x in open(tmp_path / name)]


def test_the_socket_is_the_owners_only(served):
    _, _, path, _ = served
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_ground_sends_the_image_and_returns_the_arrays(served):
    stand, _, path, tmp = served
    v = vision.connect("unix:" + path)
    f = Frame()
    found = v.ground(f, "white bowl", k=2)
    assert stand.calls[-1] == ("ground", (48, 64, 3), "white bowl", 2)
    assert isinstance(found, vision.Regions)
    masks, boxes, scores = found
    assert masks.dtype == bool and masks.shape == (1, 48, 64) and masks.sum() == 100
    assert boxes.tolist() == [[29.6, 9.5, 40.2, 20.0]] and scores.tolist() == [0.8]
    assert "scores=[0.8]" in repr(found) and "pixels=[100]" in repr(found)
    entry = [e for e in log(tmp) if e["op"] == "ground"][-1]
    assert entry["ok"] and entry["params"] == {"text": "white bowl", "k": 2} and entry["returned"] == 1
    assert entry["request"]["arrays"]["rgb"]["sha256"] == VP.sha256(f.rgb.tobytes())
    assert set(entry["request"]["arrays"]) == {"rgb"}                    # the image only: no depth, no pose
    assert entry["service"] == {"request_id": "r1", "latency_ms": {"roundtrip": 5.0}}
    assert set(entry["result"]["arrays"]) == {"masks", "boxes", "scores"} and entry["thread"] == "MainThread"


def test_a_frame_without_rgb_is_refused_before_sending(served):
    stand, _, path, _ = served
    f = Frame()
    f.rgb = None
    with pytest.raises(vision.VisionError) as e:
        vision.connect("unix:" + path).ground(f, "cup")
    assert e.value.code == "invalid_arguments" and not [c for c in stand.calls if c[0] == "ground"]


def test_segment_takes_integer_points_and_keeps_the_first_k_of_each(served):
    stand, _, path, _ = served
    out = vision.connect("unix:" + path).segment(Frame(), [(3.0, 4.0), [5, 6]], k=2)
    assert stand.calls[-1] == ("segment", [[3, 4], [5, 6]])
    assert len(out) == 2 and all(isinstance(p, vision.Masks) for p in out)
    assert out[0].scores.tolist() == [0.6, 0.5] and out[0].masks.shape == (2, 48, 64) and out[0].error is None


def test_grasps_send_the_targets_and_the_scenes_camera_points(served):
    stand, _, path, _ = served
    v = vision.connect("unix:" + path)
    f = Frame()
    mask = np.zeros((48, 64), np.uint8)
    mask[5:9, 5:9] = 1
    g = v.grasps(f, mask, k=5, seed=7)
    assert stand.calls[-1] == ("grasps", (16, 3), (48 * 64, 3), "float32", 5, 7)
    assert isinstance(g, vision.Grasps) and g.poses.shape == (1, 4, 4) and g.info == {"status": "region"}
    v.grasps(f, mask, scene=np.zeros((10, 3)))
    assert stand.calls[-1][2] == (10, 3) and stand.calls[-1][4:] == (32, 0)   # the defaults: k 32, seed 0


def test_a_refusal_is_a_vision_error_with_the_record(served):
    _, _, path, tmp = served
    v = vision.connect("unix:" + path)
    with pytest.raises(vision.VisionError) as e:
        v.ground(Frame(), "refuse")
    assert e.value.code == "service_request" and e.value.error["detail"] == "text"
    with pytest.raises(vision.VisionError) as e:
        v.ground(Frame(), "crash")
    assert e.value.code == "proxy_error" and "KeyError" in e.value.error["message"]
    assert v.ground(Frame(), "fine")                      # the connection survives both
    errors = [e for e in log(tmp) if not e["ok"]]
    assert [e["error"]["code"] for e in errors] == ["service_request", "proxy_error"]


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
    assert v.ground(Frame(), "fast").scores.tolist() == [0.8]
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
    assert vision.ground(Frame(), "bowl").scores.tolist() == [0.8]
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
    assert v.ground(Frame(), "bowl").scores.tolist() == [0.8]
    time.sleep(0.8)                                       # the proxy closes the idle connection
    assert v.ground(Frame(), "bowl").scores.tolist() == [0.8]      # sent again on a new one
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
        {"reached": True, "grasps": {"n": 9}})}}
    (tmp_path / "pi" / "events.jsonl").write_text(json.dumps(msg) + "\n")
    v = arr.vision_standin_verdict(str(tmp_path))
    assert v["passed"] and v["checks"] == {"ground": 1, "segment": 1, "grasps": 1, "grasps_from_an_action": 1,
                                           "reached": True}
    assert v["result"]["grasps"]["n"] == 9 and v["dur_ms"]["grasps"] == [900.0]
    rows[3]["thread"] = "Thread-1 (handle)"                # grasps not from an action: not passed
    (tmp_path / "vision" / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not arr.vision_standin_verdict(str(tmp_path))["passed"]


# ------------------------------------------------------------------- the services' wire, on stand-in services
@pytest.fixture(scope="module")
def mock():
    services = M.Services()
    yield services
    services.close()


@pytest.fixture
def proxied(mock, tmp_path):
    """The proxy's Services on the stand-in services, behind a socket, and a client of it."""
    services = VP.Services(mock.urls())
    services.ready()
    proxy = VP.Proxy(services, str(tmp_path / "calls.jsonl"))
    proxy.serve(str(tmp_path / "v.sock"))
    mock.requests.clear()
    yield mock, vision.connect(f"unix:{tmp_path}/v.sock"), tmp_path
    proxy.close()
    mock.delay_s, mock.fail, mock.schema = 0.0, False, None


def test_hello_names_each_service_and_its_identity(proxied):
    _, v, _ = proxied
    hello = v.hello()
    assert hello["functions"] == ["ground", "segment", "grasps"]
    assert {k: s["instance_id"] for k, s in hello["services"].items()} == {
        "sam3": "mock-segmentation", "contact_graspnet": "mock-grasp_proposals"}
    assert hello["services"]["sam3"]["url"].startswith("http://127.0.0.1:")


def test_ground_passes_the_services_answer_through(proxied):
    mock, v, tmp = proxied
    f = Scene()
    found = v.ground(f, "red box", k=2)
    ((name, path, body),) = mock.requests
    assert (name, path) == ("segmentation", "/v1/ground-text")
    assert body["schema"] == "ora.model-service.ground-text-request.v1" and body["max_candidates"] == 2
    np.testing.assert_array_equal(M._png(body["image_png_base64"]), f.rgb)   # the image, losslessly
    np.testing.assert_array_equal(found.masks, M.red(f.rgb)[None])
    assert found.scores.dtype == np.float64 and found.scores.tolist() == pytest.approx([0.9])
    v_, u_ = np.nonzero(M.red(f.rgb))
    np.testing.assert_allclose(found.boxes, [[u_.min() - 0.4, v_.min() - 0.6, u_.max() + 1.3, v_.max() + 1.2]],
                               atol=1e-4)                                   # as given: not rounded, not clipped
    empty = v.ground(f, "nothing here")
    assert empty.masks.shape == (0, M.H, M.W) and empty.boxes.shape == (0, 4) and empty.scores.shape == (0,)
    entry = [e for e in log(tmp) if e["op"] == "ground"][0]
    assert entry["service"]["request_id"].startswith("mock-") and entry["service"]["instance_id"] == "mock-segmentation"
    assert set(entry["service"]["latency_ms"]) == {"roundtrip", "service_queue", "service_inference", "service_total"}


def test_segment_keeps_each_points_masks_in_the_services_order(proxied):
    mock, v, _ = proxied
    f = Scene()
    (u0, v0) = np.argwhere(M.red(f.rgb))[0][::-1]
    box, table, corner = v.segment(f, [(int(u0), int(v0)), (40, 100), (0, 0)])
    assert mock.requests[0][2]["points_uv"] == [[int(u0), int(v0)], [40, 100], [0, 0]]
    assert box.scores.tolist() == [0.6, 0.5, 0.9] and table.scores.tolist() == [0.6, 0.5, 0.3]   # not sorted
    np.testing.assert_array_equal(box.masks[2], M.red(f.rgb))
    assert box.masks[0].sum() == 49 and table.masks[2].sum() == (~M.red(f.rgb)).sum()            # not cut, not merged
    assert corner.masks.shape == (0, M.H, M.W) and corner.error["code"] == "point_inference_failed"
    (first,) = v.segment(f, [(int(u0), int(v0))], k=1)
    assert first.scores.tolist() == [0.6]


def test_grasps_send_float32_camera_points_and_return_the_answer_unchanged(proxied):
    mock, v, _ = proxied
    f = Scene()
    mask = M.red(f.rgb)
    g = v.grasps(f, mask, k=3, seed=5)
    ((name, path, body),) = mock.requests
    assert (name, path) == ("grasp_proposals", "/v1/grasp-proposals")
    assert {k: body[k] for k in ("schema", "max_candidates", "forward_passes", "seed")} == {
        "schema": "ora.model-service.grasp-proposals-request.v1", "max_candidates": 3, "forward_passes": 1, "seed": 5}
    target, scene = body["target_points_npy_base64"], body["scene_points_npy_base64"]
    assert target.dtype == scene.dtype == np.float32
    np.testing.assert_array_equal(target, G.camera_points(f, mask).astype(np.float32))
    np.testing.assert_array_equal(scene, G.camera_points(f).astype(np.float32))       # every pixel of the frame
    np.testing.assert_allclose(target[:, 2], M.CAMERA_Z - M.BOX_TOP, atol=1e-6)
    assert g.scores.tolist() == pytest.approx([0.9, 0.8, 0.7]) and g.widths.tolist() == pytest.approx([0.05, 0.05, 0.12])
    centroid = target.astype(float).mean(axis=0)
    np.testing.assert_allclose(g.poses[0], M.cgn_pose(centroid - [0.025, 0, 0], [1, 0, 0], [0, 0, 1], 0.05), atol=1e-6)
    assert g.poses.dtype == np.float64 and g.contacts.shape == (3, 3) and g.info["status"] == "region"
    assert len(v.grasps(f, mask, k=2).scores) == 2


def test_a_world_scene_is_sent_in_the_frames_camera(proxied):
    mock, v, _ = proxied
    f = Scene()
    mask = M.red(f.rgb)
    world = G.world_points(f)
    v.grasps(f, mask, scene=world)
    np.testing.assert_allclose(mock.requests[-1][2]["scene_points_npy_base64"], G.camera_points(f), atol=1e-6)


def test_the_tcp_poses_of_the_known_answer(proxied):
    """The stand-in answers approach = camera +z, jaw = camera +x, the jaws' midpoint at the target's centroid. The
    camera looks straight down, image x along world +x. So the TCP is at the box top's centre, approaching world -z,
    closing along world +x: y = +x, z = -z, x = y cross z = +y (what ORA's compiler gave for the same answer)."""
    _, v, _ = proxied
    f = Scene()
    mask = M.red(f.rgb)
    g = v.grasps(f, mask)
    T = vision.tcp_poses(f, g.poses)
    expected = np.eye(4)
    expected[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    expected[:3, 3] = G.world_points(f, mask).mean(axis=0)
    np.testing.assert_allclose(T[0], expected, atol=1e-6)
    np.testing.assert_allclose(expected[:3, 3], [*M.BOX_CENTER, M.BOX_TOP], atol=0.003)
    np.testing.assert_allclose(T[1][:3, 1], [0, -1, 0], atol=1e-6)         # turned: jaw camera +y = world -y


def test_the_services_refusals_and_failures_come_back_as_errors(proxied):
    mock, v, tmp = proxied
    f = Scene()
    with pytest.raises(vision.VisionError) as e:
        v.ground(f, "red box", k=4)
    assert e.value.code == "service_request" and e.value.error["status"] == 422
    assert "max_candidates" in e.value.error["detail"]
    with pytest.raises(vision.VisionError) as e:
        v.segment(f, [(1000, 5)])
    assert e.value.code == "service_request" and "outside" in e.value.error["detail"]
    with pytest.raises(vision.VisionError) as e:
        v.grasps(f, np.zeros(f.depth.shape, bool))                        # no target points
    assert e.value.code == "service_request" and "target" in e.value.error["detail"]
    before = len(mock.requests)
    mock.fail = True
    with pytest.raises(vision.VisionError) as e:
        v.ground(f, "red box")
    assert e.value.code == "service_transient" and e.value.error["status"] == 503
    assert len(mock.requests) == before + 1                                # not retried
    mock.fail, mock.schema = False, "ora.model-service.something-else.v1"
    with pytest.raises(vision.VisionError) as e:
        v.ground(f, "red box")
    assert e.value.code == "service_response"
    mock.schema = None
    assert len(v.ground(f, "red box").scores) == 1


def test_a_ground_does_not_wait_behind_a_slow_grasps(proxied):
    """One lock per service: a ground from one thread runs while a slow Contact-GraspNet answers another's grasps,
    and each service has one request in flight at most."""
    mock, v, tmp = proxied
    f = Scene()
    mask = M.red(f.rgb)
    mock.max_in_flight_by = {}
    mock.delay_s = {"grasp_proposals": 1.5}
    done = {}

    def slow():
        t = time.time()
        v.grasps(f, mask)
        done["grasps"] = (t, time.time())
    th = threading.Thread(target=slow, name="action-slow")
    th.start()
    time.sleep(0.3)                                           # the grasps is with the service
    t = time.time()
    ground = [threading.Thread(target=lambda: v.ground(f, "red box"), name=f"g{i}") for i in range(2)]
    for g in ground:
        g.start()
    for g in ground:
        g.join(20)
    done["ground"] = (t, time.time())
    th.join(20)
    assert done["ground"][1] < done["grasps"][1] and done["ground"][1] - done["ground"][0] < 1.0
    assert mock.max_in_flight_by == {"segmentation": 1, "grasp_proposals": 1}
    assert max(c["waited_ms"] for c in log(tmp) if c["op"] == "ground") < 1000


def test_a_kept_alive_connection_is_reused_and_replaced_when_the_service_drops_it(mock):
    service = VP.Service("sam3", mock.url("sam3"), 5.0)
    before = mock.connections
    for _ in range(3):
        assert service.call("GET", "/healthz")["ready"] is True
    assert mock.connections == before + 1
    service.conn.sock.shutdown(socket.SHUT_RDWR)          # a connection that can carry no more (as one the
                                                          #   service closed after its keep-alive timeout)
    assert service.call("GET", "/healthz")["ready"] is True
    assert mock.connections == before + 2


def test_a_service_not_ready_stops_the_proxy_before_it_serves(mock, tmp_path):
    with pytest.raises(RuntimeError) as e:
        VP.Services({"sam3": mock.url("contact_graspnet"), "contact_graspnet": mock.url("sam3")}).ready()
    assert "not a ready segmentation service" in str(e.value)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]                         # nothing listens there
    with pytest.raises(RuntimeError) as e:
        VP.Services({"sam3": f"http://127.0.0.1:{port}", "contact_graspnet": mock.url("contact_graspnet")}).ready()
    assert str(e.value).startswith(f"sam3 at http://127.0.0.1:{port}: sam3: no answer")


def test_services_are_named_name_equals_url():
    assert VP.parse_services(VP.DEFAULT_SERVICES) == {"sam3": "http://127.0.0.1:8314",
                                                      "contact_graspnet": "http://127.0.0.1:8315",
                                                      "robotrack": "http://127.0.0.1:8318"}
    for bad in ("sam3=http://a:1", "sam3=http://a:1,grasp=http://b:2", ""):
        with pytest.raises(ValueError):
            VP.parse_services(bad)
    with pytest.raises(ValueError):
        VP.Service("sam3", "ftp://x", 1.0)


def test_the_launcher_starts_the_proxy_on_the_robot_venv_without_ora(mock, tmp_path, monkeypatch):
    """--vision: start_vision runs the proxy under the launcher's own Python, with no ORA_* variable, and the proxy
    serves the three calls with nothing of ORA (or of tasks/, which reaches it) imported."""
    import agent_run_real as arr
    monkeypatch.setenv("ORA_PIN", "/nonexistent-ora-pin")
    run, tmp = tmp_path / "run", tmp_path / "tmp"
    for d in (run / "logs", tmp / "sock"):
        d.mkdir(parents=True)
    proc, info = arr.start_vision(str(run), str(tmp), mock.spec())
    try:
        assert proc.argv[0] == sys.executable and info["python"] == sys.executable and info["ready"]
        env = open(f"/proc/{proc.pid}/environ", "rb").read().split(b"\0")
        assert not [x for x in env if x.startswith(b"ORA_")]
        v = vision.connect(f"unix:{tmp}/sock/vision.sock")
        f = Scene()
        mask = v.ground(f, "red box").masks[0]
        assert len(v.segment(f, [(5, 5)])) == 1 and len(v.grasps(f, mask).scores) == 3
    finally:
        arr.stop_vision(proc, None)
    assert [json.loads(x)["op"] for x in open(run / "vision" / "calls.jsonl")] == ["hello", "ground", "segment",
                                                                                     "grasps"]
    code = ("import sys; sys.path[:0] = [sys.argv[1] + '/scripts', sys.argv[1] + '/tests']; import vision_mock as M, "
            "vision_proxy as VP; m = M.Services(); s = VP.Services(m.urls()); s.ready(); rgb, depth, K, T = M.scene(); "
            "s.ground({'text': 'red box', 'k': 3}, {'rgb': rgb}); s.segment({'points_uv': [[5, 5]]}, {'rgb': rgb}); "
            "p = __import__('numpy').ones((20, 3), 'float32'); s.grasps({'k': 3, 'seed': 0}, {'scene': p, 'target': p}); "
            "print(sorted(k for k in sys.modules if k.split('.')[0] in ('ora', 'tasks', 'httpx')))")
    out = subprocess.run([sys.executable, "-c", code, ROOT], capture_output=True, text=True, timeout=60,
                         env={k: v for k, v in os.environ.items() if not k.startswith("ORA_")})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# ------------------------------------------------------------------------------------------------ the geometry
def test_camera_points_are_the_pixels_with_depth_and_world_points_are_frame_points():
    import robot
    f = Frame(h=6, w=8)
    f.depth[0, 0], f.depth[1, 1], f.depth[2, 2] = 0.0, np.nan, 6.0            # no reading, and out of range
    f.T = np.array([[0, -1, 0, 0.1], [1, 0, 0, 0.2], [0, 0, 1, 0.3], [0, 0, 0, 1.0]])
    pts = G.camera_points(f)
    assert pts.shape == (6 * 8 - 3, 3)
    np.testing.assert_allclose(pts[0], [(1 - 4) * 0.5 / 60, (0 - 3) * 0.5 / 60, 0.5])     # row-major: (u 1, v 0)
    mask = np.zeros((6, 8), bool)
    mask[3, 5] = mask[0, 0] = True
    np.testing.assert_allclose(G.camera_points(f, mask), [[(5 - 4) * 0.5 / 60, 0.0, 0.5]])
    frame = robot.Frame({"rgb": f.rgb, "depth": f.depth, "K": f.K, "T": f.T})
    np.testing.assert_allclose(G.world_points(f), frame.points(), atol=1e-12)
    np.testing.assert_allclose(G.world_points(f, mask), frame.points(mask), atol=1e-12)


def test_to_world_and_to_camera_are_inverses_on_points_and_poses():
    f = Frame()
    a = 0.7
    f.T = np.array([[np.cos(a), -np.sin(a), 0, 0.3], [np.sin(a), np.cos(a), 0, -0.1], [0, 0, 1, 0.5], [0, 0, 0, 1]])
    pts = np.random.default_rng(1).normal(size=(5, 3))
    np.testing.assert_allclose(G.to_camera(f, G.to_world(f, pts)), pts, atol=1e-12)
    np.testing.assert_allclose(G.to_world(f, pts[0:1]), (f.T @ [*pts[0], 1])[None, :3], atol=1e-12)
    P = np.stack([np.eye(4)] * 2)
    P[1, :3, 3] = [1, 2, 3]
    np.testing.assert_allclose(G.to_world(f, P), f.T @ P, atol=1e-12)
    np.testing.assert_allclose(G.to_camera(f, G.to_world(f, P[1])), P[1], atol=1e-12)


def _rot(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def test_graspnet_to_tcp_puts_the_tcp_between_the_jaws_closing_along_y():
    """A Contact-GraspNet grasp built as it builds them (contact point c on one jaw's side, baseline b toward the
    other, approach a, width w): the TCP pose P @ GRASPNET_TO_TCP is at the jaws' midpoint c + w/2 b, its z the
    approach, its y the baseline, a rotation; both jaws' contacts lie on its y line, w apart."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        R = _rot(rng.normal(size=3), rng.uniform(0, np.pi))
        a, b = R[:, 2], R[:, 0]
        c, w = rng.uniform(-0.5, 0.5, 3), rng.uniform(0.0, 0.09)
        P = M.cgn_pose(c, b, a, w)
        T = P @ G.GRASPNET_TO_TCP
        np.testing.assert_allclose(T[:3, 3], c + w / 2 * b, atol=1e-12)
        np.testing.assert_allclose(T[:3, 2], a, atol=1e-12)
        np.testing.assert_allclose(T[:3, 1], b, atol=1e-12)
        np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(T[:3, :3]), 1.0)
        local = np.linalg.inv(T) @ np.array([[*c, 1], [*(c + w * b), 1]]).T
        np.testing.assert_allclose(local[:3].T, [[0, -w / 2, 0], [0, w / 2, 0]], atol=1e-12)
    flipped = G.GRASPNET_TO_TCP @ np.diag([-1, -1, 1, 1])                         # the other jaw first: same grasp
    np.testing.assert_allclose(flipped[:3, 2], G.GRASPNET_TO_TCP[:3, 2])
    np.testing.assert_allclose(flipped[:3, 3], G.GRASPNET_TO_TCP[:3, 3])


def test_graspnet_to_tcp_gives_what_oras_compiler_gave_for_a_live_answer():
    """tests/data/vision/ora_compiled_grasps.json: a live Contact-GraspNet answer (B200, 2026-12-04, a synthetic box
    seen from an oblique camera) and the YAM TCP contact poses ORA's grasp code compiled from it for this station
    (the proxy at fb69d5a: learned, compile_grasp_candidate on ORA's YAM TCP, TCP_AXES_IN_SITE). The same poses, to
    float precision; and the service's contact points sit where Contact-GraspNet's builder puts them (its width is
    the one before its extra opening, so within 3 mm)."""
    d = json.load(open(os.path.join(DATA, "ora_compiled_grasps.json")))
    T_cam, raw, ora = np.array(d["camera_T"]), np.array(d["raw_poses_camera"]), np.array(d["ora_contact_T"])
    assert len(raw) == len(ora) == 8

    class F:
        T = T_cam
    np.testing.assert_allclose(G.tcp_poses(F, raw), ora, atol=1e-6)
    contacts, widths = np.array(d["raw_contacts_camera"]), np.array(d["raw_openings_m"])
    origin = contacts + widths[:, None] / 2 * raw[:, :3, 0] - G.GRASPNET_DEPTH_M * raw[:, :3, 2]
    assert np.abs(origin - raw[:, :3, 3]).max() < 0.003


@pytest.mark.parametrize("q", [[0.0, 1.0, 0.9, -0.5, 0.0, 0.0], [0.4, 1.2, 0.6, -0.2, 0.7, 1.1]])
def test_the_robot_clients_tcp_closes_along_y_and_approaches_along_z(q):
    """On this station's model: the finger slides (joint7, joint8) move along the TCP site's local y, and the
    fingers lie behind the TCP along -z, so +z is the approach: the TCP frame GRASPNET_TO_TCP maps to."""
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


def test_track_end_to_end_and_unavailable_when_not_configured(tmp_path):
    """Optional robotrack service: unavailable when omitted, full Tracks round-trip (Frames, arrays, query_frames)
    when configured in --services."""
    rgb, _, _, _ = M.scene()

    class FrameObj:
        def __init__(self, img):
            self.rgb = img

    # 1. Without robotrack configured: hello lists ground/segment/grasps only; track raises unavailable
    m_off = M.Services(with_robotrack=False)
    sock_off = str(tmp_path / "v_off.sock")
    svcs_off = VP.Services(m_off.urls())
    svcs_off.ready()
    px_off = VP.Proxy(svcs_off, str(tmp_path / "calls_off.jsonl"))
    px_off.serve(sock_off)
    try:
        v = vision.connect(f"unix:{sock_off}")
        assert "track" not in v.hello()["functions"]
        with pytest.raises(vision.VisionError) as ei:
            v.track([FrameObj(rgb), FrameObj(rgb)], [(40, 50)])
        assert ei.value.code == "unavailable"
        v.close()
    finally:
        px_off.close()
        m_off.close()

    # 2. With robotrack configured: Frame objects, stacked ndarray, and per-point query_frames all round-trip
    m_on = M.Services(with_robotrack=True)
    sock_on = str(tmp_path / "v_on.sock")
    log_on = str(tmp_path / "calls_on.jsonl")
    svcs_on = VP.Services(m_on.urls())
    svcs_on.ready()
    px_on = VP.Proxy(svcs_on, log_on)
    px_on.serve(sock_on)
    try:
        v = vision.connect(f"unix:{sock_on}")
        assert "track" in v.hello()["functions"]
        frames = [FrameObj(rgb) for _ in range(5)]
        res = v.track(frames, [(40.0, 50.0), (80.0, 60.0)], query_frames=[0, 2])
        assert isinstance(res, vision.Tracks)
        assert res.tracks.shape == (5, 2, 2)
        assert res.visibility.shape == (5, 2)
        assert res.confidence is None
        assert res.info.get("visible_threshold") == 0.6
        np.testing.assert_allclose(res.tracks[0, 0], [40.0, 50.0], atol=1e-4)
        np.testing.assert_allclose(res.tracks[4, 0], [48.0, 46.0], atol=1e-4)
        np.testing.assert_allclose(res.tracks[2, 1], [80.0, 60.0], atol=1e-4)
        np.testing.assert_allclose(res.tracks[4, 1], [84.0, 58.0], atol=1e-4)
        assert res.visibility[0, 1] == 0.0 and res.visibility[2, 1] == 1.0
        # Stacked T x H x W x 3 uint8 array works identically
        vid = np.stack([rgb] * 4, axis=0)
        res2 = v.track(vid, [(10, 20)])
        assert res2.tracks.shape == (4, 1, 2)
        # MP4 file path passes compressed bytes directly (zero decoding/re-encoding)
        mp4_path = tmp_path / "clip.mp4"
        mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42mockdata")
        res3 = v.track(str(mp4_path), [(15, 25)])
        assert res3.tracks.shape == (8, 1, 2)
        assert m_on.requests[-1][2].get("video") is not None and "frames" not in m_on.requests[-1][2]
        # Client-side validation rejects bad inputs before hitting the socket
        with pytest.raises(vision.VisionError) as ei:
            v.track(str(tmp_path / "missing.mp4"), [(10, 20)])
        assert ei.value.code == "invalid_arguments"
        with pytest.raises(vision.VisionError) as ei:
            v.track([rgb], [(10, 20)])
        assert ei.value.code == "invalid_arguments"
        with pytest.raises(vision.VisionError) as ei:
            v.track(vid, [(10, 20)], query_frames=[9])
        assert ei.value.code == "invalid_arguments"
        v.close()
        entries = [json.loads(line) for line in open(log_on)]
        track_entries = [e for e in entries if e["op"] == "track"]
        assert len(track_entries) == 3 and track_entries[0]["ok"] is True and track_entries[0]["returned"] == 2
        assert "video_mp4" in track_entries[2]["request"]["arrays"]
    finally:
        px_on.close()
        m_on.close()


def test_an_optional_service_that_is_not_there_is_left_out(mock):
    """robotrack is optional: a configured URL nobody answers leaves it out, and sam3/grasps still start."""
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    urls = dict(mock.urls())
    urls["robotrack"] = f"http://127.0.0.1:{port}"
    svc = VP.Services(urls)
    health = svc.ready()
    assert "robotrack" not in svc.services and "unavailable" in health["robotrack"]
    assert "track" not in svc.describe()["functions"] and "ground" in svc.describe()["functions"]
