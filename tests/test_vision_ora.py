"""scripts/vision_proxy.py under ORA's interpreter, with ORA's own clients, measurement, selection and grasp code,
against stand-ins for the SAM3 and Contact-GraspNet services (tests/vision_mock.py: loopback HTTP, ORA's wire
schemas, a scene with a known answer). No network beyond loopback. Needs $ORA_PYTHON (ORA's interpreter: httpx) and
the pinned ORA checkout; skipped without them.
"""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision                                            # noqa: E402
import vision_mock as M                                  # noqa: E402

ORA_PYTHON = os.environ.get("ORA_PYTHON")
pytestmark = pytest.mark.skipif(not ORA_PYTHON or not os.access(ORA_PYTHON, os.X_OK),
                                reason="needs $ORA_PYTHON, ORA's interpreter")


class Frame:
    def __init__(self):
        self.rgb, self.depth, self.K, self.T = M.scene()


@pytest.fixture(scope="module")
def proxy(tmp_path_factory):
    services = M.Services()
    tmp = tmp_path_factory.mktemp("vision")
    sock, ready = str(tmp / "vision.sock"), str(tmp / "ready.json")
    env = dict(os.environ, PYTHONPATH=ROOT, ORA_SEGMENTATION_URL=services.url("segmentation"),
               ORA_GRASP_URL=services.url("grasp_proposals"))
    proc = subprocess.Popen([ORA_PYTHON, os.path.join(ROOT, "scripts", "vision_proxy.py"), "--socket", sock,
                             "--root", str(tmp / "run"), "--ready-file", ready], env=env,
                            stdout=open(tmp / "proxy.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while not os.path.exists(ready):
        assert proc.poll() is None and time.time() - t0 < 60, open(tmp / "proxy.log").read()
        time.sleep(0.05)
    yield services, vision.connect("unix:" + sock), tmp
    proc.terminate()
    proc.wait(15)
    services.close()


def calls(tmp):
    return [json.loads(x) for x in open(tmp / "run" / "calls.jsonl")]


def test_it_runs_the_pinned_ora_and_moves_only_the_workspace_floor(proxy):
    _, v, _ = proxy
    hello = v.hello()
    assert hello["pin"].endswith("ora-pin") or os.path.isdir(hello["pin"])
    assert hello["workspace_bounds_m"] == {"x": [0.0, 0.65], "y": [-0.65, 0.65], "z": [-0.007, 0.6]}
    assert hello["services"]["segmentation"]["instance_id"] == "mock-segmentation"
    assert hello["bound"] is False


def test_ground_measures_the_box_in_the_world(proxy):
    _, v, tmp = proxy
    f = Frame()
    (r,) = v.ground(f, "red box")
    np.testing.assert_array_equal(r.mask, M.red(f.rgb))
    assert r.score == pytest.approx(0.9)
    np.testing.assert_allclose(r.center, [M.BOX_CENTER[0], M.BOX_CENTER[1], M.BOX_TOP], atol=0.003)
    assert r.points.shape == (int(r.mask.sum()), 3)
    np.testing.assert_allclose(r.points[:, 2], M.BOX_TOP, atol=1e-5)
    loc = r.info["localization"]
    assert loc["status"] == "localized" and abs(loc["support_z_m"]) < 1e-3              # the table under it
    assert loc["height_above_support_m"] == pytest.approx(M.BOX_TOP, abs=1e-3)
    assert r.info["mask_summary"]["pixel_count"] == int(r.mask.sum())
    entry = [e for e in calls(tmp) if e["op"] == "ground"][-1]
    assert entry["ok"] and entry["service"]["request_id"].startswith("mock-")
    assert v.ground(f, "nothing here") == []


def test_grasps_compile_to_the_robot_clients_tcp_with_a_known_answer(proxy):
    """The stand-in CGN answers a grasp at the target's centroid with approach = camera +z and jaw = camera +x (and
    the same turned 90 degrees, and one 120 mm wide). The camera looks straight down, image x along world +x. So the
    TCP is at the box top's centre, approaching world -z, closing along world +x: site y = +x, z = -z, x = y cross z
    = +y. The 120 mm one is over the 93.9 mm ceiling: rejected by ORA's admission."""
    _, v, _ = proxy
    f = Frame()
    (r,) = v.ground(f, "red box")
    g = v.grasps(f, r.mask, "left", scene=[f])
    assert len(g) == 2 and g.score.tolist() == [0.9, 0.8] and g.width.tolist() == [0.05, 0.05]
    centre = r.points.mean(axis=0)
    expected = np.eye(4)
    expected[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    expected[:3, 3] = centre
    np.testing.assert_allclose(g.T[0], expected, atol=1e-6)
    np.testing.assert_allclose(g.T[1][:3, 1], [0, -1, 0], atol=1e-6)         # turned: jaw camera +y = world -y
    np.testing.assert_allclose(g.pre[0][:3, 3], centre + [0, 0, 0.04], atol=1e-6)   # 40 mm back along its approach
    np.testing.assert_allclose(g.approach, [0.04, 0.04], atol=1e-9)
    assert [x["reasons"] for x in g.rejected] == [["aperture_exceeds_embodiment_limit"]]
    assert g.raw["poses"].shape == (3, 4, 4) and g.meta["scene"]["admitted"] == ["target", "scene0"]
    assert g.candidates[0]["compiler_checks"]["embodiment_mapping"] == "contact_graspnet_to_yam_left_linear_4310_tcp_v1"
    assert g.candidates[0]["gripper_opening_m"] == 0.05


def test_segment_selects_with_oras_rule(proxy):
    """Each point's masks cut to its component and merged across points (IoU >= 0.9), each point's best k, then
    rank-major: the box point's box (0.9) and the table point's small square (0.6) first, then the second ranks."""
    _, v, _ = proxy
    f = Frame()
    (u0, v0) = np.argwhere(M.red(f.rgb))[0][::-1]
    first = v.segment(f, [(int(u0), int(v0)), (2, 2)], k=1)
    assert [round(r.score, 2) for r in first] == [0.9, 0.6]
    np.testing.assert_array_equal(first[0].mask, M.red(f.rgb))
    assert first[0].info["sources"] == [{"query_index": 0, "source_index": 2}]
    assert first[0].info["point_uv"] == [int(u0), int(v0)] and first[1].mask.sum() == 6 * 6   # clipped at the corner
    all3 = v.segment(f, [(int(u0), int(v0)), (2, 2)], k=3)
    assert [round(r.score, 2) for r in all3] == [0.9, 0.6, 0.6, 0.5, 0.5, 0.3]


def test_segment_has_no_tool_surface_cap_of_12_masks(proxy):
    """Eight points far apart, three masks each: ORA's tool surface delivers at most 12; the service answers 24 and
    all that stay distinct come back."""
    _, v, _ = proxy
    f = Frame()
    points = [(20 + 17 * i, 100 - 9 * (i % 2)) for i in range(8)]
    regions = v.segment(f, points, k=3)
    assert len(regions) > 12
    with pytest.raises(vision.VisionError) as e:
        v.segment(f, points + [(5, 5)], k=1)                     # nine: the service's limit is eight
    assert e.value.code == "invalid_arguments"
    with pytest.raises(vision.VisionError) as e:
        v.segment(f, points[:1], k=4)
    assert e.value.code == "invalid_arguments" and e.value.error["field"] == "k"


def test_a_ground_does_not_wait_behind_a_slow_grasps(proxy):
    """One lock per service: a ground from one thread runs while a slow Contact-GraspNet answers another's grasps,
    and each service still has one request in flight at most."""
    services, v, tmp = proxy
    f = Frame()
    (r,) = v.ground(f, "red box")
    services.max_in_flight_by = {}
    services.delay_s = {"grasp_proposals": 2.0}
    done = {}

    def slow():
        t = time.time()
        v.grasps(f, r.mask, "left")
        done["grasps"] = (t, time.time())
    try:
        th = threading.Thread(target=slow, name="action-slow")
        th.start()
        time.sleep(0.4)                                           # the grasps is with the service
        t = time.time()
        ground = [threading.Thread(target=lambda: v.ground(f, "red box"), name=f"g{i}") for i in range(2)]
        for g in ground:
            g.start()
        for g in ground:
            g.join(20)
        done["ground"] = (t, time.time())
        th.join(20)
    finally:
        services.delay_s = 0.0
    assert done["ground"][1] < done["grasps"][1]                  # both grounds ended before the grasps
    assert done["ground"][1] - done["ground"][0] < 1.0
    assert services.max_in_flight_by == {"segmentation": 1, "grasp_proposals": 1}
    waits = [c for c in calls(tmp) if c["op"] == "ground"][-2:]
    assert max(c["waited_ms"] for c in waits) < 1000


def test_hover_offset_sets_the_pregrasp_distance_within_oras_bounds(proxy):
    _, v, _ = proxy
    f = Frame()
    (r,) = v.ground(f, "red box")
    g = v.grasps(f, r.mask, "left", hover_offset_m=0.08)
    np.testing.assert_allclose(g.approach, 0.08, atol=1e-9)
    np.testing.assert_allclose(g.pre[0][:3, 3] - g.T[0][:3, 3], [0, 0, 0.08], atol=1e-9)
    for bad in (0.2, 0.001, "0.04"):
        with pytest.raises(vision.VisionError) as e:
            v.grasps(f, r.mask, "left", hover_offset_m=bad)
        assert e.value.code == "invalid_arguments" and e.value.error["field"] == "hover_offset_m"


def test_oras_refusals_come_back_as_errors(proxy):
    _, v, _ = proxy
    f = Frame()
    with pytest.raises(vision.VisionError) as e:
        v.ground(f, "red box", k=4)
    assert e.value.code == "invalid_arguments" and "max_candidates" in e.value.error["message"]
    with pytest.raises(vision.VisionError) as e:
        v.segment(f, [(1000, 5)])
    assert e.value.code == "invalid_arguments"
    with pytest.raises(vision.VisionError) as e:
        v.grasps(f, np.zeros(f.depth.shape, bool), "left")
    assert e.value.code == "grasp_proposal_failed"
    with pytest.raises(vision.VisionError) as e:
        v.grasps(f, M.red(f.rgb), "middle")
    assert e.value.code == "invalid_arguments"


def test_a_failing_service_is_reported_not_retried(proxy):
    services, v, _ = proxy
    before = len(services.requests)
    services.fail = True
    try:
        with pytest.raises(vision.VisionError) as e:
            v.ground(Frame(), "red box")
    finally:
        services.fail = False
    assert e.value.code == "service_transient" and e.value.error["status"] == 503
    assert len(services.requests) == before + 1


def test_a_slow_service_times_the_client_out_and_one_request_is_in_flight(proxy):
    services, v, tmp = proxy
    slow = vision.Vision(v.addr, timeout=0.5)
    services.delay_s = 1.5
    try:
        with pytest.raises(vision.VisionError) as e:
            slow.ground(Frame(), "red box")
        assert e.value.code == "timeout"
        services.max_in_flight = 0
        done = []
        threads = [threading.Thread(target=lambda: done.append(v.ground(Frame(), "red box")), name=f"action-{i}")
                   for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
    finally:
        services.delay_s = 0.0
    assert len(done) == 2 and services.max_in_flight == 1
