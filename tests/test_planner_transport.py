"""The way the sandbox reaches the planner (scripts/planner_service.py Proxy, planner/transport.py), against a mock of
ORA's planner service: ORA's client over the Unix socket, the token added by the proxy only, every call logged with
its latency, nothing but the two routes forwarded, refusals and an unreachable service as the client's BridgeError."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import planner_service  # noqa: E402

import planner  # noqa: E402
from planner import curobo, transport  # noqa: E402

TOKEN = "t0ken"
JOINTS = [f"left_joint{i}" for i in range(1, 7)]


class Mock:
    """ORA's planner service's two routes, with an engine that answers layout, tool_poses and path_spheres."""

    def __init__(self, token=TOKEN):
        self.seen = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _auth(self):
                mock.seen.append((self.command, self.path, self.headers.get("Authorization")))
                if self.headers.get("Authorization") != f"Bearer {token}":
                    self._reply(401, {"error": {"type": "unauthorized", "message": "token"}})
                    return False
                return True

            def do_GET(self):  # noqa: N802
                if self._auth():
                    self._reply(200, {"schema": curobo.SERVICE_SCHEMA, "session": "s1", "ready": {}, "revision": "r",
                                      "arm_bases_xyzw": {"left": [0, 0.305, 0, 0, 0, 0, 1],
                                                         "right": [0, -0.305, 0, 0, 0, 0, 1]}})

            def do_POST(self):  # noqa: N802
                if not self._auth():
                    return
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                results = []
                for call in request["calls"]:
                    m, args = call["method"], call["arguments"]
                    if m == "layout":
                        results.append({"joint_names": JOINTS, "tool_frames": ["left_tcp"], "held_links": ["a"],
                                        "held_slots": 32, "collision_cache": {"voxel": {"dims": [1, 1, 1],
                                                                                        "voxel_size": 0.01}},
                                        "base_link": "left_base", "settings": {"interpolation_dt_s": 0.02}})
                    elif m == "tool_poses":
                        results.append([[r[0], 0.0, 0.5, 0.0, 0.0, 0.0, 1.0] for r in args["rows"]])
                    elif m == "path_spheres":
                        results.append(curobo.encode_array(np.zeros((len(args["rows"]), 3, 4))))
                    else:
                        self._reply(200, {"schema": curobo.SERVICE_SCHEMA, "session": "s1", "answer": {
                            "schema": curobo.ANSWER_SCHEMA, "results": results, "timing_s": {"total": 0.001},
                            "error": {"index": len(results), "method": m, "type": "ValueError",
                                      "message": "not served"}}})
                        return
                self._reply(200, {"schema": curobo.SERVICE_SCHEMA, "session": "s1", "answer": {
                    "schema": curobo.ANSWER_SCHEMA, "results": results, "error": None, "timing_s": {"total": 0.002}}})

            def log_message(self, *_):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.port = self.httpd.server_address[1]


@pytest.fixture
def bridge(tmp_path):
    mock = Mock()
    sock, log = str(tmp_path / "planner.sock"), str(tmp_path / "calls.jsonl")
    proxy = planner_service.Proxy(sock, "127.0.0.1", mock.port, TOKEN, log)
    yield mock, proxy, f"unix:{sock}", log
    proxy.close()
    mock.httpd.shutdown()


def _log(path):
    return [json.loads(line) for line in open(path)]


def test_oras_client_plans_through_the_socket_and_every_call_is_logged(bridge, monkeypatch):
    mock, proxy, url, log = bridge
    monkeypatch.setenv(transport.URL_ENV, url)
    P = planner.connect()                                    # $CUROBO_BRIDGE_URL, ORA's client with our transport
    assert P.joint_names == JOINTS and P.base_link == "left_base"
    assert P.arm_bases["right"].position[0].tolist() == [0.0, -0.305, 0.0]
    state = P.compute_kinematics(curobo.JointState.from_position([[0.1, 0, 0, 0, 0, 0], [0.2, 0, 0, 0, 0, 0]],
                                                                 joint_names=P.joint_names))
    np.testing.assert_allclose(state.tool_poses.get_link_pose("left_tcp").position[:, 0], [0.1, 0.2])
    rows = _log(log)
    assert [(r["method"], r["route"], r["status"]) for r in rows] == [
        ("GET", "/v1/ready", 200), ("POST", "/v1/engine", 200), ("POST", "/v1/engine", 200)]
    assert rows[1]["methods"] == ["layout"] and rows[2]["methods"] == ["tool_poses", "path_spheres"]
    assert all(r["latency_s"] >= 0 and r["session"] == "s1" for r in rows)
    assert rows[2]["engine_s"] == 0.002 and rows[2]["request_bytes"] > 0 and rows[2]["response_bytes"] > 0
    assert all(auth == f"Bearer {TOKEN}" for _, _, auth in mock.seen)          # the proxy adds the token
    s = planner_service.summary(log)
    assert s["calls"] == 3 and s["engine"] == 2 and s["methods"]["tool_poses"] == 1 and s["errors"] == 0


def test_an_engine_error_is_the_clients_engine_error_and_logged(bridge):
    mock, proxy, url, log = bridge
    P = planner.connect(url)
    with pytest.raises(curobo.EngineError, match="not served"):
        P.reset_seed()
    assert _log(log)[-1]["engine_error"] == {"index": 0, "method": "reset_seeds", "type": "ValueError"}


def test_only_the_two_routes_are_forwarded(bridge):
    mock, proxy, url, log = bridge
    t = transport.connect(url)
    with pytest.raises(curobo.BridgeError, match="404"):
        t.get("/v1/anything")
    with pytest.raises(curobo.BridgeError, match="404"):
        t.post("/v1/ready", {})
    assert mock.seen == []                                   # neither reached the service
    assert [r["status"] for r in _log(log)] == [404, 404]


def test_a_refusal_and_an_unreachable_service_are_bridge_errors(tmp_path, monkeypatch):
    mock = Mock(token="other")                               # the service refuses the proxy's token
    sock = str(tmp_path / "p.sock")
    proxy = planner_service.Proxy(sock, "127.0.0.1", mock.port, TOKEN, str(tmp_path / "c.jsonl"))
    try:
        with pytest.raises(curobo.BridgeError, match="401"):
            planner.connect(f"unix:{sock}")
    finally:
        proxy.close()
        mock.httpd.shutdown()
    with pytest.raises(curobo.BridgeError, match="cannot be reached"):
        planner.connect(f"unix:{tmp_path}/nothing.sock")
    monkeypatch.delenv(transport.URL_ENV, raising=False)
    with pytest.raises(curobo.BridgeError, match="without one"):
        planner.connect()
    with pytest.raises(curobo.BridgeError, match="Unix socket"):
        planner.connect("http://127.0.0.1:1")


def test_the_kernels_threads_may_share_one_planner(bridge):
    mock, proxy, url, log = bridge
    P = planner.connect(url)
    errors = []

    def fk(k):
        try:
            s = P.compute_kinematics(curobo.JointState.from_position([[k, 0, 0, 0, 0, 0]], joint_names=JOINTS))
            assert abs(s.tool_poses.get_link_pose("left_tcp").position[0, 0] - k) < 1e-9
        except Exception as e:                               # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=fk, args=(k / 10,)) for k in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    assert len(_log(log)) == 2 + 8
