"""Stand-ins for ORA's resident SAM3 and Contact-GraspNet services (tests only), on loopback HTTP, answering ORA's
wire schemas (ora/agent/model_services/resident.py) so that ORA's own clients accept them. They see a synthetic scene
(`scene`): one red box on a grey table under a camera looking straight down. SAM3 grounds the red pixels and answers a
point with three masks (squares of 7 and 13 pixels around it, and the box or the table it is on); CGN
answers, for any target, a grasp whose approach is the camera's +z and whose jaw line is the camera's +x, its contact
baseline (CGN's origin plus 103.4 mm along the approach) at the target points' centroid: the known answer.
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from tasks import ora_pin

W, H = 160, 120
K = np.array([[150.0, 0, W / 2], [0, 150.0, H / 2], [0, 0, 1]])
CAMERA_Z = 0.6
CAMERA_XY = (0.3, 0.0)
BOX_CENTER, BOX_HALF, BOX_TOP = (0.35, 0.05), 0.03, 0.04
CGN_DEPTH_M = 0.1034
ADAPTER = "ab" * 32


def camera_T() -> np.ndarray:
    """World <- optical of a camera looking straight down: image +x is world +x, image +y world -y."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [CAMERA_XY[0], CAMERA_XY[1], CAMERA_Z]
    return T


def scene():
    """(rgb, depth, K, T): the table at z = 0 and the box's top at BOX_TOP."""
    T = camera_T()
    v, u = np.mgrid[0:H, 0:W].astype(float)
    x = CAMERA_XY[0] + (u - K[0, 2]) / K[0, 0]
    y = CAMERA_XY[1] - (v - K[1, 2]) / K[1, 1]
    depth = np.full((H, W), CAMERA_Z, np.float32)
    rgb = np.full((H, W, 3), 128, np.uint8)
    xb = CAMERA_XY[0] + (u - K[0, 2]) * (CAMERA_Z - BOX_TOP) / K[0, 0]
    yb = CAMERA_XY[1] - (v - K[1, 2]) * (CAMERA_Z - BOX_TOP) / K[1, 1]
    box = (np.abs(xb - BOX_CENTER[0]) <= BOX_HALF) & (np.abs(yb - BOX_CENTER[1]) <= BOX_HALF)
    depth[box] = CAMERA_Z - BOX_TOP
    rgb[box] = (200, 30, 30)
    del x, y
    return rgb, depth, K.copy(), T


def red(rgb) -> np.ndarray:
    rgb = np.asarray(rgb)
    return (rgb[..., 0] > 150) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)


def _npy(a) -> str:
    b = io.BytesIO()
    np.save(b, np.ascontiguousarray(a), allow_pickle=False)
    return base64.b64encode(b.getvalue()).decode()


def _png(text: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(text))).convert("RGB"))


class Services:
    """Both services on ephemeral loopback ports. delay_s: each answer waits that long (a number, or {service:
    seconds}); fail: answer 503. Counts every request it answered and the most in flight at once, in all and per
    service (max_in_flight_by)."""

    def __init__(self):
        ora_pin.load()
        from ora.agent.model_services.clients import CONTACT_GRASPNET_MODEL_IDENTITY, SAM3_MODEL_IDENTITY
        self.models = {"segmentation": dict(SAM3_MODEL_IDENTITY), "grasp_proposals": dict(CONTACT_GRASPNET_MODEL_IDENTITY)}
        self.delay_s, self.fail = 0.0, False
        self.requests, self.in_flight, self.max_in_flight = [], 0, 0
        self.in_flight_by, self.max_in_flight_by = {}, {}
        self.lock = threading.Lock()
        self.started = time.time()
        self.servers = {name: self._server(name) for name in self.models}

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.servers[name].server_address[1]}"

    def close(self):
        for s in self.servers.values():
            s.shutdown()
            s.server_close()

    def identity(self, name):
        return {"schema": "ora.model-service-response-identity.v1", "instance_id": f"mock-{name}", "pid": os.getpid(),
                "started_unix_s": self.started, "adapter_sha256": ADAPTER}

    def health(self, name):
        return {"schema": "ora.model-service.health.v1", "ready": True, "service": name, "model": self.models[name],
                "warmup_complete": True, "load_count": 1, "adapter_sha256": ADAPTER, "protocol_version": 1,
                "instance_id": f"mock-{name}", "started_unix_s": self.started, "pid": os.getpid(),
                "capabilities": (["segment_point", "ground_text", "segment_points_v1"] if name == "segmentation"
                                 else ["grasp_proposals_v1"])}

    def answer(self, name, path, body):
        metrics = {"queue_ms": 0.0, "inference_ms": 1.0, "total_ms": 1.0}
        common = {"service_identity": self.identity(name), "model": self.models[name], "metrics": metrics,
                  "request_id": f"mock-{len(self.requests)}"}
        if path == "/v1/ground-text":
            mask = red(_png(body["image_png_base64"]))
            if "nothing" in body["text"] or not mask.any():
                masks, scores, boxes = np.zeros((0, *mask.shape), bool), np.zeros(0), np.zeros((0, 4))
            else:
                v, u = np.nonzero(mask)
                masks, scores = mask[None], np.array([0.9])
                boxes = np.array([[u.min(), v.min(), u.max() + 1, v.max() + 1]], float)
            return {"schema": "ora.model-service.ground-text.v1", **common, "masks_npy_base64": _npy(masks),
                    "scores_npy_base64": _npy(scores), "boxes_xyxy_npy_base64": _npy(boxes)}
        if path == "/v1/segment-points":
            mask = red(_png(body["image_png_base64"]))
            queries = []
            for i, (u, v) in enumerate(body["points_uv"]):
                m, score = (mask, 0.9) if mask[v, u] else (~mask, 0.3)
                cands = []
                for j, (half, sq_score) in enumerate(((3, 0.6), (6, 0.5))):
                    sq = np.zeros(mask.shape, bool)
                    sq[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1] = True
                    cands.append({"source_index": j, "score": sq_score, "mask_npy_base64": _npy(sq)})
                cands.append({"source_index": 2, "score": score, "mask_npy_base64": _npy(m)})
                queries.append({"query_index": i, "point_uv": [u, v], "error": None, "candidates": cands})
            return {"schema": "ora.model-service.segment-points.v1", **common, "queries": queries, "image_encodings": 1}
        if path == "/v1/grasp-proposals":
            target = np.load(io.BytesIO(base64.b64decode(body["target_points_npy_base64"])))
            c = target.astype(float).mean(axis=0)
            poses, openings, scores = [], [], []
            for turn, opening, score in ((0.0, 0.05, 0.9), (np.pi / 2, 0.05, 0.8), (0.0, 0.12, 0.7)):
                P = np.eye(4)
                P[:3, :3] = [[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]
                P[:3, 3] = c - CGN_DEPTH_M * P[:3, 2]
                poses.append(P), openings.append(opening), scores.append(score)
            return {"schema": "ora.model-service.grasp-proposals.v1", **common,
                    "poses_camera_npy_base64": _npy(np.array(poses)), "scores_npy_base64": _npy(np.array(scores)),
                    "openings_m_npy_base64": _npy(np.array(openings)),
                    "contact_points_camera_npy_base64": _npy(np.repeat(c[None], 3, axis=0))}
        return None

    def _server(self, name):
        services = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/healthz":
                    return self._send(200, services.health(name))
                return self._send(404, {"detail": "no such path"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with services.lock:
                    services.in_flight += 1
                    services.max_in_flight = max(services.max_in_flight, services.in_flight)
                    services.in_flight_by[name] = services.in_flight_by.get(name, 0) + 1
                    services.max_in_flight_by[name] = max(services.max_in_flight_by.get(name, 0),
                                                          services.in_flight_by[name])
                    services.requests.append((name, self.path))
                try:
                    delay = services.delay_s.get(name, 0.0) if isinstance(services.delay_s, dict) else services.delay_s
                    if delay:
                        time.sleep(delay)
                    if services.fail:
                        return self._send(503, {"detail": "mock service down"})
                    reply = services.answer(name, self.path, body)
                    return self._send(200, reply) if reply is not None else self._send(404, {"detail": "no such path"})
                finally:
                    with services.lock:
                        services.in_flight -= 1
                        services.in_flight_by[name] -= 1

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
