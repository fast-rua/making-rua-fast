"""Stand-ins for the SAM3 and Contact-GraspNet services (tests only), on loopback HTTP, answering their wire format
(scripts/vision_proxy.py's docstring). They see a synthetic scene (`scene`): one red box on a grey table under a camera
looking straight down. SAM3 grounds the red pixels and answers a point with three masks, not sorted by score (squares
of 7 and 13 pixels around it, then the box or the table it is on); Contact-GraspNet answers, for any target, three
grasps built as Contact-GraspNet builds them (`cgn_pose`): approach the camera's +z, jaw line its +x (and turned 90
degrees, and one 120 mm wide), the jaws' midpoint at the target points' centroid: the known answer. Every request is
kept (`requests`), its arrays decoded.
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

W, H = 160, 120
K = np.array([[150.0, 0, W / 2], [0, 150.0, H / 2], [0, 0, 1]])
CAMERA_Z = 0.6
CAMERA_XY = (0.3, 0.0)
BOX_CENTER, BOX_HALF, BOX_TOP = (0.35, 0.05), 0.03, 0.04
CGN_DEPTH_M = 0.1034
ADAPTER = "ab" * 32
NAMES = {"sam3": "segmentation", "contact_graspnet": "grasp_proposals"}
ALL_NAMES = {**NAMES, "robotrack": "point_tracking"}


def camera_T() -> np.ndarray:
    """World <- camera of a camera looking straight down: image +x is world +x, image +y world -y."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [CAMERA_XY[0], CAMERA_XY[1], CAMERA_Z]
    return T


def scene():
    """(rgb, depth, K, T): the table at z = 0 and the box's top at BOX_TOP."""
    T = camera_T()
    v, u = np.mgrid[0:H, 0:W].astype(float)
    depth = np.full((H, W), CAMERA_Z, np.float32)
    rgb = np.full((H, W, 3), 128, np.uint8)
    xb = CAMERA_XY[0] + (u - K[0, 2]) * (CAMERA_Z - BOX_TOP) / K[0, 0]
    yb = CAMERA_XY[1] - (v - K[1, 2]) * (CAMERA_Z - BOX_TOP) / K[1, 1]
    box = (np.abs(xb - BOX_CENTER[0]) <= BOX_HALF) & (np.abs(yb - BOX_CENTER[1]) <= BOX_HALF)
    depth[box] = CAMERA_Z - BOX_TOP
    rgb[box] = (200, 30, 30)
    return rgb, depth, K.copy(), T


def red(rgb) -> np.ndarray:
    rgb = np.asarray(rgb)
    return (rgb[..., 0] > 150) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)


def cgn_pose(contact, baseline, approach, width) -> np.ndarray:
    """A grasp pose as Contact-GraspNet builds one (its build_6d_grasp): R = [b, a x b, a], t = contact + width / 2 * b
    - 0.1034 * a."""
    b, a = np.asarray(baseline, float), np.asarray(approach, float)
    P = np.eye(4)
    P[:3, :3] = np.column_stack([b, np.cross(a, b), a])
    P[:3, 3] = np.asarray(contact, float) + width / 2 * b - CGN_DEPTH_M * a
    return P


def _npy(a) -> str:
    b = io.BytesIO()
    np.save(b, np.ascontiguousarray(a), allow_pickle=False)
    return base64.b64encode(b.getvalue()).decode()


def _from_npy(text) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(text)), allow_pickle=False)


def _png(text: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(text))).convert("RGB"))


class Refuse(Exception):
    pass


class Services:
    """Both services on ephemeral loopback ports. delay_s: each answer waits that long (a number, or {service:
    seconds}); fail: answer 503; schema: answer this schema instead. Counts every request it answered and the most in
    flight at once, in all and per service (max_in_flight_by), and keeps each POST's body (`requests`: (service, path,
    body with its arrays decoded))."""

    def __init__(self, with_robotrack: bool = False):
        self.models = {"segmentation": {"family": "sam3"}, "grasp_proposals": {"family": "contact_graspnet_pytorch"}}
        self.active_names = dict(NAMES)
        if with_robotrack:
            self.models["point_tracking"] = {"family": "robotracker"}
            self.active_names["robotrack"] = "point_tracking"
        self.delay_s, self.fail, self.schema = 0.0, False, None
        self.requests, self.in_flight, self.max_in_flight = [], 0, 0
        self.in_flight_by, self.max_in_flight_by = {}, {}
        self.connections = 0
        self.lock = threading.Lock()
        self.started = time.time()
        self.servers = {name: self._server(name) for name in self.models}

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.servers[ALL_NAMES.get(name, name)].server_address[1]}"

    def urls(self) -> dict:
        return {name: self.url(name) for name in self.active_names}

    def spec(self) -> str:
        return ",".join(f"{name}={self.url(name)}" for name in self.active_names)

    def close(self):
        for s in self.servers.values():
            s.shutdown()
            s.server_close()

    def identity(self, name):
        return {"schema": "ora.model-service-response-identity.v1", "instance_id": f"mock-{name}", "pid": os.getpid(),
                "started_unix_s": self.started, "adapter_sha256": ADAPTER}

    def health(self, name):
        if name == "point_tracking":
            return {"schema": "b200.robotrack.health.v1", "service": name, "model": "allenai/RoboTracker",
                    "warmup_complete": True, "instance_id": f"mock-{name}", "pid": os.getpid(),
                    "started_unix_s": self.started, "inference_size": [384, 512], "visible_threshold": 0.6,
                    "limits": {"frames": 540, "points": 256, "query_frames": 8}}
        return {"schema": "ora.model-service.health.v1", "ready": True, "service": name, "model": self.models[name],
                "warmup_complete": True, "load_count": 1, "adapter_sha256": ADAPTER, "protocol_version": 1,
                "instance_id": f"mock-{name}", "started_unix_s": self.started, "pid": os.getpid(),
                "capabilities": (["segment_point", "ground_text", "segment_points_v1"] if name == "segmentation"
                                 else ["grasp_proposals_v1"])}

    def answer(self, name, path, body):
        metrics = {"queue_ms": 0.0, "inference_ms": 1.0, "total_ms": 1.0}
        common = {"service_identity": self.identity(name), "model": self.models[name], "metrics": metrics,
                  "request_id": f"mock-{len(self.requests)}"}
        route = path.rsplit("/", 1)[-1]
        if name != "point_tracking" and body.get("schema") != f"ora.model-service.{route}-request.v1":
            raise Refuse("request schema mismatch")
        schema = self.schema or f"ora.model-service.{route}.v1"
        if path == "/v1/ground-text":
            k = body["max_candidates"]
            if type(k) is not int or not 1 <= k <= 3:
                raise Refuse("max_candidates must be an integer in [1,3]")
            mask = red(_png(body["image_png_base64"]))
            if "nothing" in body["text"] or not mask.any():
                masks, scores, boxes = np.zeros((0, *mask.shape), np.uint8), np.zeros(0, np.float32), np.zeros((0, 4))
            else:
                v, u = np.nonzero(mask)
                masks, scores = mask[None].astype(np.uint8), np.array([0.9], np.float32)
                boxes = np.array([[u.min() - 0.4, v.min() - 0.6, u.max() + 1.3, v.max() + 1.2]], np.float32)
            return {"schema": schema, **common, "masks_npy_base64": _npy(masks), "scores_npy_base64": _npy(scores),
                    "boxes_xyxy_npy_base64": _npy(boxes)}
        if path == "/v1/segment-points":
            mask = red(_png(body["image_png_base64"]))
            queries = []
            for i, (u, v) in enumerate(body["points_uv"]):
                if not (0 <= u < mask.shape[1] and 0 <= v < mask.shape[0]):
                    raise Refuse("batch point is outside the source image")
                if u == 0 and v == 0:                     # the corner: the model fails on this point
                    queries.append({"query_index": i, "point_uv": [u, v], "candidates": [],
                                    "error": {"code": "point_inference_failed", "exception_type": "ValueError"}})
                    continue
                m, score = (mask, 0.9) if mask[v, u] else (~mask, 0.3)
                cands = []
                for j, (half, sq_score) in enumerate(((3, 0.6), (6, 0.5))):
                    sq = np.zeros(mask.shape, np.uint8)
                    sq[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1] = 1
                    cands.append({"source_index": j, "score": sq_score, "mask_npy_base64": _npy(sq)})
                cands.append({"source_index": 2, "score": score, "mask_npy_base64": _npy(m.astype(np.uint8))})
                queries.append({"query_index": i, "point_uv": [u, v], "error": None, "candidates": cands})
            return {"schema": schema, **common, "queries": queries, "image_encodings": 1}
        if path == "/v1/grasp-proposals":
            scene_pts, target = body["scene_points_npy_base64"], body["target_points_npy_base64"]
            k, seed = body["max_candidates"], body["seed"]
            if scene_pts.ndim != 2 or scene_pts.shape[1] != 3 or len(scene_pts) < 16 or scene_pts.dtype != np.float32:
                raise Refuse("scene point cloud must be Nx3 with at least 16 points")
            if target.ndim != 2 or target.shape[1] != 3 or len(target) < 16 or target.dtype != np.float32:
                raise Refuse("target point cloud must be Nx3 with at least 16 points")
            if type(k) is not int or not 1 <= k <= 32 or body["forward_passes"] != 1 or type(seed) is not int:
                raise Refuse("max_candidates, forward_passes or seed out of range")
            c = target.astype(float).mean(axis=0)
            x, y, z = np.eye(3)
            grasps = [(x, 0.05, 0.9), (y, 0.05, 0.8), (x, 0.12, 0.7)]
            poses = np.array([cgn_pose(c - w / 2 * b, b, z, w) for b, w, _ in grasps])[:k]
            return {"schema": schema, **common, "poses_camera_npy_base64": _npy(poses.astype(np.float32)),
                    "scores_npy_base64": _npy(np.array([s for *_, s in grasps], np.float32)[:k]),
                    "openings_m_npy_base64": _npy(np.array([w for _, w, _ in grasps], np.float32)[:k]),
                    "contact_points_camera_npy_base64": _npy(np.array([c - w / 2 * b for b, w, _ in grasps],
                                                                      np.float32)[:k]),
                    "input_regime": {"status": "region", "crop_points": len(scene_pts),
                                     "unique_points": len(np.unique(scene_pts, axis=0)), "input_points": 20000}}
        if name == "point_tracking" and path == "/v1/track":
            schema = self.schema or "b200.robotrack.track.v1"
            raw_frames = body.get("frames")
            if raw_frames is None and body.get("video") is None:
                raise Refuse("give exactly one of frames, frames_npy, video")
            pts = np.asarray(body.get("query_points"), dtype=np.float64)
            qf = body.get("query_frames")
            T = len(raw_frames) if raw_frames is not None else 8
            if T < 2:
                raise Refuse("need at least 2 frames")
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 1:
                raise Refuse("query_points must be a non-empty list of finite [x, y]")
            N = len(pts)
            if not isinstance(qf, list) or len(qf) != N or any(not (0 <= int(i) < T) for i in qf):
                raise Refuse("invalid query_frames")
            tracks = np.zeros((T, N, 2), dtype=np.float64)
            vis = np.ones((T, N), dtype=np.float64)
            for j in range(N):
                q = int(qf[j])
                for t in range(T):
                    dt = t - q
                    tracks[t, j] = [pts[j, 0] + 2.0 * dt, pts[j, 1] - 1.0 * dt]
                    if t < q:
                        vis[t, j] = 0.0
            return {"schema": schema, **common, "frame_indices": list(range(T)), "image_size": [H, W],
                    "inference_size": [384, 512], "visible_threshold": 0.6,
                    "tracks": tracks.tolist(), "visibility": vis.tolist()}
        return None

    def _server(self, name):
        services = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"                 # keep-alive, as the services' server

            def log_message(self, *a):
                pass

            def setup(self):
                super().setup()
                with services.lock:
                    services.connections += 1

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
                return self._send(404, {"detail": "Not Found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                decoded = {k: (_from_npy(v) if k.endswith("_npy_base64") else v) for k, v in body.items()}
                with services.lock:
                    services.in_flight += 1
                    services.max_in_flight = max(services.max_in_flight, services.in_flight)
                    services.in_flight_by[name] = services.in_flight_by.get(name, 0) + 1
                    services.max_in_flight_by[name] = max(services.max_in_flight_by.get(name, 0),
                                                          services.in_flight_by[name])
                    services.requests.append((name, self.path, decoded))
                try:
                    delay = services.delay_s.get(name, 0.0) if isinstance(services.delay_s, dict) else services.delay_s
                    if delay:
                        time.sleep(delay)
                    if services.fail:
                        return self._send(503, {"detail": "mock service down"})
                    try:
                        reply = services.answer(name, self.path, decoded)
                    except Refuse as e:
                        return self._send(422, {"detail": str(e)})
                    return self._send(200, reply) if reply is not None else self._send(404, {"detail": "Not Found"})
                finally:
                    with services.lock:
                        services.in_flight -= 1
                        services.in_flight_by[name] -= 1

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
