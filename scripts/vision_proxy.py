"""The vision proxy: the SAM3 and Contact-GraspNet services for the agent's `vision` client, on the trusted side of the
sandbox.

scripts/agent_run_real.py starts it with --vision, outside the sandbox, under the robot venv's Python:

    python scripts/vision_proxy.py --socket TMP/sock/vision.sock --root RUN/vision [--services NAME=URL,NAME=URL]

It does what the sandbox cannot: reach the services' HTTP APIs (the sandbox has no network). Each request carries its
arrays; each answer is the service's, as numpy, in the service's order. Nothing is filtered, ranked, moved to another
frame or kept between requests: that is the client's (vision/, vision/geometry.py), in the sandbox, where the agent
reads it.

The services (on the GPU host, reached through a local tunnel; nothing is started or configured here):

- SAM3, `sam3`: POST /v1/ground-text {image_png_base64, text, max_candidates} -> masks_npy_base64 (n x H x W),
  scores_npy_base64, boxes_xyxy_npy_base64; POST /v1/segment-points {image_png_base64, points_uv} -> queries, one per
  point: {query_index, point_uv, candidates [{source_index, score, mask_npy_base64}], error}.
- Contact-GraspNet, `contact_graspnet`: POST /v1/grasp-proposals {scene_points_npy_base64, target_points_npy_base64
  (N x 3 float32, one camera's frame), max_candidates, forward_passes (1), seed} -> poses_camera_npy_base64,
  scores_npy_base64, openings_m_npy_base64, contact_points_camera_npy_base64, input_regime.

Each request names its schema (SCHEMAS) and each answer its own, with request_id, model, metrics {queue_ms,
inference_ms, total_ms} and service_identity. Arrays are .npy files in base64, images PNG. A refused request is an HTTP
4xx with {"detail"}. GET /healthz says whether a service is ready (HEALTH). No credentials: the URLs are the tunnel's
loopback ports, from --services, else $VISION_SERVICES, else DEFAULT_SERVICES (this station's tunnel).

Each service is reached by one request at a time (a lock per service: a ground does not wait behind a grasps), over a
kept-alive connection; hello takes none. Every message is logged to ROOT/calls.jsonl: what was asked, digests of its
arrays and of the answer, how long it waited and took, and the service's request id and latency. Standard library,
numpy and Pillow (PNG).
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import http.client
import io
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback
from urllib.parse import urlsplit

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vision import _wire                                  # noqa: E402

DEFAULT_SERVICES = "sam3=http://127.0.0.1:8314,contact_graspnet=http://127.0.0.1:8315"
# GET /healthz: {"schema": HEALTH_SCHEMA, "ready": true, "warmup_complete": true, "service": NAME, "capabilities"}
HEALTH_SCHEMA = "ora.model-service.health.v1"
HEALTH = {"sam3": ("segmentation", ("ground_text", "segment_points_v1")),
          "contact_graspnet": ("grasp_proposals", ("grasp_proposals_v1",))}
IDENTITY = ("instance_id", "pid", "started_unix_s", "adapter_sha256", "model", "protocol_version", "replicas",
            "capabilities", "input_policy")
SCHEMAS = {route: (f"ora.model-service.{route}-request.v1", f"ora.model-service.{route}.v1")
           for route in ("ground-text", "segment-points", "grasp-proposals")}
TIMEOUT_S = {"sam3": 30.0, "contact_graspnet": 45.0}      # one request's answer
SERVICE_OF = {"ground": "sam3", "segment": "sam3", "grasps": "contact_graspnet"}
IDLE_S = 300.0                                            # a connection idle this long between requests is closed
MESSAGE_S = 30.0                                          # a request begun, or an answer sent, must move within this


def sha256(b) -> str:
    return hashlib.sha256(b).hexdigest()


def array_digests(arrays: dict) -> dict:
    return {k: {"dtype": v.dtype.name, "shape": list(v.shape), "sha256": sha256(np.ascontiguousarray(v).tobytes())}
            for k, v in arrays.items()}


def parse_services(text: str) -> dict:
    """NAME=URL,NAME=URL -> {name: url}, one URL for each of HEALTH's names."""
    out = {}
    for item in (text or "").split(","):
        name, _, url = item.strip().partition("=")
        if name:
            out[name.strip()] = url.strip()
    if set(out) != set(HEALTH):
        raise ValueError(f"services {text!r}: expected one URL for each of {sorted(HEALTH)}, as NAME=URL,NAME=URL")
    return out


def npy(a: np.ndarray) -> str:
    b = io.BytesIO()
    np.save(b, np.ascontiguousarray(a), allow_pickle=False)
    return base64.b64encode(b.getvalue()).decode("ascii")


def from_npy(text) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(text, validate=True)), allow_pickle=False)


def png(rgb: np.ndarray) -> str:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


class Refused(Exception):
    """A request answered with an error record (code, message, ...)."""

    def __init__(self, code: str, message: str, **fields):
        super().__init__(message)
        self.error = {"code": code, "message": message, **fields}


class Service:
    """One HTTP service: JSON in and out over one kept-alive connection, used by one caller at a time."""

    def __init__(self, name: str, url: str, timeout_s: float):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"{name}: {url!r} is not an http(s) URL")
        self.name, self.url, self.timeout_s = name, url.rstrip("/"), float(timeout_s)
        self.host, self.port, self.prefix = parts.hostname, parts.port, parts.path.rstrip("/")
        self.connection_class = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self.conn = None

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def call(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode()
        headers = {} if body is None else {"Content-Type": "application/json"}
        for attempt in (0, 1):
            reused = self.conn is not None
            if self.conn is None:
                self.conn = self.connection_class(self.host, self.port, timeout=self.timeout_s)
            try:
                self.conn.request(method, self.prefix + path, body=body, headers=headers)
                response = self.conn.getresponse()
                data = response.read()
            except (ConnectionResetError, BrokenPipeError) as e:    # RemoteDisconnected too
                self.close()
                if reused and attempt == 0:
                    continue                                         # a kept-alive connection the server closed
                raise Refused("service_transient", f"{self.name}: {e!r}") from None
            except (OSError, http.client.HTTPException) as e:        # a timeout is an OSError
                self.close()
                raise Refused("service_transient", f"{self.name}: no answer ({e!r}; timeout "
                                                   f"{self.timeout_s:g} s)") from None
            if response.will_close:
                self.close()
            break
        try:
            answer = json.loads(data)
        except ValueError:
            answer = None
        if response.status >= 400:
            detail = answer.get("detail") if isinstance(answer, dict) else data[:500].decode(errors="replace")
            raise Refused("service_request" if response.status < 500 else "service_transient",
                          f"{self.name} answered HTTP {response.status}: {detail}", status=response.status,
                          detail=detail)
        if not isinstance(answer, dict):
            raise Refused("service_response", f"{self.name}: the answer is not a JSON object")
        return answer


@contextlib.contextmanager
def _reading(name: str):
    """An answer that is not in the service's format: service_response, not a crash."""
    try:
        yield
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise Refused("service_response", f"{name}: an answer out of its format ({e!r})") from None


class Services:
    """The two services' requests: each request's arrays in the service's format, each answer's arrays back as numpy,
    in the service's order. urls: {name: url} for HEALTH's names."""

    def __init__(self, urls: dict, timeout_s: dict | None = None):
        timeout_s = {**TIMEOUT_S, **(timeout_s or {})}
        self.services = {name: Service(name, urls[name], timeout_s[name]) for name in HEALTH}
        self.health = {}

    def ready(self) -> dict:
        """Each service's GET /healthz, required ready and warm with the capabilities used here; RuntimeError if not.
        {name: its identity}."""
        for name, (kind, capabilities) in HEALTH.items():
            service = self.services[name]
            try:
                h = service.call("GET", "/healthz")
            except Refused as e:
                raise RuntimeError(f"{name} at {service.url}: {e}") from None
            if (h.get("schema") != HEALTH_SCHEMA or h.get("ready") is not True or h.get("warmup_complete") is not True
                    or h.get("service") != kind or not set(capabilities) <= set(h.get("capabilities") or ())):
                raise RuntimeError(f"{name} at {service.url} is not a ready {kind} service with {list(capabilities)}: "
                                   + json.dumps({k: h.get(k) for k in ("schema", "ready", "warmup_complete", "service",
                                                                       "capabilities")}))
            self.health[name] = {k: h[k] for k in IDENTITY if k in h}
        return self.health

    def describe(self) -> dict:
        return {"functions": ["ground", "segment", "grasps"],
                "services": {name: {"url": s.url, **self.health.get(name, {})} for name, s in self.services.items()}}

    def _post(self, name: str, route: str, payload: dict) -> tuple:
        request_schema, answer_schema = SCHEMAS[route]
        t0 = time.perf_counter()
        answer = self.services[name].call("POST", f"/v1/{route}", {"schema": request_schema, **payload})
        roundtrip = (time.perf_counter() - t0) * 1000
        if answer.get("schema") != answer_schema:
            raise Refused("service_response", f"{name}: answered schema {answer.get('schema')!r}, not {answer_schema}")
        metrics = answer.get("metrics") if isinstance(answer.get("metrics"), dict) else {}
        meta = {"request_id": answer.get("request_id"),
                "instance_id": (answer.get("service_identity") or {}).get("instance_id"),
                "latency_ms": {"roundtrip": round(roundtrip, 3),
                               **{f"service_{k[:-3]}": metrics.get(k) for k in ("queue_ms", "inference_ms", "total_ms")}}}
        return answer, meta

    def ground(self, params: dict, arrays: dict) -> tuple:
        rgb = _image(arrays)
        answer, meta = self._post("sam3", "ground-text", {"image_png_base64": png(rgb), "text": params.get("text"),
                                                          "max_candidates": params.get("k")})
        with _reading("sam3"):
            masks = from_npy(answer["masks_npy_base64"]).astype(bool)
            scores = from_npy(answer["scores_npy_base64"]).astype(np.float64).reshape(-1)
            boxes = from_npy(answer["boxes_xyxy_npy_base64"]).astype(np.float64).reshape(-1, 4)
            if masks.size == 0:
                masks = np.zeros((0, *rgb.shape[:2]), bool)
            if masks.shape[1:] != rgb.shape[:2] or not len(masks) == len(scores) == len(boxes):
                raise ValueError(f"masks {masks.shape}, scores {scores.shape}, boxes {boxes.shape}")
        return {"meta": meta}, {"masks": masks, "boxes": boxes, "scores": scores}

    def segment(self, params: dict, arrays: dict) -> tuple:
        rgb = _image(arrays)
        answer, meta = self._post("sam3", "segment-points", {"image_png_base64": png(rgb),
                                                             "points_uv": params.get("points_uv")})
        rows, out = [], {}
        with _reading("sam3"):
            for i, query in enumerate(answer["queries"]):
                candidates = query.get("candidates") or []
                masks = [from_npy(c["mask_npy_base64"]).astype(bool) for c in candidates]
                out[f"masks{i}"] = np.stack(masks) if masks else np.zeros((0, *rgb.shape[:2]), bool)
                out[f"scores{i}"] = np.asarray([float(c["score"]) for c in candidates], np.float64)
                if out[f"masks{i}"].shape[1:] != rgb.shape[:2]:
                    raise ValueError(f"point {i}: masks {out[f'masks{i}'].shape}")
                rows.append({"point_uv": query.get("point_uv"), "error": query.get("error"),
                             "source_index": [c.get("source_index") for c in candidates]})
        return {"queries": rows, "meta": meta}, out

    def grasps(self, params: dict, arrays: dict) -> tuple:
        points = {}
        for name in ("scene", "target"):
            a = arrays.get(name)
            if a is None or a.ndim != 2 or a.shape[1] != 3:
                raise Refused("invalid_arguments", f"grasps needs {name}: N x 3 points", field=name)
            points[name] = a.astype(np.float32)
        answer, meta = self._post("contact_graspnet", "grasp-proposals", {
            "scene_points_npy_base64": npy(points["scene"]), "target_points_npy_base64": npy(points["target"]),
            "max_candidates": params.get("k"), "forward_passes": 1, "seed": params.get("seed")})
        with _reading("contact_graspnet"):
            out = {"poses": from_npy(answer["poses_camera_npy_base64"]).astype(np.float64).reshape(-1, 4, 4),
                   "scores": from_npy(answer["scores_npy_base64"]).astype(np.float64).reshape(-1),
                   "widths": from_npy(answer["openings_m_npy_base64"]).astype(np.float64).reshape(-1),
                   "contacts": from_npy(answer["contact_points_camera_npy_base64"]).astype(np.float64).reshape(-1, 3)}
            if len({len(v) for v in out.values()}) != 1:
                raise ValueError({k: v.shape for k, v in out.items()})
        return {"input": answer.get("input_regime"), "meta": meta}, out


def _image(arrays: dict) -> np.ndarray:
    rgb = arrays.get("rgb")
    if rgb is None or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise Refused("invalid_arguments", "needs rgb: an H x W x 3 uint8 image", field="rgb")
    return rgb


# ------------------------------------------------------------------------------------------------ the server
class Proxy:
    """The socket the sandbox's client reaches: one thread per connection, one request at a time per service, every
    message logged (module docstring). vision: Services, or anything with its describe/ground/segment/grasps."""

    def __init__(self, vision, log_path: str, idle_s: float = IDLE_S, message_s: float = MESSAGE_S):
        self.vision, self.idle_s, self.message_s = vision, float(idle_s), float(message_s)
        self.log = open(log_path, "a")
        self.log_lock = threading.Lock()
        self.locks = {name: threading.Lock() for name in set(SERVICE_OF.values())}
        self.connections = 0
        self.srv = None
        self.stopping = threading.Event()

    def serve(self, path: str) -> None:
        if os.path.exists(path):
            os.unlink(path)
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(path)
        os.chmod(path, 0o600)
        self.srv.listen(64)
        threading.Thread(target=self._accept, daemon=True, name="vision-accept").start()

    def close(self) -> None:
        self.stopping.set()
        if self.srv is not None:
            try:
                self.srv.close()
            except OSError:
                pass
        with self.log_lock:
            self.log.close()

    def _accept(self) -> None:
        while not self.stopping.is_set():
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            self.connections += 1
            threading.Thread(target=self._connection, args=(conn, self.connections), daemon=True,
                             name=f"vision-conn-{self.connections}").start()

    def _connection(self, conn: socket.socket, number: int) -> None:
        """Requests one after another: up to idle_s for the next to begin (then the connection is closed: the client
        connects again), message_s for each read and write of one once begun (a stalled one is dropped and logged)."""
        with conn:
            while not self.stopping.is_set():
                conn.settimeout(self.idle_s)
                try:
                    got = _wire.recv(conn, body_timeout=self.message_s)
                except socket.timeout as e:
                    if getattr(e, "_ora_async_pi_begun", False):
                        self._write({"t": time.time(), "conn": number, "op": None, "ok": False,
                                     "error": {"code": "bad_message", "message": f"a request stalled for "
                                                                                 f"{self.message_s:g} s"}})
                    return
                except (OSError, ConnectionError):
                    return
                except _wire.WireError as e:
                    error = {"code": "bad_message", "message": str(e)}
                    self._write({"t": time.time(), "conn": number, "op": None, "ok": False, "error": error})
                    try:
                        _wire.send(conn, {"ok": False, "error": error})
                    except OSError:
                        pass
                    return
                if got is None:
                    return
                reply, out = self.handle(*got, number=number)
                try:
                    conn.settimeout(self.message_s)
                    _wire.send(conn, reply, out)
                except OSError:
                    return

    def handle(self, header: dict, arrays: dict, number: int = 0):
        """One request: (reply header, reply arrays), and its line in calls.jsonl."""
        t0, op = time.time(), header.get("op")
        params = header.get("params") if isinstance(header.get("params"), dict) else {}
        entry = {"t": round(t0, 6), "conn": number, "id": header.get("id"), "op": op, "pid": header.get("pid"),
                 "thread": header.get("thread"), "params": params,
                 "request": {"sha256": sha256(json.dumps({"op": op, "params": params}, sort_keys=True).encode()),
                             "arrays": array_digests(arrays)}}
        out = {}
        try:
            lock = self.locks.get(SERVICE_OF.get(op)) or contextlib.nullcontext()
            with lock:
                entry["waited_ms"] = round((time.time() - t0) * 1000, 2)
                if op == "hello":
                    result = self.vision.describe()
                elif op in SERVICE_OF:
                    result, out = getattr(self.vision, op)(params, arrays)
                else:
                    raise Refused("unknown_op", f"unknown op {op!r}: hello, ground, segment or grasps")
            reply = {"ok": True, **result}
        except Refused as e:
            reply, out = {"ok": False, "error": e.error}, {}
        except Exception as e:                                   # noqa: BLE001 -- answered, logged, not fatal
            traceback.print_exc()
            reply, out = {"ok": False, "error": {"code": "proxy_error", "message": f"{type(e).__name__}: {e}"}}, {}
        reply["id"] = header.get("id")
        meta = reply.get("meta") or {}
        entry.update(ok=reply["ok"], dur_ms=round((time.time() - t0) * 1000, 2),
                     service={k: meta[k] for k in ("request_id", "instance_id", "latency_ms") if k in meta} or None,
                     returned=sum(len(v) for k, v in out.items() if k.startswith("scores")),
                     result={"sha256": sha256(json.dumps(reply, sort_keys=True, default=str).encode()),
                             "arrays": {k: v["sha256"] for k, v in array_digests(out).items()}},
                     **({"error": reply["error"]} if not reply["ok"] else {}))
        self._write(entry)
        return reply, out

    def _write(self, entry: dict) -> None:
        with self.log_lock:
            self.log.write(json.dumps(entry, default=str) + "\n")
            self.log.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--socket", required=True, help="the unix socket to serve (mode 0600)")
    ap.add_argument("--root", required=True, help="the run's vision directory, for calls.jsonl")
    ap.add_argument("--services", default=os.environ.get("VISION_SERVICES") or DEFAULT_SERVICES,
                    help=f"the services' URLs, NAME=URL,NAME=URL (default $VISION_SERVICES, else {DEFAULT_SERVICES})")
    ap.add_argument("--ready-file", help="written (JSON) once the services answered and the socket listens")
    a = ap.parse_args(argv)
    parent = os.getppid()
    os.makedirs(a.root, exist_ok=True)
    services = Services(parse_services(a.services))
    try:
        services.ready()
    except RuntimeError as e:
        print(f"vision proxy: {e}", file=sys.stderr, flush=True)
        return 1
    proxy = Proxy(services, os.path.join(a.root, "calls.jsonl"))
    proxy.serve(a.socket)
    if a.ready_file:
        tmp = a.ready_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"ready": True, "pid": os.getpid(), "socket": a.socket, "python": sys.executable,
                       "python_version": sys.version.split()[0], **services.describe()}, f, indent=1, default=str)
        os.replace(tmp, a.ready_file)
    print(f"vision proxy: {a.socket} ({', '.join(f'{k} {s.url}' for k, s in services.services.items())})", flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    while not stop.wait(1.0):
        if os.getppid() != parent:                       # the launcher is gone: so is the episode
            break
    proxy.close()
    try:
        os.unlink(a.socket)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
