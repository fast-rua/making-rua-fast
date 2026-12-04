"""vision: SAM3 and Contact-GraspNet for your programs, as plain functions on frames (docs/VISION.md).

    import vision
    f = r.cameras(["top"])["top"]
    found = vision.ground(f, "blue bowl")              # Regions: .masks (n x H x W bool), .boxes, .scores
    per_point = vision.segment(f, [(320, 240)])        # [Masks]: .masks (m x H x W bool), .scores, .error
    g = vision.grasps(f, found.masks[0])               # Grasps: .poses (m x 4 x 4, f's camera), .scores, .widths, ...
    T = vision.tcp_poses(f, g.poses)                   # the TCP's world poses: r.move(T[0], ee="left")

Each call sends its arrays to the vision process outside the sandbox, which passes them to the model's service and
returns the service's answer as numpy, as the service gave it: nothing filtered, reordered or kept between calls. The
facts that relate an answer to the frame and the robot (back-projection, the camera's pose, Contact-GraspNet's gripper
frame against the TCP) are in vision/geometry.py, as constants and short functions. Standard library and numpy only.
Thread-safe: each thread has its own connection, so the calls work inside kernel.queue(fn) actions; calls to the same
model are served one at a time, to different models at once.
"""
from __future__ import annotations

import itertools
import os
import socket
import threading
from typing import NamedTuple

import numpy as np

from vision import _wire
from vision.geometry import (DEPTH_RANGE_M, GRASPNET_DEPTH_M, GRASPNET_TO_TCP, camera_points, tcp_poses, to_camera,
                             to_world, world_points)

__all__ = ["ground", "segment", "grasps", "connect", "Vision", "Regions", "Masks", "Grasps", "VisionError",
           "camera_points", "world_points", "to_world", "to_camera", "tcp_poses", "GRASPNET_TO_TCP",
           "GRASPNET_DEPTH_M", "DEPTH_RANGE_M"]
DEFAULT_TIMEOUT_S = 120.0


class VisionError(Exception):
    """A call that failed. error: {"code", "message", ...}: the service refused the request ("service_request", with
    its "detail"), gave no answer or an HTTP 5xx ("service_transient"), answered out of its format ("service_response");
    the arguments could not be sent ("invalid_arguments"); the vision process is unreachable ("unavailable"), too slow
    ("timeout") or failed itself ("proxy_error")."""

    def __init__(self, error: dict):
        self.error = dict(error)
        self.code = self.error.get("code")
        super().__init__(f"{self.code}: {self.error.get('message')}")


class Regions(NamedTuple):
    """SAM3's text grounding, in its order (best score first). masks: n x H x W bool; boxes: n x 4, [u0, v0, u1, v1]
    pixels as the model gives them (floats); scores: n."""
    masks: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray

    def __repr__(self):
        return (f"Regions(n={len(self.scores)}, scores={np.round(self.scores, 3).tolist()}, "
                f"pixels={[int(m.sum()) for m in self.masks]}, boxes={np.round(self.boxes).astype(int).tolist()})")


class Masks(NamedTuple):
    """SAM3's answer to one point, in its order (its multimask outputs, not sorted). masks: m x H x W bool; scores: m,
    its estimate of each mask's IoU; error: None, or the service's record when it failed on this point."""
    masks: np.ndarray
    scores: np.ndarray
    error: dict | None

    def __repr__(self):
        return (f"Masks(m={len(self.scores)}, scores={np.round(self.scores, 3).tolist()}, "
                f"pixels={[int(m.sum()) for m in self.masks]}" + (f", error={self.error}" if self.error else "") + ")")


class Grasps(NamedTuple):
    """Contact-GraspNet's grasps of one target, in its order (best score first). poses: m x 4 x 4, its gripper frame in
    the camera frame of the frame asked about (geometry.GRASPNET_TO_TCP; tcp_poses gives the TCP's world poses);
    scores: m; widths: m, the predicted opening (m); contacts: m x 3, the point each grasp was predicted at (camera
    frame); info: the service's record of its input (crop and point counts)."""
    poses: np.ndarray
    scores: np.ndarray
    widths: np.ndarray
    contacts: np.ndarray
    info: dict

    def __repr__(self):
        return (f"Grasps(m={len(self.scores)}, scores={np.round(self.scores, 3).tolist()}, "
                f"widths={np.round(self.widths, 4).tolist()})")


class Vision:
    """A client of the vision process, with ground, segment and grasps as methods (the module's functions use one
    from $VISION_ADDR). Any thread may call; each thread connects on its own."""

    def __init__(self, addr: str, timeout: float = DEFAULT_TIMEOUT_S):
        if not addr.startswith("unix:"):
            raise ValueError(f"{addr}: expected unix:/path")
        self.addr, self.timeout = addr, float(timeout)
        self._local = threading.local()
        self._ids = itertools.count(1)
        self._ids_lock = threading.Lock()

    def __repr__(self):
        return f"Vision({self.addr!r})"

    def _socket(self) -> socket.socket:
        s = getattr(self._local, "sock", None)
        if s is not None and getattr(self._local, "pid", None) == os.getpid():
            return s
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(self.addr[5:])
        except OSError as e:
            s.close()
            raise VisionError({"code": "unavailable", "message": f"the vision process at {self.addr}: {e}"}) from None
        self._local.sock, self._local.pid = s, os.getpid()
        return s

    def _drop(self) -> None:
        s = getattr(self._local, "sock", None)
        self._local.sock = None
        if s is not None:
            try:
                s.close()
            except OSError:
                pass

    def request(self, op: str, params: dict | None = None, arrays: dict | None = None):
        """One request and its answer: (reply header, reply arrays). VisionError when it fails. A connection the
        vision process closed while it was idle is replaced once, transparently (every request is free of side
        effects, so sending it again is safe)."""
        with self._ids_lock:
            rid = next(self._ids)
        header = {"op": op, "params": params or {}, "id": rid, "pid": os.getpid(),
                  "thread": threading.current_thread().name}
        for attempt in (0, 1):
            reused = getattr(self._local, "sock", None) is not None and getattr(self._local, "pid", None) == os.getpid()
            s = self._socket()
            try:
                s.settimeout(self.timeout)
                _wire.send(s, header, arrays)
                got = _wire.recv(s)
            except socket.timeout:
                self._drop()
                raise VisionError({"code": "timeout", "message": f"no answer within {self.timeout:g} s"}) from None
            except BaseException as e:                   # a stopped action too: the connection is in an unknown state
                self._drop()
                if isinstance(e, (BrokenPipeError, ConnectionResetError)) and reused and attempt == 0:
                    continue                             # closed while idle: connect again
                if isinstance(e, (OSError, _wire.WireError)):
                    raise VisionError({"code": "unavailable", "message": f"the vision process: {e!r}"}) from None
                raise
            if got is None:
                self._drop()
                if reused and attempt == 0:
                    continue                             # closed while idle: connect again
                raise VisionError({"code": "unavailable", "message": "the vision process closed the connection"})
            break
        reply, out = got
        if reply.get("id") != rid:
            self._drop()
            raise VisionError({"code": "unavailable", "message": "the vision process answered another request"})
        if not reply.get("ok"):
            raise VisionError(reply.get("error") or {"code": "unknown", "message": str(reply)})
        return reply, out

    def hello(self) -> dict:
        """What the vision process serves: its functions, and each service's identity."""
        return self.request("hello")[0]

    def ground(self, frame, text: str, k: int = 3) -> Regions:
        """SAM3's regions of frame.rgb for a description: at most k, best first (docs/VISION.md)."""
        _, out = self.request("ground", {"text": text, "k": k}, {"rgb": _rgb(frame)})
        return Regions(out["masks"], out["boxes"], out["scores"])

    def segment(self, frame, points_uv, k: int = 3) -> list:
        """SAM3's masks of frame.rgb for each [u, v] pixel on its own: per point, the first k of its answer, in its
        order (docs/VISION.md)."""
        points = [[int(u), int(v)] for u, v in points_uv]
        reply, out = self.request("segment", {"points_uv": points}, {"rgb": _rgb(frame)})
        return [Masks(out[f"masks{i}"][:k], out[f"scores{i}"][:k], q.get("error"))
                for i, q in enumerate(reply["queries"])]

    def grasps(self, frame, mask, scene=None, k: int = 32, seed: int = 0) -> Grasps:
        """Contact-GraspNet's grasps of the target mask (H x W on frame), in frame's camera frame: the target is
        camera_points(frame, mask), the scene camera_points(frame) or scene, N x 3 world points (docs/VISION.md)."""
        target = camera_points(frame, mask)
        scene = camera_points(frame) if scene is None else to_camera(frame, np.asarray(scene, np.float64).reshape(-1, 3))
        arrays = {"target": target.astype(np.float32), "scene": scene.astype(np.float32)}
        reply, out = self.request("grasps", {"k": k, "seed": seed}, arrays)
        return Grasps(out["poses"], out["scores"], out["widths"], out["contacts"], reply.get("input") or {})

    def close(self) -> None:
        """Close this thread's connection (each thread's closes when the thread ends)."""
        self._drop()


def _rgb(frame) -> np.ndarray:
    rgb = getattr(frame, "rgb", None)
    if rgb is None:
        raise VisionError({"code": "invalid_arguments", "message": "the frame has no rgb image"})
    return np.asarray(rgb, dtype=np.uint8)


_DEFAULT: list = []
_DEFAULT_LOCK = threading.Lock()


def connect(addr: str | None = None, timeout: float = DEFAULT_TIMEOUT_S) -> Vision:
    """A client of the vision process at addr (default $VISION_ADDR); timeout: seconds one call may take."""
    addr = addr or os.environ.get("VISION_ADDR")
    if not addr:
        raise VisionError({"code": "unavailable", "message": "no $VISION_ADDR: this episode runs without vision"})
    v = Vision(addr, timeout)
    v.hello()
    return v


def _default() -> Vision:
    with _DEFAULT_LOCK:
        if not _DEFAULT:
            _DEFAULT.append(connect())
        return _DEFAULT[0]


def ground(frame, text: str, k: int = 3) -> Regions:
    """Vision.ground on the default client ($VISION_ADDR)."""
    return _default().ground(frame, text, k)


def segment(frame, points_uv, k: int = 3) -> list:
    """Vision.segment on the default client ($VISION_ADDR)."""
    return _default().segment(frame, points_uv, k)


def grasps(frame, mask, scene=None, k: int = 32, seed: int = 0) -> Grasps:
    """Vision.grasps on the default client ($VISION_ADDR)."""
    return _default().grasps(frame, mask, scene, k, seed)
