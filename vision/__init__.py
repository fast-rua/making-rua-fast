"""vision: ORA's perception for your programs, as plain functions on frames (docs/VISION.md).

    import vision
    f = r.cameras(["top"])["top"]
    bowls = vision.ground(f, "white bowl")             # [Region]: .mask, .score, .box, .points, .center, .info
    g = vision.grasps(f, bowls[0].mask, "left")        # Grasps: .T, .pre (n x 4 x 4 TCP poses), .score, .width
    r.move(g.pre[0], ee="left"); r.move(g.T[0], ee="left", line=True)
    parts = vision.segment(f, [(320, 240)])             # [Region] from pixel points

Each call sends its frames to the vision process outside the sandbox, which runs ORA's SAM3 and Contact-GraspNet
clients and ORA's own mask measurement, mask selection and grasp compilation on them, and returns numpy. Nothing is
kept between calls. Standard library and numpy only. Thread-safe: each thread has its own connection, so the calls
work inside kernel.queue(fn) actions; calls to the same model are served one at a time, to different models at once.
"""
from __future__ import annotations

import itertools
import os
import socket
import threading

import numpy as np

from vision import _wire

__all__ = ["ground", "segment", "grasps", "connect", "Vision", "Region", "Grasps", "VisionError"]
DEFAULT_TIMEOUT_S = 120.0


class VisionError(Exception):
    """A call that failed. error: {"code", "message", ...}: a refusal of the arguments ("invalid_arguments"), a
    service's failure ("service_transient", "service_request", "service_permanent"), no usable target or scene
    ("grasp_proposal_failed"), the vision process unreachable ("unavailable") or too slow ("timeout")."""

    def __init__(self, error: dict):
        self.error = dict(error)
        self.code = self.error.get("code")
        super().__init__(f"{self.code}: {self.error.get('message')}")


class Region:
    """One mask on the frame's image. mask: H x W bool; score: the model's (within one call only); box: [u0, v0, u1,
    v1] pixels; points: N x 3 world points of its pixels with depth (None without depth and T); center: ORA's
    localization's center_xyz_m, the median of its depth inliers (None when too few); info: the rest, as ORA measures
    it: info["localization"] (support_z_m, mid_height_z_m, extent_xyz_m, ...), info["mask_summary"], and for segment
    the point it answers and the points it merged (info["sources"])."""

    def __init__(self, mask, score, box, points, info):
        self.mask, self.score, self.box, self.points, self.info = mask, float(score), box, points, info
        loc = info.get("localization") or {}
        self.center = None if loc.get("center_xyz_m") is None else np.asarray(loc["center_xyz_m"], float)

    def __repr__(self):
        c = None if self.center is None else np.round(self.center, 3).tolist()
        return f"Region(score={self.score:.3f}, box={[int(x) for x in self.box]}, pixels={int(self.mask.sum())}, center={c})"


class Grasps:
    """Contact-GraspNet's grasps of one target, admitted, ordered and compiled to the TCP by ORA's grasp code.

    T, pre      n x 4 x 4 world poses of the TCP at the contact and at the pregrasp, as r.move(T, ee=arm) takes
                them: local z the approach, local y the closing line; pre[i] is T[i] backed off along its z
    score       n: the model's score; width: n, its predicted opening (m); approach: n, pre to T (m)
    candidates  ORA's compiled candidates (dicts; their poses are on ORA's TCP frame, local x the closing line)
    rejected    what ORA's admission and compiler turned away, and why
    raw         the model's whole answer in the target camera's frame: poses (m x 4 x 4, its gripper origin, z the
                approach, x the jaw line), scores, openings (m), contacts (m x 3)
    meta        the service's request id and latency, the scene the model saw, the counts"""

    def __init__(self, reply: dict, arrays: dict):
        self.candidates = reply.get("candidates") or []
        self.T = arrays.get("T", np.zeros((0, 4, 4)))
        self.pre = arrays.get("pre", np.zeros((0, 4, 4)))
        self.score = np.asarray([c["backend_score"] for c in self.candidates], float)
        self.width = np.asarray([c["gripper_opening_m"] for c in self.candidates], float)
        self.approach = np.linalg.norm(self.T[:, :3, 3] - self.pre[:, :3, 3], axis=1) if len(self.T) else np.zeros(0)
        diag = dict(reply.get("diagnostics") or {})
        self.rejected = list(diag.pop("rejected", [])) + list(diag.pop("compiler_rejected", []))
        self.raw = {"poses": arrays.get("poses_camera"), "scores": arrays.get("pool_scores"),
                    "openings": arrays.get("openings_m"), "contacts": arrays.get("contacts_camera")}
        self.meta = {**diag, "scene": reply.get("scene"), "arm": reply.get("arm"), "compiler": reply.get("compiler"),
                     "workspace_bounds_m": reply.get("workspace_bounds_m")}

    def __len__(self):
        return len(self.candidates)

    def __repr__(self):
        return (f"Grasps({len(self)} for {self.meta.get('arm')}: score {np.round(self.score, 3).tolist()}, "
                f"width {np.round(self.width, 3).tolist()}, {len(self.rejected)} rejected)")


def _regions(reply: dict, arrays: dict) -> list:
    out = []
    for i, row in enumerate(reply.get("regions") or []):
        mask = arrays[f"mask{i}"]
        box = row.get("box")
        if box is None:
            v, u = np.nonzero(mask)
            box = [int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1] if len(u) else [0, 0, 0, 0]
        out.append(Region(mask, row["score"], np.asarray(box, int), arrays.get(f"points{i}"), row))
    return out


def _frame_arrays(f, prefix: str = "", rgb: bool = True) -> dict:
    out = {f"{prefix}K": np.asarray(f.K, dtype=np.float64)}
    if rgb:
        out[f"{prefix}rgb"] = np.asarray(f.rgb, dtype=np.uint8)
    if getattr(f, "depth", None) is not None:
        out[f"{prefix}depth"] = np.asarray(f.depth, dtype=np.float32)
    if getattr(f, "T", None) is not None:
        out[f"{prefix}T"] = np.asarray(f.T, dtype=np.float64)
    return out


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
        """What the vision process runs: ORA's pin, the services and their identity, the workspace."""
        return self.request("hello")[0]

    def ground(self, frame, text: str, k: int = 3) -> list:
        """SAM3's regions for a description (1-120 characters), best first, at most k (1-3) (docs/VISION.md)."""
        return _regions(*self.request("ground", {"text": text, "k": k}, _frame_arrays(frame)))

    def segment(self, frame, points_uv, k: int = 3) -> list:
        """SAM3's masks for 1-8 independent [u, v] pixel points, at most k (1-3) per point, merged and ordered as
        ORA's selection does (docs/VISION.md)."""
        points = [[int(u), int(v)] for u, v in points_uv]
        return _regions(*self.request("segment", {"points_uv": points, "k": k}, _frame_arrays(frame)))

    def grasps(self, frame, mask, arm: str, scene=(), k: int = 3, seed: int | None = None,
               hover_offset_m: float = 0.04) -> Grasps:
        """Contact-GraspNet's grasps of the target `mask` (H x W bool on `frame`) for `arm`, at most k (1-32), best
        first. scene: up to 4 other frames whose depth joins the scene the model sees. seed: another sample of the
        model. hover_offset_m: the pregrasp's distance behind the contact, 0.005-0.10 (docs/VISION.md)."""
        arrays = _frame_arrays(frame, rgb=False)
        arrays["mask"] = np.asarray(mask, dtype=bool)
        scene = list(scene.values()) if isinstance(scene, dict) else list(scene)
        for i, f in enumerate(scene):
            arrays.update(_frame_arrays(f, f"scene{i}.", rgb=False))
        params = {"arm": arm, "k": k, "scene": len(scene), "seed": None if seed is None else int(seed),
                  "hover_offset_m": hover_offset_m}
        return Grasps(*self.request("grasps", params, arrays))

    def close(self) -> None:
        """Close this thread's connection (each thread's closes when the thread ends)."""
        self._drop()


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


def ground(frame, text: str, k: int = 3) -> list:
    """Vision.ground on the default client ($VISION_ADDR)."""
    return _default().ground(frame, text, k)


def segment(frame, points_uv, k: int = 3) -> list:
    """Vision.segment on the default client ($VISION_ADDR)."""
    return _default().segment(frame, points_uv, k)


def grasps(frame, mask, arm: str, scene=(), k: int = 3, seed: int | None = None, hover_offset_m: float = 0.04) -> Grasps:
    """Vision.grasps on the default client ($VISION_ADDR)."""
    return _default().grasps(frame, mask, arm, scene, k, seed, hover_offset_m)
