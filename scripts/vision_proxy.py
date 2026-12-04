"""The vision proxy: ORA's perception services and their leaf computations for the agent's `vision` client, on the
trusted side of the sandbox.

scripts/agent_run_real.py starts it with --vision, outside the sandbox, under ORA's interpreter ($ORA_PYTHON: the
robot venv has no httpx):

    $ORA_PYTHON scripts/vision_proxy.py --socket TMP/sock/vision.sock --root RUN/vision --report REPORT.json

Each request carries its frames; the answer is numpy. Nothing is kept between requests: no observation, no session,
no target store. What runs is ORA's own code, called as plain functions (`OraVision`):

- the service clients, configured as ORA's host configures them: `Sam3ApiSegmenter` and `ContactGraspNetApiProposer`
  (ora/agent/model_services/clients.py, ora/agent/toolkit/host/grasp/contact_graspnet_client.py) with the binding
  ORA's `ora play --env yam` takes from the readiness report (`operator.binding`, `binding.service_client_arguments`),
  each service's readiness checked as ORA's launch preflight checks it (`require_ready`);
- ground: the client's text grounding, then each mask measured by ORA's `lib/perception/measurement.py` (vision_ground's
  mask summary and localization);
- segment: the client's independent point queries, ORA's `lib/perception/selection` normalization and IoU merge
  (`_normalize`, `_deduplicate`) and select_masks's per-point, rank-major order (restated without its delivery caps of
  12 masks and 5 previews, which are its tool surface's, not the service's), each kept mask measured as ground's;
- grasps: the target's camera points and the fused scene (`ora.contracts.rgbd_fusion.fuse_sources`), the proposer's
  request, ORA's admission and order (`lib/grasp/learned.learned`) and ORA's compilation to the YAM TCP
  (`lib/grasp/frames.compile_grasp_candidate` with `YAM_TCP_COMPILER_IDENTITIES`), as grasp_plan's query does.

ORA's typed tool layer (tool declarations, the host's dispatch, the data interface, published observations) is not
used. Where its logic sits inside it, the few lines are restated here with their ORA source named (`target_cloud`,
`admit_scene`). This repository adds only:

- the world: ORA's world and this station's share the origin between the arm bases and the axes; only the table
  differs (ORA's top 93 mm under the bases, this station's on them). The frames come with their own T (this station's
  world), so every point and pose is in it. Only ORA's YAM action box (`yam_station_tabletop_v1`), which crops the
  scene and admits grasps, is moved: its floor, 7 mm under ORA's table, stays 7 mm under this table (`workspace`);
- the TCP: ORA compiles to its public YAM TCP (local x the closing line); the robot client's TCP is the station
  model's site (local y the closing line). `site_pose` turns one into the other with ORA's own TCP_AXES_IN_SITE.

Each service is reached by one request at a time: a lock per service (SAM3 for ground and segment, Contact-GraspNet
for grasps), so a ground does not wait behind a grasps; hello takes none. Every message is logged to ROOT/calls.jsonl: what was asked, digests of its arrays and of the answer, how
long it took and the service's own latency. The server is the standard library and numpy; ORA is imported only by
OraVision.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import signal
import socket
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vision import _wire                                  # noqa: E402

BINDING_LABEL = "ora_async_pi_vision"                     # the binding's tool_surface field: who holds the clients
ORA_TABLE_TOP_Z_M = -0.093                                # sim_cell.DEFAULT_WORLD["table"]["top_z_m"] (checked)
HOVER_OFFSET_M = 0.04                                     # host/grasp/compiler_registry._grasp_hover_offset_m, grasp_plan
GRASP_VOXEL_M, GRASP_MAX_DEPTH_M = 0.005, 2.5             # lib/grasp/scene.py GRASP_FUSION_*
MIN_CAMERA_POINTS = 16                                    # lib/grasp/scene.py GRASP_BACKEND_MINIMUM_CAMERA_POINTS
MAX_SCENE_FRAMES = 4
MAX_PER_POINT = 3                                         # SAM3's multimask answer per point (resident.infer_batch)
HOVER_RANGE_M = (0.005, 0.10)                             # lib/grasp/frames.py: the compiled approach's bounds for the
                                                          #   YAM TCP (maximum_approach_m 0.10)
SERVICE_OF = {"ground": "sam3", "segment": "sam3", "grasps": "contact_graspnet"}
IDLE_S = 300.0                                            # a connection idle this long between requests is closed
MESSAGE_S = 30.0                                          # a request begun, or an answer sent, must move within this


def sha256(b) -> str:
    return hashlib.sha256(b).hexdigest()


def array_digests(arrays: dict) -> dict:
    return {k: {"dtype": v.dtype.name, "shape": list(v.shape), "sha256": sha256(np.ascontiguousarray(v).tobytes())}
            for k, v in arrays.items()}


def workspace(bounds: dict, table_top_z: float, ora_table_top_z: float = ORA_TABLE_TOP_Z_M) -> dict:
    """ORA's YAM action box in this station's world: the floor keeps its height over the table, the rest stays.

    The box is ORA's yam_station_tabletop_v1. Its x, y and top are the arms' own envelope, ORA's
    controllers/yam_station.WORKSPACE_X_M, WORKSPACE_Y_M and WORKSPACE_Z_MAX_M ("in yam_station_world. The table height
    is a per-cell calibration value"): fixed to the arm bases, which both worlds share, so they stay. Only the floor,
    7 mm under ORA's table, is the table's, and moves with it. So above this table the box is 93 mm lower than above
    ORA's: the arms reach 93 mm less high over a table 93 mm higher on them."""
    out = {k: [float(a), float(b)] for k, (a, b) in bounds.items()}
    out["z"][0] = round(out["z"][0] - ora_table_top_z + table_top_z, 6)
    return out


def site_pose(position_m, orientation_xyzw, axes_in_site, quaternion_matrix) -> np.ndarray:
    """A pose of ORA's public YAM TCP as a 4x4 of the station model's TCP site, the point r.move(T, ee=...) puts at T:
    public = site * Rz(+90 deg), so site = public * A, A the public axes in the site frame as rows (ORA's
    controllers/yam_station.TCP_AXES_IN_SITE). The same point."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(quaternion_matrix(orientation_xyzw), float) @ np.asarray(axes_in_site, float)
    T[:3, 3] = np.asarray(position_m, float)
    return T


class Refused(Exception):
    """A request answered with an error record (code, message, ...)."""

    def __init__(self, code: str, message: str, **fields):
        super().__init__(message)
        self.error = {"code": code, "message": message, **fields}


def _calibration(K, T) -> dict:
    """ORA's calibration record of a camera (OpenCV): intrinsic, world -> camera extrinsic and its inverse."""
    T = np.asarray(T, float)
    return {"intrinsic_cv": np.asarray(K, float).tolist(), "extrinsic_cv": np.linalg.inv(T).tolist(),
            "cam2world_cv": T.tolist()}


class OraVision:
    """ORA's service clients and leaf computations (module docstring). report: ORA's readiness report, bound as
    `ora play --env yam` binds it. Without one ORA's clients are unbound, at ORA_SEGMENTATION_URL and ORA_GRASP_URL
    (ORA's own override variables; tests point them at stand-in services). clients: objects in their place."""

    def __init__(self, report: str | None = None, table_top_z: float = 0.0, clients: dict | None = None):
        from tasks import ora_pin
        self.pin = ora_pin.load()
        import ora
        if not os.path.realpath(ora.__file__).startswith(os.path.realpath(self.pin) + os.sep):
            raise RuntimeError(f"ora resolves to {ora.__file__}, not the pinned checkout {self.pin}")
        from ora.agent.model_services import operator
        from ora.agent.model_services.binding import service_client_arguments
        from ora.agent.model_services.clients import Sam3ApiSegmenter
        from ora.agent.toolkit.host.grasp.compiler_registry import YAM_TCP_COMPILER_IDENTITIES
        from ora.agent.toolkit.host.grasp.contact_graspnet_client import ContactGraspNetApiProposer
        from ora.environment.backends.yam import sim_cell
        from ora.environment.controllers import yam_station
        from ora.environment.workspace_profiles import YAM_STATION_TABLETOP_V1, resolve_workspace_profile
        if sim_cell.DEFAULT_WORLD["table"]["top_z_m"] != ORA_TABLE_TOP_Z_M:
            raise RuntimeError("ORA's YAM table top moved: check ORA_TABLE_TOP_Z_M")
        ora_box = resolve_workspace_profile(YAM_STATION_TABLETOP_V1)["bounds_m"]
        if (tuple(ora_box["x"]), tuple(ora_box["y"]), ora_box["z"][1]) != (
                tuple(yam_station.WORKSPACE_X_M), tuple(yam_station.WORKSPACE_Y_M), yam_station.WORKSPACE_Z_MAX_M):
            raise RuntimeError("ORA's YAM action box is no longer the arms' envelope: check workspace()")
        self.table_top_z = float(table_top_z)
        self.bounds = workspace(ora_box, self.table_top_z)
        self.axes_in_site = yam_station.TCP_AXES_IN_SITE
        self.compilers = YAM_TCP_COMPILER_IDENTITIES
        self.report = None if report is None else os.path.abspath(report)
        self.binding = None
        if clients is not None:
            self.segmenter, self.proposer = clients["segmentation"], clients["grasp_proposals"]
        else:
            services = {}
            if self.report is not None:
                from pathlib import Path
                self.binding = operator.binding(Path(self.report), BINDING_LABEL, list(operator.NAMES))
                services = self.binding["services"]
            # as ORA's host builds them (toolkit/host/runtime/core.py), hover offset as for grasp_plan
            self.segmenter = Sam3ApiSegmenter(**service_client_arguments(
                services.get("segmentation"), "ORA_SEGMENTATION_URL", "http://127.0.0.1:8114"))
            self.proposer = ContactGraspNetApiProposer(**service_client_arguments(
                services.get("grasp_proposals"), "ORA_GRASP_URL", "http://127.0.0.1:8115"),
                hover_offset_m=HOVER_OFFSET_M)
        # each service's readiness and identity, as ORA's launch preflight checks a bound service
        self.readiness = {"segmentation": self.segmenter.require_ready(),
                          "grasp_proposals": self.proposer.require_ready()}

    def describe(self) -> dict:
        def health(h):
            return {k: h.get(k) for k in ("instance_id", "pid", "adapter_sha256", "model", "replicas",
                                          "protocol_version") if k in h}
        return {"pin": self.pin, "functions": ["ground", "segment", "grasps"],
                "workspace_bounds_m": self.bounds, "table_top_z_m": self.table_top_z,
                "report": None if self.report is None else {"path": self.report,
                                                            "sha256": sha256(open(self.report, "rb").read())},
                "endpoints": {"segmentation": self.segmenter.endpoint, "grasp_proposals": self.proposer.endpoint},
                "bound": self.binding is not None,
                "services": {k: health(v) for k, v in self.readiness.items()}}

    # ------------------------------------------------------------------------------------------- the leaf steps
    @staticmethod
    def _service(call):
        from ora.agent.model_services.clients import ModelServiceError
        try:
            return call()
        except ModelServiceError as e:
            raise Refused(f"service_{e.failure}", str(e), service=e.service, status=e.status) from None
        except ValueError as e:
            raise Refused("invalid_arguments", str(e)) from None

    @staticmethod
    def _measure(mask, depth, calibration) -> dict:
        """vision_ground's and vision_segment's measurement of one mask (lib/perception/masks.py mask_summary and
        localize_mask, whose arithmetic is lib/perception/measurement.py)."""
        from ora.agent.toolkit.lib.perception import measurement
        if depth is None or calibration is None:
            return {"mask_summary": None, "localization": None}
        return {"mask_summary": measurement._mask_summary(mask, depth),
                "localization": measurement._mask_depth_localization(mask=mask, depth_m=depth, calibration=calibration,
                                                                     extended_frame=True)}

    @staticmethod
    def target_cloud(mask, depth, K, min_depth_m: float = 1e-6, max_depth_m: float = 2.5) -> np.ndarray:
        """The mask's visible pixels in camera metres, row-major: ORA's lib/geometry/metric.mask_to_cloud, restated
        without its typed camera value."""
        from ora.contracts import projection
        valid = np.asarray(mask, bool) & projection.in_range(depth, near_m=min_depth_m, max_depth_m=max_depth_m)
        rows, columns = np.nonzero(valid)
        return projection.pixels_to_camera(columns, rows, depth[rows, columns], np.asarray(K, float))

    def _world_points(self, mask, depth, K, T):
        if depth is None or T is None:
            return None
        from ora.contracts import projection
        return projection.transform_points(self.target_cloud(mask, depth, K), np.asarray(T, float))

    def ground(self, rgb, depth, K, T, text: str, k: int):
        candidates, meta = self._service(lambda: self.segmenter.ground(rgb_u8=rgb, text=text, max_candidates=k))
        calibration = None if T is None else _calibration(K, T)
        depth64 = None if depth is None else np.asarray(depth, np.float64)       # vision_ground measures at float64
        rows, arrays = [], {}
        for i, c in enumerate(candidates[:k]):
            mask = np.asarray(c["mask"], bool)
            rows.append({"rank": int(c["rank"]), "source_index": int(c["source_index"]),
                         "score": float(c["backend_score"]), "box": [int(v) for v in c["bbox_xyxy"]],
                         **self._measure(mask, depth64, calibration)})
            arrays[f"mask{i}"] = mask
            pts = self._world_points(mask, depth64, K, T)
            if pts is not None:
                arrays[f"points{i}"] = pts
        return {"regions": rows, "meta": _meta(meta)}, arrays

    @staticmethod
    def select(raw: list, points_uv: list, shape: tuple, k: int) -> tuple:
        """The masks kept for independent points: each mask cut to its point's 8-connected component and masks of
        different points with IoU >= 0.9 merged (ORA's selection._normalize and _deduplicate), each point's best k of
        them, then admitted rank-major (every point's first, then every point's second, best score first within a
        rank): lib/perception/selection.select_masks's order, restated without its delivery caps (12 masks, 5
        previews), which are its tool surface's, not the service's. (kept masks, the record of each point)."""
        from ora.agent.toolkit.interface.modalities.frames import Frame
        from ora.agent.toolkit.lib.perception.selection import _deduplicate, _normalize
        normalized, rejected = _normalize(raw, points_uv=points_uv, shape=shape, frame=Frame.pixel("frame"))
        distinct = _deduplicate(normalized)
        owned = [[m for m in distinct if any(s["query_index"] == q for s in m.sources)] for q in range(len(points_uv))]
        kept = [masks[:k] for masks in owned]
        order, seen = [], set()
        for rank in range(k):
            tier = sorted(((masks[rank], q) for q, masks in enumerate(kept) if len(masks) > rank),
                          key=lambda pair: (-pair[0].backend_score, pair[1]))
            for item, _ in tier:
                if id(item) not in seen:
                    seen.add(id(item))
                    order.append(item)
        index = {id(item): i for i, item in enumerate(order)}
        queries = [{"query_index": q, "point_uv": points_uv[q], "regions": [index[id(m)] for m in kept[q]],
                    "omitted_over_k": max(0, len(owned[q]) - k)} for q in range(len(points_uv))]
        return order, {"queries": queries, "rejected_candidates": rejected, "raw_candidate_count": len(raw),
                       "usable_candidate_count": len(normalized), "distinct_candidate_count": len(distinct)}

    def segment(self, rgb, depth, K, T, points_uv: list, k: int):
        if depth is None:
            raise Refused("invalid_arguments", "segment needs the frame's depth (ORA's point segmentation takes RGB-D)")
        if type(k) is not int or not 1 <= k <= MAX_PER_POINT:
            raise Refused("invalid_arguments", f"k must be an integer in 1..{MAX_PER_POINT}: SAM3 answers at most "
                                               f"{MAX_PER_POINT} masks per point", field="k")
        raw, meta = self._service(lambda: self.segmenter.segment_points(rgb_u8=rgb, depth_m=depth,
                                                                        points_uv=points_uv))
        try:
            selected, selection = self.select(raw, points_uv, depth.shape, k)
        except ValueError as e:
            raise Refused("invalid_arguments", str(e)) from None
        calibration = None if T is None else _calibration(K, T)
        rows, arrays = [], {}
        for i, item in enumerate(selected):
            mask = np.asarray(item.mask, bool)
            rows.append({"point_uv": list(item.point_uv), "query_index": item.query_index,
                         "score": float(item.backend_score), "sources": [dict(s) for s in item.sources],
                         "normalization": dict(item.normalization), **self._measure(mask, depth, calibration)})
            arrays[f"mask{i}"] = mask
            pts = self._world_points(mask, np.asarray(depth, np.float64), K, T)
            if pts is not None:
                arrays[f"points{i}"] = pts
        return {"regions": rows, "selection": selection, "meta": _meta(meta)}, arrays

    def admit_scene(self, frames: list) -> tuple:
        """grasp_plan's scene: every camera whose depth places at least 16 points in the workspace, the target's
        first (it wins voxel ties), fused at 5 mm (lib/grasp/scene.py _admit_backend_scene_cameras, restated on
        in-memory frames). frames: [(name, depth, K, T)], the target's first. (fused world points, admitted, excluded)."""
        from ora.contracts.rgbd_fusion import fuse_sources
        by_name = {name: (depth, K, T) for name, depth, K, T in frames}

        def load(name):
            depth, K, T = by_name[name]
            depth = np.asarray(depth, np.float64)
            cal = _calibration(K, T)
            return np.zeros((*depth.shape, 3), np.uint8), depth, cal, {}

        def fuse(names):
            return fuse_sources(load, workspace_bounds_m=self.bounds, camera_names=tuple(names),
                                voxel_size_m=GRASP_VOXEL_M, max_depth_m=GRASP_MAX_DEPTH_M)
        admitted, excluded = [], []
        for i, (name, *_rest) in enumerate(frames):
            reason = None
            if len(frames) > 1:
                try:
                    if fuse([name])["sources"][0]["workspace_points"] < MIN_CAMERA_POINTS:
                        reason = "insufficient_workspace_depth_points"
                except (ValueError, TypeError, KeyError):
                    reason = "rgbd_depth_unusable"
            if reason is None:
                admitted.append(name)
            elif i == 0:
                raise Refused("grasp_proposal_failed", f"grasp backend input requires the target's frame: {reason}")
            else:
                excluded.append({"camera": name, "reason": reason})
        try:
            return fuse(admitted)["xyz_world_m"], admitted, excluded
        except ValueError as e:
            raise Refused("grasp_proposal_failed", f"grasp scene: {e}") from None

    def grasps(self, depth, K, T, mask, arm: str, scene: list, k: int, seed, hover_offset_m: float = HOVER_OFFSET_M):
        from ora.contracts import projection
        from ora.agent.toolkit.lib.geometry.pose_math import quaternion_matrix
        from ora.agent.toolkit.lib.grasp.frames import compile_grasp_candidate
        from ora.agent.toolkit.lib.grasp.learned import learned
        if type(k) is not int or not 1 <= k <= 32:
            raise Refused("invalid_arguments", "k must be an integer in 1..32 (Contact-GraspNet's pool)", field="k")
        if arm not in self.compilers:
            raise Refused("invalid_arguments", f"arm must be one of {sorted(self.compilers)}", field="arm")
        if (type(hover_offset_m) not in (int, float) or not
                HOVER_RANGE_M[0] <= hover_offset_m <= HOVER_RANGE_M[1]):
            raise Refused("invalid_arguments", f"hover_offset_m must be a number in {HOVER_RANGE_M[0]}.."
                                               f"{HOVER_RANGE_M[1]} m (ORA's bounds on the YAM TCP's approach)",
                          field="hover_offset_m")
        if depth is None or T is None:
            raise Refused("invalid_arguments", "grasps needs the frame's depth and pose (T)")
        mask = np.asarray(mask, bool)
        if mask.shape != depth.shape:
            raise Refused("invalid_arguments", f"mask {mask.shape} is not the frame's image {depth.shape}")
        depth64 = np.asarray(depth, np.float64)                              # query.py: the float64 back-projection
        target = self.target_cloud(mask, depth64, K)
        if len(target) < 16:
            raise Refused("grasp_proposal_failed", "segmented target has too few valid depth pixels",
                          field="mask", retry_requires_changed_arguments=True)
        world, admitted, excluded = self.admit_scene([("target", depth64, K, T)] + list(scene))
        scene_camera = projection.transform_points(world, projection.invert_rigid(np.asarray(T, float)))
        ref = "mask-" + sha256(np.packbits(mask).tobytes())[:24]
        _, meta = self._service(lambda: self.proposer.propose(
            scene_points_camera_m=scene_camera, target_points_camera_m=target, camera_to_world=np.asarray(T, float),
            target_ref=ref, workspace_bounds_m=self.bounds, max_candidates=k, seed=seed))
        out = meta["_canonical_backend_output"]
        arr = lambda a: SimpleNamespace(numpy=lambda: np.asarray(a))        # noqa: E731 -- what learned() reads
        metadata = {key: v for key, v in meta.items() if key != "_canonical_backend_output"}
        metadata["service_identity"] = metadata.pop("_service_identity", None)
        pool = SimpleNamespace(poses_m=arr(out["poses_camera"]), scores=arr(out["scores"]),
                               openings_m=arr(out["openings_m"]), metadata=SimpleNamespace(json=lambda: dict(metadata)))
        backend = {"id": self.proposer.backend_id, "version": self.proposer.backend_version,   # learned() reads
                   "configuration": {**self.proposer.configuration(), "hover_offset_m": float(hover_offset_m)}}
        compiler = self.compilers[arm]
        rows, diagnostics = learned(pool, camera_to_world=np.asarray(T, float), target_ref=ref,
                                    workspace_bounds_m=self.bounds, maximum=k, backend=backend, compiler=compiler)
        compiled, rejected = [], []
        for row in rows:                                                     # proposals.py: compile, keep the rest
            try:
                compiled.append(compile_grasp_candidate(row, compiler_identity=compiler, public_contact_pose=True))
            except (KeyError, TypeError, ValueError) as e:
                rejected.append({"candidate_id": row.get("candidate_id"), "reason": str(e)})
        for rank, c in enumerate(compiled):
            c["rank"] = rank
        site = {name: np.asarray([site_pose(c[key]["position_m"], c[key]["orientation_xyzw"], self.axes_in_site,
                                            quaternion_matrix) for c in compiled], float).reshape(-1, 4, 4)
                for key, name in (("contact_pose", "T"), ("pregrasp_pose", "pre"))}
        diagnostics.pop("_service_identity", None)
        diagnostics["compiler_rejected"] = rejected
        arrays = {"T": site["T"], "pre": site["pre"], "poses_camera": np.asarray(out["poses_camera"], float),
                  "pool_scores": np.asarray(out["scores"], float), "openings_m": np.asarray(out["openings_m"], float),
                  "contacts_camera": np.asarray(out["contact_points_camera"], float)}
        return {"candidates": compiled, "diagnostics": _plain(diagnostics), "arm": arm, "compiler": compiler["id"],
                "scene": {"admitted": admitted, "excluded": excluded, "points": int(len(world)),
                          "target_points": int(len(target))},
                "workspace_bounds_m": self.bounds}, arrays


def _meta(meta: dict) -> dict:
    """A client call's metadata, less the service's private identity record."""
    return _plain({k: v for k, v in dict(meta).items() if not k.startswith("_")})


def _plain(value):
    return json.loads(json.dumps(value, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ------------------------------------------------------------------------------------------------ the server
def _frame(arrays: dict, prefix: str, need_rgb: bool = True):
    rgb = arrays.get(f"{prefix}rgb")
    if need_rgb and rgb is None or f"{prefix}K" not in arrays:
        raise Refused("invalid_arguments", f"{prefix or 'the frame'}: needs rgb and K")
    depth = arrays.get(f"{prefix}depth")
    if depth is not None:                                # as ORA's YAM session publishes depth: no reading is 0
        depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
    return rgb, depth, arrays[f"{prefix}K"], arrays.get(f"{prefix}T")


class Proxy:
    """The socket the sandbox's client reaches: one thread per connection, one request at a time per service, every
    message logged (module docstring). vision: OraVision, or anything with its describe/ground/segment/grasps."""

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
                    reply = {"ok": True, **self.vision.describe()}
                elif op == "ground":
                    rgb, depth, K, T = _frame(arrays, "")
                    result, out = self.vision.ground(rgb, depth, K, T, params.get("text"), params.get("k", 3))
                    reply = {"ok": True, **result}
                elif op == "segment":
                    rgb, depth, K, T = _frame(arrays, "")
                    result, out = self.vision.segment(rgb, depth, K, T, params.get("points_uv"), params.get("k", 3))
                    reply = {"ok": True, **result}
                elif op == "grasps":
                    _, depth, K, T = _frame(arrays, "", need_rgb=False)
                    if "mask" not in arrays:
                        raise Refused("invalid_arguments", "grasps needs the target's mask")
                    count = params.get("scene", 0)
                    if type(count) is not int or not 0 <= count <= MAX_SCENE_FRAMES:
                        raise Refused("invalid_arguments", f"scene: the number of scene frames, an integer in "
                                                           f"0..{MAX_SCENE_FRAMES}; got {count!r}", field="scene")
                    scene = []
                    for i in range(count):
                        _, d, k_, t_ = _frame(arrays, f"scene{i}.", need_rgb=False)
                        if d is None or t_ is None:
                            raise Refused("invalid_arguments", f"scene frame {i}: needs depth and T")
                        scene.append((f"scene{i}", d, k_, t_))
                    result, out = self.vision.grasps(depth, K, T, arrays["mask"], params.get("arm"), scene,
                                                     params.get("k", 3), params.get("seed"),
                                                     params.get("hover_offset_m", HOVER_OFFSET_M))
                    reply = {"ok": True, **result}
                else:
                    raise Refused("unknown_op", f"unknown op {op!r}: hello, ground, segment or grasps")
        except Refused as e:
            reply, out = {"ok": False, "error": e.error}, {}
        except Exception as e:                                   # noqa: BLE001 -- answered, logged, not fatal
            traceback.print_exc()
            reply, out = {"ok": False, "error": {"code": "proxy_error", "message": f"{type(e).__name__}: {e}"}}, {}
        reply["id"] = header.get("id")
        meta = reply.get("meta") or (reply.get("diagnostics") if op == "grasps" else None) or {}
        entry.update(ok=reply["ok"], dur_ms=round((time.time() - t0) * 1000, 2),
                     service={k: meta.get(k) for k in ("request_id", "latency_ms") if k in meta} or None,
                     returned=len(reply.get("regions") or reply.get("candidates") or []),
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
    ap.add_argument("--report", help="ORA's perception readiness report (`ora services qualify`); without one, ORA's "
                                     "clients reach ORA_SEGMENTATION_URL and ORA_GRASP_URL unbound (tests)")
    ap.add_argument("--table-top-z", type=float, default=0.0, help="this station's table top in its world (m)")
    ap.add_argument("--ready-file", help="written (JSON) once the services answered and the socket listens")
    a = ap.parse_args(argv)
    parent = os.getppid()
    os.makedirs(a.root, exist_ok=True)
    vision = OraVision(report=a.report, table_top_z=a.table_top_z)
    proxy = Proxy(vision, os.path.join(a.root, "calls.jsonl"))
    proxy.serve(a.socket)
    if a.ready_file:
        tmp = a.ready_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"ready": True, "pid": os.getpid(), "socket": a.socket, "python": sys.version.split()[0],
                       **vision.describe()}, f, indent=1, default=str)
        os.replace(tmp, a.ready_file)
    print(f"vision proxy: {a.socket} (ORA {vision.pin})", flush=True)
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
