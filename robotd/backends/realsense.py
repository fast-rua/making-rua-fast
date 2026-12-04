"""Minimal RealSense capture for real cells (pyrealsense2): depth aligned to colour, intrinsics from the device.
Untested in this repo's CI (no hardware); the cell's own capture code is the reference.

Each camera has its own rs.align. One align shared by several cameras keeps state from the frames it has processed and
maps the next camera's depth wrongly: on the YAM cell (two D435i, two D405) the front D435i's depth landed ~109 px to
the right of its colour from the second grab on, which put the ball's bump beside the ball and shifted the arms."""
from __future__ import annotations

import numpy as np


def camera_sizes(spec: str | None) -> dict:
    """YAM_CAMERA_SIZE "front=1280x720,top=640x480": a camera's colour and depth size (default 640x480)."""
    out = {}
    for part in (spec or "").split(","):
        if part.strip():
            name, wh = part.split("=")
            w, h = wh.lower().split("x")
            out[name.strip()] = (int(w), int(h))
    return out


AGENT_SIZE = (640, 480)          # what every client but the recorder gets, whatever the camera streams


def agent_view(rgb, K, depth=None, size=AGENT_SIZE):
    """A frame streamed larger than size (e.g. 1280x720 colour for recording) as the camera's own size-mode shows it:
    the centre cropped to size's aspect, then scaled down; K follows. Depth (aligned to the colour) the same, nearest."""
    import cv2
    h, w = rgb.shape[:2]
    tw, th = size
    if (w, h) == (tw, th):
        return rgb, K, depth
    cw = min(w, int(round(h * tw / th)))
    ch = min(h, int(round(cw * th / tw)))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    sx, sy = tw / cw, th / ch
    out = cv2.resize(rgb[y0:y0 + ch, x0:x0 + cw], (tw, th), interpolation=cv2.INTER_AREA)
    K2 = np.array(K, float).copy()
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K2[0, 2] - x0) * sx
    K2[1, 2] = (K2[1, 2] - y0) * sy
    d = None if depth is None else cv2.resize(depth[y0:y0 + ch, x0:x0 + cw], (tw, th), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(out), K2, d


class RealSenseRig:
    def __init__(self, serials: dict, width=640, height=480, fps=30, sizes: dict | None = None):
        import os
        import pyrealsense2 as rs
        self.rs, self.pipes, self.aligns = rs, {}, {}
        sizes = camera_sizes(os.environ.get("YAM_CAMERA_SIZE")) if sizes is None else sizes
        for name, serial in serials.items():
            w, h = sizes.get(name, (width, height))
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)   # depth at its usual size
            pipe = rs.pipeline()
            profile = pipe.start(cfg)
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            self.pipes[name] = (pipe, scale)
            self.aligns[name] = rs.align(rs.stream.color)        # one per camera: never shared (see above)

    def _grab_one(self, name, depth, full=False):
        pipe, scale = self.pipes[name]
        frames = pipe.wait_for_frames()
        if depth:                                 # aligning depth to colour is the slow part: only when asked for
            frames = self.aligns[name].process(frames)
        color = frames.get_color_frame()
        intr = color.profile.as_video_stream_profile().intrinsics
        f = {"rgb": np.asanyarray(color.get_data()).copy(),
             "K": np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])}
        if depth:
            f["depth"] = (np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * scale)
        if not full:                              # a camera streamed larger for recording: as everyone else sees it
            f["rgb"], f["K"], d = agent_view(f["rgb"], f["K"], f.get("depth"))
            if depth:
                f["depth"] = d
        return f

    def grab(self, names, depth=True, parallel=False, full=False) -> dict:
        """parallel=True reads the cameras at the same time, one thread each (each has its own pipeline and align),
        instead of one after another, each waiting for its next frame."""
        names = list(names)
        if parallel and len(names) > 1:
            from concurrent.futures import ThreadPoolExecutor
            if getattr(self, "_pool", None) is None:
                self._pool = ThreadPoolExecutor(max_workers=len(self.pipes))
            futs = {n: self._pool.submit(self._grab_one, n, depth, full) for n in names}
            return {n: futs[n].result() for n in names}
        return {name: self._grab_one(name, depth, full) for name in names}

    def close(self):
        for pipe, _ in self.pipes.values():
            try:
                pipe.stop()
            except Exception:
                pass
