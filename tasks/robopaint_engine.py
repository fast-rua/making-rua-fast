"""RoboPaint virtual brush engines (calligraphy, broad nib, pointed pen, libmypaint), ported for MuJoCo YAM.

Ported from Embodied First Exam (github.com/mll-lab-nu/embodied-first-exam @ 3407d5f7, MIT License,
embodied_first_exam/benchmarks/robopaint/rcb_brush.py), decoupled from ManiSkill/SAPIEN so any physics backend
can feed 100 Hz brush-tip poses (pos_world_m, R_world_tip) and read back live sheet RGB/alpha rasters.

Media (instance["medium"]):
  calligraphy : dynamic virtual brush of Wang et al. (IROS 2020, arXiv 1911.08002)
  broad_nib   : rigid chisel steel nib along the tool's y axis
  pointed_pen : flexible split steel nib whose tines spread along the tool's y axis with press depth
  mypaint     : acrylic / oil painting via deterministic libmypaint 1.6.1 (ISC) + rcb_mypaint C shim
"""
from __future__ import annotations

import colorsys
import copy
import ctypes
import hashlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SIM_HZ = 100
PAPER_SIDE_M = math.sqrt(0.254 * 0.2032)
SHEET_PX = 1024
TOL_MM = 1.0
PAPER_RGB = (0.972, 0.957, 0.925)
INK_RGB = (0.075, 0.072, 0.080)
DRY_TUFT_RGB = (0.86, 0.80, 0.68)


def sha16(*chunks: bytes) -> str:
    h = hashlib.sha1()
    for c in chunks:
        h.update(c)
    return h.hexdigest()[:16]


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def translate_instance(inst: dict[str, Any], dx: float, dy: float, dz: float = 0.0) -> dict[str, Any]:
    """Rigidly translate an upstream RoboPaint instance's sheets and wells by (dx, dy, dz) in world metres.

    Preserves all sheet dimensions, pixel sizes (px_m), well radii, brush parameters, target rules and truth data
    verbatim so all brush physics and grading thresholds remain identical to upstream RoboPaint.
    """
    out = copy.deepcopy(inst)
    for sh in out.get("sheets", []):
        cx, cy = sh["center_xy"]
        sh["center_xy"] = [round(float(cx) + dx, 6), round(float(cy) + dy, 6)]
        sh["z"] = round(float(sh["z"]) + dz, 6)
    wells = out.get("wells")
    if wells:
        px, py = wells["plate_center_xy"]
        wells["plate_center_xy"] = [round(float(px) + dx, 6), round(float(py) + dy, 6)]
        wells["plate_top_z"] = round(float(wells["plate_top_z"]) + dz, 6)
        wells["surface_z"] = round(float(wells["surface_z"]) + dz, 6)
        for w in wells.get("wells", []):
            wx, wy = w["center_xy"]
            w["center_xy"] = [round(float(wx) + dx, 6), round(float(wy) + dy, 6)]
    return out


class Sheet:
    """A rectangular paper sheet lying flat on the board.

    Raster: rows along -x (row 0 = far edge, +x), columns along -y (col 0 = left edge seen from base, +y);
    pixel centres at integer (col u, row v). Paper mm: X to robot's right (col direction), Y towards robot
    (row direction), origin at the far-left corner.
    """

    def __init__(self, name: str, center, rows: int, cols: int, px_m: float, z: float = 0.02):
        self.name = name
        self.center = (float(center[0]), float(center[1]))
        self.rows, self.cols, self.px_m, self.z = int(rows), int(cols), float(px_m), float(z)
        self.size_x, self.size_y = self.rows * self.px_m, self.cols * self.px_m
        self.x_far = self.center[0] + self.size_x / 2.0
        self.y_left = self.center[1] + self.size_y / 2.0

    def world_to_px(self, x, y):
        return (
            (self.y_left - np.asarray(y, np.float64)) / self.px_m - 0.5,
            (self.x_far - np.asarray(x, np.float64)) / self.px_m - 0.5,
        )

    def px_to_world(self, u, v):
        return (
            self.x_far - (np.asarray(v, np.float64) + 0.5) * self.px_m,
            self.y_left - (np.asarray(u, np.float64) + 0.5) * self.px_m,
        )

    def mm_to_world(self, X, Y):
        return (
            self.x_far - np.asarray(Y, np.float64) / 1000.0,
            self.y_left - np.asarray(X, np.float64) / 1000.0,
        )

    def world_to_mm(self, x, y):
        return (
            (self.y_left - np.asarray(y, np.float64)) * 1000.0,
            (self.x_far - np.asarray(x, np.float64)) * 1000.0,
        )

    def mm_to_px(self, X, Y):
        return (
            np.asarray(X, np.float64) / 1000.0 / self.px_m - 0.5,
            np.asarray(Y, np.float64) / 1000.0 / self.px_m - 0.5,
        )

    def inside(self, x: float, y: float) -> bool:
        return abs(x - self.center[0]) <= self.size_x / 2.0 and abs(y - self.center[1]) <= self.size_y / 2.0

    def facts(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "center_xy": list(self.center),
            "surface_z": self.z,
            "size_m": [round(self.size_x, 6), round(self.size_y, 6)],
            "raster_px": [self.rows, self.cols],
            "mm_per_px": round(self.px_m * 1000.0, 6),
        }


def sheets_from_inst(inst: dict[str, Any]) -> dict[str, Sheet]:
    return {
        s["name"]: Sheet(s["name"], s["center_xy"], s["rows"], s["cols"], s["px_m"], s["z"])
        for s in inst["sheets"]
    }


class Wells:
    def __init__(self, d: dict[str, Any]):
        self.d = d
        self.names = [w["name"] for w in d["wells"]]
        self.rgb = np.asarray([w["rgb"] for w in d["wells"]], np.float64)
        self.xy = np.asarray([w["center_xy"] for w in d["wells"]], np.float64)
        self.r = np.asarray([w["radius_m"] for w in d["wells"]], np.float64)
        self.surface_z = float(d["surface_z"])

    def well_at(self, x: float, y: float, z: float) -> int | None:
        if z >= self.surface_z:
            return None
        dd = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
        i = int(np.argmin(dd))
        return i if dd[i] < self.r[i] else None


class TargetPicture:
    """The target picture target.png (RGB uint8 covering the main sheet exactly)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self.rgb = np.asarray(Image.open(self.path).convert("RGB"), np.uint8)
        self.sha = sha16(self.rgb.tobytes())

    def image(self) -> np.ndarray:
        return self.rgb.copy()


class WangBrush:
    """Dynamic virtual brush of Wang et al. (IROS 2020, arXiv 1911.08002, Sec. IV-B)."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.wc = np.asarray(cfg["width_cm"], np.float64)
        self.dc = np.asarray(cfg["drag_cm"], np.float64)
        self.oc = np.asarray(cfg["offset_cm"], np.float64)
        self.zmax_m = float(cfg["z_max_cm"]) / 100.0
        self.kw = float(cfg["k_w"])
        self.kd = float(cfg["k_d"])
        self.eps = float(cfg["theta_eps_m"])
        self.eps_contact = float(cfg.get("theta_eps_contact_m", cfg["theta_eps_m"]))
        self.restore()

    def restore(self) -> None:
        self.w = 0.0
        self.d = 0.0
        self.o = 0.0
        self.theta: float | None = None
        self.root: tuple[float, float] | None = None

    def _cm(self, c: np.ndarray, z_m: float) -> float:
        return max(0.0, float(np.polyval(c, min(z_m, self.zmax_m) * 100.0)) / 100.0)

    def width_of(self, z_m: float) -> float:
        return self._cm(self.wc, z_m) if z_m > 0 else 0.0

    def drag_of(self, z_m: float) -> float:
        return self._cm(self.dc, z_m) if z_m > 0 else 0.0

    def offset_of(self, z_m: float) -> float:
        return self._cm(self.oc, z_m) if z_m > 0 else 0.0

    def step(self, x: float, y: float, z_m: float) -> None:
        W, D, O = self.width_of(z_m), self.drag_of(z_m), self.offset_of(z_m)
        self.w = self.kw * self.w + (1.0 - self.kw) * W
        self.d = self.kd * self.d + (1.0 - self.kd) * D
        if self.root is None:
            self.root = (x, y)
        vx, vy = x - self.root[0], y - self.root[1]
        L = math.hypot(vx, vy)
        o = min(O, L)
        if L > (self.eps_contact if z_m > 0 else self.eps):
            self.theta = math.atan2(vy, vx)
        if L > 0.0:
            k = o / L
            self.root = (x - vx * k, y - vy * k)
        self.o = o

    def state(self) -> dict[str, Any]:
        return {
            "w_m": self.w,
            "d_m": self.d,
            "o_m": self.o,
            "theta_rad": self.theta,
            "root_xy": list(self.root) if self.root else None,
        }


def _wang_footprint(sheet: Sheet, rx: float, ry: float, th: float, w: float, d: float):
    if w <= 1e-6:
        return None
    ex, ey = math.cos(th), math.sin(th)
    nx, ny = -ey, ex
    hw = w / 2.0
    xs = [rx + hw * nx, rx - hw * nx, rx - d * ex + hw * nx, rx - d * ex - hw * nx]
    ys = [ry + hw * ny, ry - hw * ny, ry - d * ey + hw * ny, ry - d * ey - hw * ny]
    us, vs = sheet.world_to_px(np.asarray(xs), np.asarray(ys))
    c0 = max(0, int(math.floor(us.min())) - 1)
    c1 = min(sheet.cols - 1, int(math.ceil(us.max())) + 1)
    r0 = max(0, int(math.floor(vs.min())) - 1)
    r1 = min(sheet.rows - 1, int(math.ceil(vs.max())) + 1)
    if c1 < c0 or r1 < r0:
        return None
    px = sheet.px_m
    X = sheet.x_far - (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * px
    Y = sheet.y_left - (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * px
    qx = X[:, None] - rx
    qy = Y[None, :] - ry
    s = -(qx * ex + qy * ey)
    t = qx * nx + qy * ny
    f_par = d * (1.0 - 4.0 * t * t / (w * w)) - s
    g = np.sqrt(1.0 + (8.0 * d * t / (w * w)) ** 2)
    sd = np.minimum(s, f_par / g)
    a = np.clip(sd / px + 0.5, 0.0, 1.0).astype(np.float32)
    return r0, c0, a


class CalligraphyPainter:
    """100 Hz tip samples -> WangBrush dynamics -> ink on the main and practice sheets."""

    def __init__(self, brush_cfg: dict[str, Any], sheets: dict[str, Sheet], wells: Wells):
        self.cfg, self.sheets, self.wells = brush_cfg, sheets, wells
        self.board_z = float(sheets["main"].z) if "main" in sheets else float(next(iter(sheets.values())).z)
        self.reset()

    def _new_brush(self):
        return WangBrush(self.cfg)

    def reset(self) -> None:
        self.brush = self._new_brush()
        self.ink = {n: np.zeros((s.rows, s.cols), np.float32) for n, s in self.sheets.items()}
        self.strokes: list[dict[str, Any]] = []
        self.cur: dict[str, Any] | None = None
        self.loaded = False
        self.in_well: int | None = None
        self.version = 0
        self.n_steps = 0
        self.stats = {
            "samples": 0,
            "contact_samples": 0,
            "max_press_m": 0.0,
            "max_tilt_deg_in_contact": 0.0,
            "max_speed_in_contact_mps": 0.0,
            "handle_contact_samples": 0,
            "n_dips": 0,
            "dry_strokes": 0,
        }
        self._prev_xy: tuple[float, float] | None = None

    def _sheet_at(self, x: float, y: float) -> Sheet | None:
        for s in self.sheets.values():
            if s.inside(x, y):
                return s
        return None

    def sample(self, p, R) -> None:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        st = self.stats
        st["samples"] += 1
        w = self.wells.well_at(x, y, z)
        if w is not None:
            if w != self.in_well:
                st["n_dips"] += 1
            self.loaded = True
            self.brush.restore()
            self.version += 1
        self.in_well = w
        sheet = self._sheet_at(x, y)
        zp = (sheet.z if sheet is not None else self.board_z) - z
        if w is not None or (
            sheet is None
            and self.wells.d["plate_center_xy"]
            and abs(x - self.wells.d["plate_center_xy"][0]) <= self.wells.d["plate_half_size"][0]
            and abs(y - self.wells.d["plate_center_xy"][1]) <= self.wells.d["plate_half_size"][1]
        ):
            zp = 0.0
        self.brush.step(x, y, zp)
        contact = sheet is not None and z < sheet.z
        if contact:
            st["contact_samples"] += 1
            st["max_press_m"] = max(st["max_press_m"], sheet.z - z)
            if sheet.z - z > float(self.cfg["bristle_m"]) - 0.0005:
                st["handle_contact_samples"] += 1
            axis = np.asarray(R, np.float64)[:, 2]
            st["max_tilt_deg_in_contact"] = max(
                st["max_tilt_deg_in_contact"],
                math.degrees(math.acos(max(-1.0, min(1.0, -float(axis[2]))))),
            )
            if self._prev_xy is not None:
                st["max_speed_in_contact_mps"] = max(
                    st["max_speed_in_contact_mps"],
                    math.hypot(x - self._prev_xy[0], y - self._prev_xy[1]) * SIM_HZ,
                )
            if self.cur is not None and self.cur["sheet"] != sheet.name:
                self._end_stroke()
            if self.cur is None:
                self._start_stroke(sheet)
            self._add(x, y, sheet.z - z)
        elif self.cur is not None:
            self._end_stroke()
        self._prev_xy = (x, y)
        self.n_steps += 1

    def _start_stroke(self, sheet: Sheet) -> None:
        if not self.loaded:
            self.stats["dry_strokes"] += 1
        self.cur = {
            "sheet": sheet.name,
            "inked": self.loaded,
            "start_sample": self.stats["samples"] - 1,
            "samples": [],
            "acc": np.zeros((sheet.rows, sheet.cols), np.float32) if self.loaded else None,
            "bbox": None,
            "last_fp": None,
        }
        self.version += 1

    def _add(self, x: float, y: float, zp: float) -> None:
        b = self.brush
        c = self.cur
        th = b.theta if b.theta is not None else 0.0
        c["samples"].append((x, y, zp, b.w, b.d, b.o, th, b.root[0], b.root[1]))
        if not c["inked"]:
            return
        fp = (b.root[0], b.root[1], th, b.w, b.d)
        prev = c["last_fp"]
        if prev is None:
            fps = [fp]
        else:
            dth = (fp[2] - prev[2] + math.pi) % (2 * math.pi) - math.pi
            n = max(
                1,
                int(
                    math.ceil(
                        max(
                            math.hypot(fp[0] - prev[0], fp[1] - prev[1]) / float(self.cfg["substep_m"]),
                            abs(math.degrees(dth)) / float(self.cfg["substep_deg"]),
                        )
                    )
                ),
            )
            fps = [
                (
                    prev[0] + (fp[0] - prev[0]) * k / n,
                    prev[1] + (fp[1] - prev[1]) * k / n,
                    prev[2] + dth * k / n,
                    prev[3] + (fp[3] - prev[3]) * k / n,
                    prev[4] + (fp[4] - prev[4]) * k / n,
                )
                for k in range(1, n + 1)
            ]
        c["last_fp"] = fp
        sheet = self.sheets[c["sheet"]]
        for f in fps:
            r = _wang_footprint(sheet, *f)
            if r is None:
                continue
            r0, c0, a = r
            sl = (slice(r0, r0 + a.shape[0]), slice(c0, c0 + a.shape[1]))
            np.maximum(c["acc"][sl], a, out=c["acc"][sl])
            bb = (r0, r0 + a.shape[0], c0, c0 + a.shape[1])
            c["bbox"] = (
                bb
                if c["bbox"] is None
                else (
                    min(c["bbox"][0], bb[0]),
                    max(c["bbox"][1], bb[1]),
                    min(c["bbox"][2], bb[2]),
                    max(c["bbox"][3], bb[3]),
                )
            )
        self.version += 1

    def _end_stroke(self) -> None:
        c = self.cur
        if c is None:
            return
        P = np.asarray(c["samples"], np.float64).reshape(-1, 9)
        rec = {
            "sheet": c["sheet"],
            "inked": bool(c["inked"]),
            "start_sample": c["start_sample"],
            "samples": P,
            "length_mm": float(np.sum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))) * 1000.0) if len(P) > 1 else 0.0,
            "max_press_mm": float(P[:, 2].max() * 1000.0) if len(P) else 0.0,
        }
        if c["inked"] and c["bbox"] is not None:
            r0, r1, c0, c1 = c["bbox"]
            sub = c["acc"][r0:r1, c0:c1]
            ink = self.ink[c["sheet"]]
            np.maximum(ink[r0:r1, c0:c1], sub, out=ink[r0:r1, c0:c1])
            rec["mask_bbox"] = (r0, c0)
            rec["mask"] = np.round(sub * 255).astype(np.uint8)
        else:
            rec["mask_bbox"] = (0, 0)
            rec["mask"] = np.zeros((0, 0), np.uint8)
        self.strokes.append(rec)
        self.cur = None
        self.version += 1

    def finish(self) -> None:
        self._end_stroke()

    def display_ink(self, sheet: str = "main") -> np.ndarray:
        c = self.cur
        if c is None or not c["inked"] or c["sheet"] != sheet or c["bbox"] is None:
            return self.ink[sheet]
        out = self.ink[sheet].copy()
        r0, r1, c0, c1 = c["bbox"]
        np.maximum(out[r0:r1, c0:c1], c["acc"][r0:r1, c0:c1], out=out[r0:r1, c0:c1])
        return out

    def display(self, sheet: str = "main") -> np.ndarray:
        a = self.display_ink(sheet)[..., None]
        return np.asarray(PAPER_RGB, np.float32) * (1.0 - a) + np.asarray(INK_RGB, np.float32) * a

    def display_u8(self, sheet: str = "main") -> np.ndarray:
        return np.round(np.clip(self.display(sheet), 0.0, 1.0) * 255.0).astype(np.uint8)

    def brush_rgb(self):
        return INK_RGB if self.loaded else None

    def brush_state(self) -> dict[str, Any]:
        return {**self.brush.state(), "loaded": self.loaded}


def _segment_footprint(sheet: Sheet, x0: float, y0: float, x1: float, y1: float, thick: float):
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1e-7 and thick < 1e-7:
        return None
    ex, ey = ((x1 - x0) / L, (y1 - y0) / L) if L >= 1e-7 else (1.0, 0.0)
    nx, ny = -ey, ex
    ht = thick / 2.0
    xs = [x0 + ht * nx, x0 - ht * nx, x1 + ht * nx, x1 - ht * nx]
    ys = [y0 + ht * ny, y0 - ht * ny, y1 + ht * ny, y1 - ht * ny]
    us, vs = sheet.world_to_px(np.asarray(xs), np.asarray(ys))
    c0 = max(0, int(math.floor(us.min())) - 1)
    c1 = min(sheet.cols - 1, int(math.ceil(us.max())) + 1)
    r0 = max(0, int(math.floor(vs.min())) - 1)
    r1 = min(sheet.rows - 1, int(math.ceil(vs.max())) + 1)
    if c1 < c0 or r1 < r0:
        return None
    px = sheet.px_m
    X = sheet.x_far - (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * px
    Y = sheet.y_left - (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * px
    qx = X[:, None] - (x0 + x1) / 2.0
    qy = Y[None, :] - (y0 + y1) / 2.0
    a_ = L / 2.0 - np.abs(qx * ex + qy * ey)
    b_ = ht - np.abs(qx * nx + qy * ny)
    sd = np.minimum(a_, b_)
    return r0, c0, np.clip(sd / px + 0.5, 0.0, 1.0).astype(np.float32)


class NibPainter(CalligraphyPainter):
    """Broad-edge chisel nib along the tool's y axis."""

    def _new_brush(self):
        self._edge = None
        return None

    def sample(self, p, R) -> None:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        st = self.stats
        st["samples"] += 1
        w = self.wells.well_at(x, y, z)
        if w is not None:
            if w != self.in_well:
                st["n_dips"] += 1
            self.loaded = True
            self.version += 1
        self.in_well = w
        Rm = np.asarray(R, np.float64)
        e = Rm[:, 1]
        hw = float(self.cfg["nib_width_m"]) / 2.0
        a, b = np.array([x, y, z]) - hw * e, np.array([x, y, z]) + hw * e
        self._edge = (a, b)
        sheet = self._sheet_at(x, y)
        contact = sheet is not None and min(a[2], b[2]) < sheet.z
        if contact:
            st["contact_samples"] += 1
            st["max_press_m"] = max(st["max_press_m"], sheet.z - z)
            if sheet.z - z > float(self.cfg["bristle_m"]) - 0.0005:
                st["handle_contact_samples"] += 1
            st["max_tilt_deg_in_contact"] = max(
                st["max_tilt_deg_in_contact"],
                math.degrees(math.acos(max(-1.0, min(1.0, -float(Rm[2, 2]))))),
            )
            if self._prev_xy is not None:
                st["max_speed_in_contact_mps"] = max(
                    st["max_speed_in_contact_mps"],
                    math.hypot(x - self._prev_xy[0], y - self._prev_xy[1]) * SIM_HZ,
                )
            if self.cur is not None and self.cur["sheet"] != sheet.name:
                self._end_stroke()
            if self.cur is None:
                self._start_stroke(sheet)
            self._add_edge(x, y, sheet.z - z, a, b, sheet)
        elif self.cur is not None:
            self._end_stroke()
        self._prev_xy = (x, y)
        self.n_steps += 1

    @staticmethod
    def _clip_edge(a: np.ndarray, b: np.ndarray, zs: float):
        if a[2] >= zs and b[2] >= zs:
            return None
        if a[2] < zs and b[2] < zs:
            return a[:2].copy(), b[:2].copy()
        t = (zs - a[2]) / (b[2] - a[2])
        m = a + (b - a) * t
        return (a[:2].copy(), m[:2].copy()) if a[2] < zs else (m[:2].copy(), b[:2].copy())

    def _add_edge(self, x, y, zp, a, b, sheet) -> None:
        c = self.cur
        ang = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
        c["samples"].append((x, y, zp, float(self.cfg["nib_width_m"]), 0.0, 0.0, ang, x, y))
        if not c["inked"]:
            return
        seg = self._clip_edge(a, b, sheet.z)
        if seg is None:
            return
        cur = (seg[0], seg[1])
        prev = c["last_fp"]
        if prev is None:
            fps = [cur]
        else:
            d0 = max(np.linalg.norm(cur[0] - prev[0]), np.linalg.norm(cur[1] - prev[1]))
            a0 = math.atan2(*(prev[1] - prev[0])[::-1])
            a1 = math.atan2(*(cur[1] - cur[0])[::-1])
            dth = abs((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)
            n = max(1, int(math.ceil(max(d0 / float(self.cfg["substep_m"]), math.degrees(dth) / float(self.cfg["substep_deg"])))))
            fps = [(prev[0] + (cur[0] - prev[0]) * k / n, prev[1] + (cur[1] - prev[1]) * k / n) for k in range(1, n + 1)]
        c["last_fp"] = cur
        th = float(self.cfg["nib_thick_m"])
        for p0, p1 in fps:
            r = _segment_footprint(sheet, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), th)
            if r is None:
                continue
            r0, c0, al = r
            sl = (slice(r0, r0 + al.shape[0]), slice(c0, c0 + al.shape[1]))
            np.maximum(c["acc"][sl], al, out=c["acc"][sl])
            bb = (r0, r0 + al.shape[0], c0, c0 + al.shape[1])
            c["bbox"] = (
                bb
                if c["bbox"] is None
                else (
                    min(c["bbox"][0], bb[0]),
                    max(c["bbox"][1], bb[1]),
                    min(c["bbox"][2], bb[2]),
                    max(c["bbox"][3], bb[3]),
                )
            )
        self.version += 1

    def brush_rgb(self):
        return INK_RGB if self.loaded else (0.62, 0.62, 0.66)


def _capsule_footprint(sheet: Sheet, x0: float, y0: float, x1: float, y1: float, thick: float):
    ht = thick / 2.0
    xs = [min(x0, x1) - ht, max(x0, x1) + ht]
    ys = [min(y0, y1) - ht, max(y0, y1) + ht]
    us, vs = sheet.world_to_px(np.asarray(xs), np.asarray(ys))
    c0 = max(0, int(math.floor(us.min())) - 1)
    c1 = min(sheet.cols - 1, int(math.ceil(us.max())) + 1)
    r0 = max(0, int(math.floor(vs.min())) - 1)
    r1 = min(sheet.rows - 1, int(math.ceil(vs.max())) + 1)
    if c1 < c0 or r1 < r0:
        return None
    px = sheet.px_m
    X = sheet.x_far - (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * px
    Y = sheet.y_left - (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * px
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    qx = X[:, None] - x0
    qy = Y[None, :] - y0
    t = np.clip((qx * dx + qy * dy) / L2, 0.0, 1.0) if L2 > 1e-14 else np.zeros_like(qx * qy)
    d = np.hypot(qx - t * dx, qy - t * dy)
    return r0, c0, np.clip((ht - d) / px + 0.5, 0.0, 1.0).astype(np.float32)


class PointedPenPainter(NibPainter):
    """Flexible pointed steel pen (copperplate lettering)."""

    def width_of(self, press_m: float) -> float:
        c = self.cfg
        p0, p1 = float(c["flex_start_m"]), float(c["full_flex_m"])
        w0, w1 = float(c["hairline_m"]), float(c["max_width_m"])
        return w0 + (w1 - w0) * min(1.0, max(0.0, (press_m - p0) / (p1 - p0)))

    def sample(self, p, R) -> None:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        st = self.stats
        st["samples"] += 1
        w = self.wells.well_at(x, y, z)
        if w is not None:
            if w != self.in_well:
                st["n_dips"] += 1
            self.loaded = True
            self.version += 1
        self.in_well = w
        Rm = np.asarray(R, np.float64)
        e = Rm[:2, 1]
        ne = math.hypot(float(e[0]), float(e[1]))
        e = e / ne if ne > 1e-9 else np.array([0.0, -1.0])
        sheet = self._sheet_at(x, y)
        contact = sheet is not None and z < sheet.z
        press = (sheet.z - z) if contact else 0.0
        width = self.width_of(press) if contact else float(self.cfg["hairline_m"])
        hl = max(0.0, width - float(self.cfg["hairline_m"])) / 2.0
        a, b = np.array([x, y]) - hl * e, np.array([x, y]) + hl * e
        self._edge = (np.array([a[0], a[1], z]), np.array([b[0], b[1], z]), width, press)
        if contact:
            st["contact_samples"] += 1
            st["max_press_m"] = max(st["max_press_m"], press)
            if press > float(self.cfg["bristle_m"]) - 0.0005:
                st["handle_contact_samples"] += 1
            st["max_tilt_deg_in_contact"] = max(
                st["max_tilt_deg_in_contact"],
                math.degrees(math.acos(max(-1.0, min(1.0, -float(Rm[2, 2]))))),
            )
            if self._prev_xy is not None:
                st["max_speed_in_contact_mps"] = max(
                    st["max_speed_in_contact_mps"],
                    math.hypot(x - self._prev_xy[0], y - self._prev_xy[1]) * SIM_HZ,
                )
            if self.cur is not None and self.cur["sheet"] != sheet.name:
                self._end_stroke()
            if self.cur is None:
                self._start_stroke(sheet)
            self._add_tines(x, y, press, width, a, b, sheet)
        elif self.cur is not None:
            self._end_stroke()
        self._prev_xy = (x, y)
        self.n_steps += 1

    def _add_tines(self, x, y, press, width, a, b, sheet) -> None:
        c = self.cur
        ang = math.atan2(float(b[1] - a[1]), float(b[0] - a[0])) if width > float(self.cfg["hairline_m"]) else 0.0
        c["samples"].append((x, y, press, width, 0.0, 0.0, ang, x, y))
        if not c["inked"]:
            return
        cur = (a, b)
        prev = c["last_fp"]
        if prev is None:
            fps = [cur]
        else:
            d0 = max(np.linalg.norm(cur[0] - prev[0]), np.linalg.norm(cur[1] - prev[1]))
            n = max(1, int(math.ceil(d0 / float(self.cfg["substep_m"]))))
            fps = [(prev[0] + (cur[0] - prev[0]) * k / n, prev[1] + (cur[1] - prev[1]) * k / n) for k in range(1, n + 1)]
        c["last_fp"] = cur
        th = float(self.cfg["hairline_m"])
        for p0, p1 in fps:
            r = _capsule_footprint(sheet, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), th)
            if r is None:
                continue
            r0, c0, al = r
            sl = (slice(r0, r0 + al.shape[0]), slice(c0, c0 + al.shape[1]))
            np.maximum(c["acc"][sl], al, out=c["acc"][sl])
            bb = (r0, r0 + al.shape[0], c0, c0 + al.shape[1])
            c["bbox"] = (
                bb
                if c["bbox"] is None
                else (
                    min(c["bbox"][0], bb[0]),
                    max(c["bbox"][1], bb[1]),
                    min(c["bbox"][2], bb[2]),
                    max(c["bbox"][3], bb[3]),
                )
            )
        self.version += 1


def find_mypaint_lib() -> str:
    candidates = []
    if os.environ.get("RCB_MYPAINT_LIB"):
        candidates.append(os.environ["RCB_MYPAINT_LIB"])
    if os.environ.get("ROBOT_HOME"):
        candidates.append(os.path.join(os.environ["ROBOT_HOME"], "mypaint", "lib", "librcbmypaint.so"))
    candidates.append(os.path.expanduser("~/robot-cell/mypaint/lib/librcbmypaint.so"))
    candidates.append("/opt/mypaint/lib/librcbmypaint.so")
    for p in candidates:
        if os.path.exists(p):
            return p
    raise RuntimeError(
        "librcbmypaint.so not found (checked: "
        + ", ".join(candidates)
        + "). Build it with: bash scripts/install_robopaint_mypaint.sh"
    )


class _MyPaintLib:
    _inst: dict[str, "_MyPaintLib"] = {}

    def __init__(self, lib: str):
        C = ctypes
        L = C.CDLL(lib)
        vp = C.c_void_p
        L.rcb_surface_new.restype = vp
        L.rcb_surface_new.argtypes = [C.c_int, C.c_int]
        L.rcb_surface_free.argtypes = [vp]
        L.rcb_surface_clear.argtypes = [vp]
        L.rcb_surface_read.argtypes = [vp, C.POINTER(C.c_uint16)]
        L.rcb_surface_write.argtypes = [vp, C.POINTER(C.c_uint16)]
        L.rcb_brush_new.restype = vp
        L.rcb_brush_new.argtypes = [C.c_char_p]
        L.rcb_brush_free.argtypes = [vp]
        L.rcb_setting_id.restype = C.c_int
        L.rcb_setting_id.argtypes = [C.c_char_p]
        L.rcb_brush_set_base.argtypes = [vp, C.c_int, C.c_float]
        L.rcb_brush_get_base.restype = C.c_float
        L.rcb_brush_get_base.argtypes = [vp, C.c_int]
        L.rcb_brush_reset.argtypes = [vp]
        L.rcb_brush_new_stroke.argtypes = [vp]
        L.rcb_stroke_to.restype = C.c_int
        L.rcb_stroke_to.argtypes = [
            vp, vp, C.c_float, C.c_float, C.c_float, C.c_float, C.c_float, C.c_double, C.c_float, C.POINTER(C.c_int),
        ]
        self.L, self.C = L, C

    @classmethod
    def get(cls, lib: str | None = None) -> "_MyPaintLib":
        path = lib or find_mypaint_lib()
        if path not in cls._inst:
            cls._inst[path] = cls(path)
        return cls._inst[path]


class MyPaintPainter(CalligraphyPainter):
    """Acrylic / oil painting via deterministic libmypaint 1.6.1 + rcb_mypaint C shim."""

    def _new_brush(self):
        self.mp = _MyPaintLib.get()
        if getattr(self, "surf", None):
            for p_ in self.surf.values():
                self.mp.L.rcb_surface_clear(p_)
        else:
            self.surf = {n: self.mp.L.rcb_surface_new(s.cols, s.rows) for n, s in self.sheets.items()}
        if getattr(self, "mbrush", None):
            self.mp.L.rcb_brush_free(self.mbrush)
        self.mbrush = None
        self.color: int | None = None
        self._on: str | None = None
        self._layer_cache: dict[str, np.ndarray] = {}
        self._last_pr = 0.0
        return None

    def _load(self, k: int) -> None:
        L = self.mp.L
        if self.mbrush:
            L.rcb_brush_free(self.mbrush)
        self.mbrush = L.rcb_brush_new(self.cfg["preset_json"].encode())
        if not self.mbrush:
            raise RuntimeError("libmypaint could not parse the frozen brush preset")
        rid = L.rcb_setting_id(b"radius_logarithmic")
        L.rcb_brush_set_base(self.mbrush, rid, float(L.rcb_brush_get_base(self.mbrush, rid)) + float(self.cfg["radius_log_offset"]))
        h, sat, v = colorsys.rgb_to_hsv(*self.wells.rgb[k])
        for name, val in (("color_h", h), ("color_s", sat), ("color_v", v)):
            L.rcb_brush_set_base(self.mbrush, L.rcb_setting_id(name.encode()), float(val))
        L.rcb_brush_reset(self.mbrush)
        self.color = k
        self._on = None
        self._last_pr = 0.0

    def sample(self, p, R) -> None:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        st = self.stats
        st["samples"] += 1
        w = self.wells.well_at(x, y, z)
        if w is not None:
            if w != self.in_well:
                st["n_dips"] += 1
            if w != self.color or w != self.in_well:
                self._load(w)
            self.loaded = True
            self.version += 1
        self.in_well = w
        sheet = self._sheet_at(x, y)
        Rm = np.asarray(R, np.float64)
        contact = sheet is not None and z < sheet.z
        if contact:
            st["contact_samples"] += 1
            st["max_press_m"] = max(st["max_press_m"], sheet.z - z)
            if sheet.z - z > float(self.cfg["bristle_m"]) - 0.0005:
                st["handle_contact_samples"] += 1
            st["max_tilt_deg_in_contact"] = max(
                st["max_tilt_deg_in_contact"],
                math.degrees(math.acos(max(-1.0, min(1.0, -float(Rm[2, 2]))))),
            )
            if self._prev_xy is not None:
                st["max_speed_in_contact_mps"] = max(
                    st["max_speed_in_contact_mps"],
                    math.hypot(x - self._prev_xy[0], y - self._prev_xy[1]) * SIM_HZ,
                )
            if self.cur is not None and self.cur["sheet"] != sheet.name:
                self._end_stroke()
            if self.cur is None:
                self._start_stroke(sheet)
                self.cur["acc"] = None
            self.cur["samples"].append((x, y, sheet.z - z, 0.0, 0.0, 0.0, 0.0, x, y))
        elif self.cur is not None:
            self._end_stroke()
        if self.mbrush and sheet is not None and z < sheet.z + 0.02:
            if self._on != sheet.name:
                self.mp.L.rcb_brush_reset(self.mbrush)
                self._on = sheet.name
                self._last_pr = 0.0
            u, v = sheet.world_to_px(x, y)
            pr = min(1.0, max(0.0, (sheet.z - z) / float(self.cfg["full_press_m"]))) if (contact and self.loaded) else 0.0
            ax = -Rm[:, 2]
            xt, yt = float(-ax[1]), float(-ax[0])
            yaw = math.atan2(Rm[1, 0], Rm[0, 0]) % (2 * math.pi)
            self.mp.L.rcb_stroke_to(
                self.mbrush,
                self.surf[sheet.name],
                float(u) + 0.5,
                float(v) + 0.5,
                pr,
                max(-1.0, min(1.0, xt)),
                max(-1.0, min(1.0, yt)),
                1.0 / SIM_HZ,
                yaw / (2 * math.pi),
                None,
            )
            self._layer_cache.pop(sheet.name, None)
            if pr > 0 or self._last_pr > 0:
                self.version += 1
            self._last_pr = pr
        elif self._on is not None and (sheet is None or z >= sheet.z + 0.02):
            self._on = None
            self._last_pr = 0.0
        self._prev_xy = (x, y)
        self.n_steps += 1

    def _end_stroke(self) -> None:
        c = self.cur
        if c is None:
            return
        P = np.asarray(c["samples"], np.float64).reshape(-1, 9)
        rec = {
            "sheet": c["sheet"],
            "inked": bool(c["inked"]),
            "start_sample": c["start_sample"],
            "samples": P,
            "length_mm": float(np.sum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))) * 1000.0) if len(P) > 1 else 0.0,
            "max_press_mm": float(P[:, 2].max() * 1000.0) if len(P) else 0.0,
            "mask_bbox": (0, 0),
            "mask": np.zeros((0, 0), np.uint8),
            "color": None if self.color is None else self.wells.names[self.color],
        }
        self.strokes.append(rec)
        self.cur = None
        self.version += 1

    def layer(self, sheet: str = "main") -> np.ndarray:
        if sheet not in self._layer_cache:
            s_ = self.sheets[sheet]
            buf = np.empty((s_.rows, s_.cols, 4), np.uint16)
            self.mp.L.rcb_surface_read(self.surf[sheet], buf.ctypes.data_as(self.mp.C.POINTER(self.mp.C.c_uint16)))
            self._layer_cache[sheet] = buf
        return self._layer_cache[sheet].astype(np.float32) / 32768.0

    def display_ink(self, sheet: str = "main") -> np.ndarray:
        return np.clip(self.layer(sheet)[..., 3], 0.0, 1.0)

    def display(self, sheet: str = "main") -> np.ndarray:
        a = self.layer(sheet)
        return np.clip(a[..., :3] + (1.0 - a[..., 3:4]) * np.asarray(PAPER_RGB, np.float32), 0.0, 1.0)

    def brush_rgb(self):
        return None if self.color is None else tuple(float(v) for v in self.wells.rgb[self.color])

    def brush_state(self) -> dict[str, Any]:
        return {"loaded": self.loaded, "color": None if self.color is None else self.wells.names[self.color]}

    def close(self) -> None:
        if getattr(self, "mbrush", None):
            self.mp.L.rcb_brush_free(self.mbrush)
            self.mbrush = None
        if getattr(self, "surf", None):
            for p_ in self.surf.values():
                self.mp.L.rcb_surface_free(p_)
            self.surf = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def make_painter(inst: dict[str, Any], sheets: dict[str, Sheet], wells: Wells):
    medium = inst["medium"]
    if medium == "calligraphy":
        return CalligraphyPainter(inst["brush"], sheets, wells)
    if medium == "broad_nib":
        return NibPainter(inst["brush"], sheets, wells)
    if medium == "pointed_pen":
        return PointedPenPainter(inst["brush"], sheets, wells)
    if medium == "mypaint":
        return MyPaintPainter(inst["brush"], sheets, wells)
    raise ValueError(f"unknown RoboPaint medium {medium!r}")
