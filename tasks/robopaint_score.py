"""RoboPaint official picture-rule and strict process-rule grader, ported for MuJoCo YAM.

Ported from Embodied First Exam (github.com/mll-lab-nu/embodied-first-exam @ 3407d5f7, MIT License):
  - embodied_first_exam/benchmarks/robopaint/rcb_brush_score.py
  - embodied_first_exam/benchmarks/robopaint/rcb_brush_strict.py

Removes the matplotlib and svgpathtools runtime dependencies by using a pure-NumPy SVG path sampler
(M, L, Q, C, Z — all commands present across RoboPaint's 16 glyph tasks) and exact vectorized odd-even
point-in-polygon rasterisation.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import numpy as np
from scipy import fft as sfft
from scipy import ndimage
from scipy.ndimage import gaussian_filter

from tasks.robopaint_engine import (
    INK_RGB,
    PAPER_RGB,
    Sheet,
    TOL_MM,
    TargetPicture,
    _capsule_footprint,
    _segment_footprint,
    sha16,
    srgb_to_linear,
)

REGISTER_MM = 5.0
PAINT_RULE_MAX = ("de_mean_coarse",)
PAINT_RULE_MIN = ("ssim_L_fine", "edge_corr", "region_cov_min", "region_cov_mean")
SPLIT_KEYS = ("stroke_gap_mm", "mark_min_width_mm", "max_stroke_path_mm")

_SVG_TOKEN_RE = re.compile(r"[MLQCZmlqcz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _quad_length(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, steps: int = 16) -> float:
    t = np.linspace(0.0, 1.0, steps + 1)[:, None]
    pts = (1.0 - t) ** 2 * p0 + 2.0 * (1.0 - t) * t * p1 + t ** 2 * p2
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))


def _cubic_length(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, steps: int = 24) -> float:
    t = np.linspace(0.0, 1.0, steps + 1)[:, None]
    pts = (1.0 - t) ** 3 * p0 + 3.0 * (1.0 - t) ** 2 * t * p1 + 3.0 * (1.0 - t) * t ** 2 * p2 + t ** 3 * p3
    return float(np.sum(np.hypot(*np.diff(pts, axis=0).T)))


def _parse_svg_path_points(dstr: str) -> np.ndarray:
    """Parse an SVG closed outline path (M, L, Q, C, Z) into (N, 2) float64 points with <= 1 em unit spacing."""
    toks = _SVG_TOKEN_RE.findall(dstr)
    i = 0
    cmd = None
    cur = np.zeros(2, np.float64)
    start = np.zeros(2, np.float64)
    pts: list[np.ndarray] = []

    def next_pt(rel: bool = False) -> np.ndarray:
        nonlocal i
        p = np.array([float(toks[i]), float(toks[i + 1])], np.float64)
        i += 2
        return cur + p if rel else p

    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in ("Z", "z"):
                L = float(np.hypot(*(start - cur)))
                if L > 1e-9:
                    n = max(2, int(math.ceil(L / 1.0)))
                    for s in np.linspace(0.0, 1.0, n + 1)[1:]:
                        pts.append(cur + (start - cur) * s)
                cur = start.copy()
                continue
        rel = cmd.islower()
        c = cmd.upper()
        if c == "M":
            p = next_pt(rel)
            cur = p.copy()
            start = p.copy()
            pts.append(cur.copy())
            cmd = "l" if rel else "L"
        elif c == "L":
            p = next_pt(rel)
            L = float(np.hypot(*(p - cur)))
            n = max(2, int(math.ceil(L / 1.0)))
            for s in np.linspace(0.0, 1.0, n + 1)[1:]:
                pts.append(cur + (p - cur) * s)
            cur = p
        elif c == "Q":
            p1 = next_pt(rel)
            p2 = next_pt(rel)
            L = _quad_length(cur, p1, p2)
            n = max(2, int(math.ceil(L / 1.0)))
            ts = np.linspace(0.0, 1.0, n + 1)[1:]
            for s in ts:
                pts.append((1.0 - s) ** 2 * cur + 2.0 * (1.0 - s) * s * p1 + s ** 2 * p2)
            cur = p2
        elif c == "C":
            p1 = next_pt(rel)
            p2 = next_pt(rel)
            p3 = next_pt(rel)
            L = _cubic_length(cur, p1, p2, p3)
            n = max(2, int(math.ceil(L / 1.0)))
            ts = np.linspace(0.0, 1.0, n + 1)[1:]
            for s in ts:
                pts.append(
                    (1.0 - s) ** 3 * cur
                    + 3.0 * (1.0 - s) ** 2 * s * p1
                    + 3.0 * (1.0 - s) * s ** 2 * p2
                    + s ** 3 * p3
                )
            cur = p3
        else:
            raise ValueError(f"unsupported SVG path command {cmd!r}")
    return np.asarray(pts, np.float64)


def _points_in_poly(xs: np.ndarray, ys: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Scanline-indexed vectorized odd-even point-in-polygon for 2D grids xs, ys (exact float64)."""
    x0 = poly[:, 0]
    y0 = poly[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)
    dy = y1 - y0
    keep = dy != 0.0
    x0, y0, x1, y1, dy = x0[keep], y0[keep], x1[keep], y1[keep], dy[keep]
    ymin = np.minimum(y0, y1)
    ymax = np.maximum(y0, y1)
    inv_dy = (x1 - x0) / dy

    inside = np.zeros(xs.shape, dtype=bool)
    for r in range(xs.shape[0]):
        yr = float(ys[r, 0])
        hit = (ymin <= yr) & (yr < ymax)
        if not hit.any():
            continue
        x_int = x0[hit] + (yr - y0[hit]) * inv_dy[hit]
        inside[r] = (np.count_nonzero(xs[r, :, None] < x_int[None, :], axis=1) & 1).astype(bool)
    return inside


def _poly_mask(poly_px: np.ndarray, rows: int, cols: int) -> np.ndarray:
    m = np.zeros((rows, cols), bool)
    u0 = max(0, int(math.floor(poly_px[:, 0].min())))
    u1 = min(cols - 1, int(math.ceil(poly_px[:, 0].max())))
    v0 = max(0, int(math.floor(poly_px[:, 1].min())))
    v1 = min(rows - 1, int(math.ceil(poly_px[:, 1].max())))
    if u1 < u0 or v1 < v0:
        return m
    uu, vv = np.meshgrid(np.arange(u0, u1 + 1, dtype=np.float64), np.arange(v0, v1 + 1, dtype=np.float64))
    m[v0 : v1 + 1, u0 : u1 + 1] = _points_in_poly(uu, vv, poly_px)
    return m


def _poly_coverage(poly_px: np.ndarray, rows: int, cols: int, ss: int = 4) -> np.ndarray:
    cov = np.zeros((rows, cols), np.float32)
    u0 = max(0, int(math.floor(poly_px[:, 0].min())) - 1)
    u1 = min(cols - 1, int(math.ceil(poly_px[:, 0].max())) + 1)
    v0 = max(0, int(math.floor(poly_px[:, 1].min())) - 1)
    v1 = min(rows - 1, int(math.ceil(poly_px[:, 1].max())) + 1)
    if u1 < u0 or v1 < v0:
        return cov
    off = (np.arange(ss) + 0.5) / ss - 0.5
    uu, vv = np.meshgrid(np.arange(u0, u1 + 1, dtype=np.float64), np.arange(v0, v1 + 1, dtype=np.float64))
    acc = np.zeros(uu.shape, np.float32)
    for du in off:
        for dv in off:
            acc += _points_in_poly(uu + du, vv + dv, poly_px)
    cov[v0 : v1 + 1, u0 : u1 + 1] = acc / (ss * ss)
    return cov


def _boundary(m: np.ndarray) -> np.ndarray:
    return m & ~ndimage.binary_erosion(m, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool), border_value=0)


def glyph_boxes(tgt: dict[str, Any]) -> list[list[float]]:
    if tgt.get("glyphs"):
        return [list(map(float, g["box_mm"])) for g in tgt["glyphs"] for _ in range(int(g["n_strokes"]))]
    return [list(map(float, tgt["box_mm"]))] * len(tgt["strokes"])


def units_to_mm(box: list[float], P_units: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X0, Y0, S = box
    k = S / 1024.0
    return X0 + P_units[:, 0] * k, Y0 + (900.0 - P_units[:, 1]) * k


class GlyphTarget:
    UNITS = 1024.0

    def __init__(self, tgt: dict[str, Any], sheet: Sheet):
        self.d, self.sheet = tgt, sheet
        boxes = glyph_boxes(tgt)
        if len(boxes) != len(tgt["strokes"]):
            raise ValueError("glyph boxes do not match the strokes")
        self.polys_px: list[np.ndarray] = []
        for dstr, box in zip(tgt["strokes"], boxes):
            P = _parse_svg_path_points(dstr)
            Xmm, Ymm = units_to_mm(box, P)
            u, v = sheet.mm_to_px(Xmm, Ymm)
            self.polys_px.append(np.stack([u, v], 1))
        self.n_strokes = len(self.polys_px)
        self.stroke_masks = [_poly_mask(p, sheet.rows, sheet.cols) for p in self.polys_px]
        self.mask = np.any(self.stroke_masks, axis=0)
        self.area_px = int(self.mask.sum())
        self.sha = sha16(
            np.packbits(np.stack(self.stroke_masks)).tobytes(),
            json.dumps(boxes if tgt.get("glyphs") else tgt["box_mm"]).encode(),
        )

    def coverage(self) -> np.ndarray:
        if self.polys_px is None:
            return self.mask.astype(np.float32)
        c = np.zeros((self.sheet.rows, self.sheet.cols), np.float32)
        for p in self.polys_px:
            np.maximum(c, _poly_coverage(p, self.sheet.rows, self.sheet.cols), out=c)
        return c

    def image(self) -> np.ndarray:
        a = self.coverage()[..., None]
        img = np.asarray(PAPER_RGB, np.float32) * (1.0 - a) + np.asarray(INK_RGB, np.float32) * a
        return np.round(img * 255.0).astype(np.uint8)


def nib_sweep_mask(sheet: Sheet, path_xy: np.ndarray, angle_rad: float, nib_w: float, nib_t: float, step: float = 1e-4) -> np.ndarray:
    e = np.array([math.sin(angle_rad), -math.cos(angle_rad)])
    P = path_xy
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = max(2, int(math.ceil(d[-1] / step)) + 1)
    s_ = np.linspace(0, d[-1], n)
    Q = np.stack([np.interp(s_, d, P[:, 0]), np.interp(s_, d, P[:, 1])], 1)
    cov = np.zeros((sheet.rows, sheet.cols), np.float32)
    for q in Q:
        a, b = q - e * nib_w / 2.0, q + e * nib_w / 2.0
        r = _segment_footprint(sheet, a[0], a[1], b[0], b[1], nib_t)
        if r is None:
            continue
        r0, c0, al = r
        sl = (slice(r0, r0 + al.shape[0]), slice(c0, c0 + al.shape[1]))
        np.maximum(cov[sl], al, out=cov[sl])
    return cov


def pointed_sweep_mask(
    sheet: Sheet,
    path_xy: np.ndarray,
    widths_m: np.ndarray,
    angle_rad: float,
    hairline_m: float,
    step: float = 1e-4,
) -> np.ndarray:
    e = np.array([math.sin(angle_rad), -math.cos(angle_rad)])
    P = path_xy
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = max(2, int(math.ceil(d[-1] / step)) + 1)
    s_ = np.linspace(0, d[-1], n)
    Q = np.stack([np.interp(s_, d, P[:, 0]), np.interp(s_, d, P[:, 1])], 1)
    Wd = np.interp(s_, d, np.asarray(widths_m, np.float64))
    cov = np.zeros((sheet.rows, sheet.cols), np.float32)
    for q, w in zip(Q, Wd):
        hl = max(0.0, w - hairline_m) / 2.0
        a, b = q - e * hl, q + e * hl
        r = _capsule_footprint(sheet, a[0], a[1], b[0], b[1], hairline_m)
        if r is None:
            continue
        r0, c0, al = r
        sl = (slice(r0, r0 + al.shape[0]), slice(c0, c0 + al.shape[1]))
        np.maximum(cov[sl], al, out=cov[sl])
    return cov


class LetterTarget(GlyphTarget):
    def __init__(self, tgt: dict[str, Any], sheet: Sheet):
        self.d, self.sheet, self.polys_px = tgt, sheet, None
        nib = tgt["nib"]
        self.covs = []
        for st in tgt["strokes"]:
            P = np.asarray(st["points_mm"], np.float64)
            x, y = sheet.mm_to_world(P[:, 0], P[:, 1])
            if nib.get("kind") == "pointed":
                self.covs.append(
                    pointed_sweep_mask(
                        sheet,
                        np.stack([x, y], 1),
                        np.asarray(st["widths_mm"], np.float64) / 1000.0,
                        math.radians(st["angle_deg"]),
                        nib["hairline_m"],
                    )
                )
            else:
                self.covs.append(
                    nib_sweep_mask(sheet, np.stack([x, y], 1), math.radians(st["angle_deg"]), nib["width_m"], nib["thick_m"])
                )
        self.stroke_masks = [c >= 0.5 for c in self.covs]
        self.n_strokes = len(self.stroke_masks)
        self.mask = np.any(self.stroke_masks, axis=0)
        self.area_px = int(self.mask.sum())
        self.sha = sha16(np.packbits(np.stack(self.stroke_masks)).tobytes(), json.dumps(tgt["box_mm"]).encode())

    def coverage(self) -> np.ndarray:
        c = np.zeros((self.sheet.rows, self.sheet.cols), np.float32)
        for cv in self.covs:
            np.maximum(c, cv, out=c)
        return c


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    M = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


class PaintTarget:
    def __init__(self, truth: dict[str, Any], sheet: Sheet, base_dir: str, picture: TargetPicture):
        self.d, self.sheet = truth, sheet
        img = picture.rgb.astype(np.float64) / 255.0
        if img.shape[:2] != (sheet.rows, sheet.cols):
            raise ValueError("painting target size != the main sheet's raster")
        d = np.load(os.path.join(base_dir, truth["alpha"]), allow_pickle=False)
        self.rgb, self.alpha = img, d["alpha"].astype(np.float32) / 255.0
        self.lab = srgb_to_lab(img)
        self.mask = self.alpha >= 0.5
        self.area_px = int(self.mask.sum())
        self.n_strokes = int(truth["n_strokes"])
        self.stroke_masks = []
        self.regions = d["regions"].astype(np.int32) if "regions" in d.files else None
        extra = (d["regions"].astype(np.uint16).tobytes(),) if self.regions is not None else ()
        self.sha = sha16(np.round(img * 255.0).astype(np.uint8).tobytes(), d["alpha"].tobytes(), *extra)


def load_truth(inst: dict[str, Any], sheet: Sheet, base_dir: str, picture: TargetPicture):
    t, kind = inst["truth"], inst["target"]["kind"]
    if kind == "glyph":
        return GlyphTarget(t, sheet)
    if kind == "letters":
        return LetterTarget(t, sheet)
    if kind == "painting":
        return PaintTarget(t, sheet, base_dir, picture)
    raise ValueError(f"unknown target kind {kind!r}")


# --------------------------------------------------------------------------- registration and picture rules
def register_window_px(cfg: dict | None, px_mm: float) -> int:
    return max(0, int(math.floor(float((cfg or {}).get("register_mm", REGISTER_MM)) / px_mm + 1e-9)))


def score_inset_px(cfg: dict | None, px_mm: float) -> int:
    return max(0, int(round(float((cfg or {}).get("score_inset_mm", 0.0)) / px_mm)))


def register_masks(I: np.ndarray, G: np.ndarray, R: int) -> tuple[int, int, bool]:
    if R <= 0 or not I.any() or not G.any():
        return 0, 0, False
    H, W = G.shape
    Hp, Wp = sfft.next_fast_len(H + R + 1), sfft.next_fast_len(W + R + 1)
    c = sfft.irfft2(
        sfft.rfft2(I.astype(np.float64), s=(Hp, Wp)) * np.conj(sfft.rfft2(G.astype(np.float64), s=(Hp, Wp))),
        s=(Hp, Wp),
    )
    lags = np.arange(-R, R + 1)
    C = np.rint(c[np.ix_(lags % Hp, lags % Wp)]).astype(np.int64)
    ys, xs = np.nonzero(C == C.max())
    _, dy, dx = min(((int(y) - R) ** 2 + (int(x) - R) ** 2, int(y) - R, int(x) - R) for y, x in zip(ys, xs))
    return dy, dx, bool(abs(dy) == R or abs(dx) == R)


def register_paint(A: np.ndarray, T: np.ndarray, R: int) -> tuple[int, int, bool]:
    if R <= 0:
        return 0, 0, False

    def blocks(X: np.ndarray, s: int) -> np.ndarray:
        h, w = X.shape[0] // s * s, X.shape[1] // s * s
        return X[:h, :w].reshape(h // s, s, w // s, s, X.shape[2]).mean((1, 3))

    best = None
    for s in (4, 2, 1):
        As, Ts = (A, T) if s == 1 else (blocks(A, s), blocks(T, s))
        hs, ws = Ts.shape[:2]
        Rs, lim = int(math.ceil(R / s)), R // s
        Tw = Ts[Rs : hs - Rs, Rs : ws - Rs]
        if best is None:
            cands = [(dy, dx) for dy in range(-lim, lim + 1) for dx in range(-lim, lim + 1)]
        else:
            by, bx = 2 * best[0], 2 * best[1]
            cands = [
                (dy, dx)
                for dy in range(by - 2, by + 3)
                for dx in range(bx - 2, bx + 3)
                if abs(dy) <= lim and abs(dx) <= lim
            ]
        scored = []
        for dy, dx in cands:
            Aw = As[Rs + dy : hs - Rs + dy, Rs + dx : ws - Rs + dx]
            scored.append((round(float(np.sqrt(((Aw - Tw) ** 2).sum(-1)).mean()), 9), dy * dy + dx * dx, dy, dx))
        best = min(scored)[2:]
    dy, dx = best
    return int(dy), int(dx), bool(abs(dy) == R or abs(dx) == R)


def _overlap_slices(shape, dy: int, dx: int, b: int = 0):
    H, W = shape[:2]
    v0, v1 = max(b, -dy, 0), min(H - b, H - dy, H)
    u0, u1 = max(b, -dx, 0), min(W - b, W - dx, W)
    return (slice(v0, v1), slice(u0, u1)), (slice(v0 + dy, v1 + dy), slice(u0 + dx, u1 + dx)), (v0, u0)


class _Overlap:
    def __init__(self, t, sl):
        self.sheet, self.n_strokes = t.sheet, t.n_strokes
        self.mask = t.mask[sl]
        self.stroke_masks = [m[sl] for m in getattr(t, "stroke_masks", [])]
        if hasattr(t, "lab"):
            self.lab = t.lab[sl]
        r = getattr(t, "regions", None)
        self.regions = r[sl] if r is not None else None


def _register_fields(dy: int, dx: int, edge: bool, px_mm: float, R: int, b: int = 0) -> dict[str, float]:
    out = {
        "register_dx_mm": round(dx * px_mm, 4),
        "register_dy_mm": round(dy * px_mm, 4),
        "register_shift_mm": round(math.hypot(dx, dy) * px_mm, 4),
        "register_at_edge": float(edge),
        "register_window_mm": round(R * px_mm, 4),
    }
    if b:
        out["score_inset_mm"] = round(b * px_mm, 4)
    return out


def _overlap_at(tm: np.ndarray, r0: int, c0: int, m: np.ndarray) -> int:
    H, W = tm.shape
    h, w = m.shape
    a0, b0, a1, b1 = max(0, r0), max(0, c0), min(H, r0 + h), min(W, c0 + w)
    if a1 <= a0 or b1 <= b0:
        return 0
    return int((tm[a0:a1, b0:b1] & m[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0]).sum())


def _score_ink_at(ink: np.ndarray, target, strokes: list[dict] | None, tol_mm: float, cfg: dict) -> dict[str, float]:
    px_mm = target.sheet.px_m * 1000.0
    I = ink >= 0.5
    G = target.mask
    inter = int((I & G).sum())
    union = int((I | G).sum())
    nI = int(I.sum())
    nG = int(G.sum())
    iou = inter / union if union else 0.0
    bI, bG = _boundary(I), _boundary(G)
    dG = ndimage.distance_transform_edt(~bG) * px_mm
    dI = ndimage.distance_transform_edt(~bI) * px_mm if bI.any() else np.full(G.shape, 1e3)
    bp = float((dG[bI] <= tol_mm).mean()) if bI.any() else 0.0
    br = float((dI[bG] <= tol_mm).mean()) if bG.any() else 0.0
    bf = 2 * bp * br / (bp + br) if bp + br > 0 else 0.0
    near_G = ndimage.distance_transform_edt(~G) * px_mm <= tol_mm
    near_I = (ndimage.distance_transform_edt(~I) * px_mm <= tol_mm) if nI else np.zeros_like(G)
    stray = int((I & ~near_G).sum())
    missing = int((G & ~near_I).sum())
    cov = [float((I & m).sum()) / max(1, int(m.sum())) for m in target.stroke_masks]
    out: dict[str, float] = {
        "iou": round(iou, 6),
        "boundary_precision": round(bp, 6),
        "boundary_recall": round(br, 6),
        "boundary_f": round(bf, 6),
        "ink_precision": round(inter / nI, 6) if nI else 0.0,
        "ink_recall": round(inter / nG, 6) if nG else 0.0,
        "min_stroke_coverage": round(min(cov), 6) if cov else 0.0,
        "mean_stroke_coverage": round(float(np.mean(cov)), 6) if cov else 0.0,
        "stray_frac": round(stray / max(1, nG), 6),
        "missing_frac": round(missing / max(1, nG), 6),
        "ink_area_mm2": round(nI * px_mm ** 2, 2),
        "target_area_mm2": round(nG * px_mm ** 2, 2),
        "n_target_strokes": float(target.n_strokes),
    }
    if strokes is not None:
        main = [s for s in strokes if s["sheet"] == "main" and s["inked"]]
        out["n_strokes"] = float(len(main))
        out["n_practice_strokes"] = float(sum(1 for s in strokes if s["sheet"] == "practice" and s["inked"]))
        out["n_dry_strokes"] = float(sum(1 for s in strokes if not s["inked"]))
        cap = int(cfg.get("max_strokes", target.n_strokes))
        out["max_strokes"] = float(cap)
        out["stroke_count_ok"] = float(len(main) <= cap)
    return out


def score_ink(ink: np.ndarray, target, strokes: list[dict] | None = None, tol_mm: float = TOL_MM, cfg: dict | None = None) -> dict[str, float]:
    cfg = cfg or {}
    px_mm = target.sheet.px_m * 1000.0
    R = register_window_px(cfg, px_mm)
    b = score_inset_px(cfg, px_mm)
    dy, dx, edge = register_masks(np.asarray(ink) >= 0.5, target.mask, R)
    if edge:
        dy = dx = 0

    def at(dy_: int, dx_: int) -> dict[str, float]:
        if (dy_, dx_) == (0, 0) and b == 0:
            return _score_ink_at(ink, target, strokes, tol_mm, cfg)
        st, sc, (v0, u0) = _overlap_slices(np.asarray(ink).shape, dy_, dx_, b)
        moved = (
            None
            if strokes is None
            else [
                dict(s_, mask_bbox=[s_["mask_bbox"][0] - dy_ - v0, s_["mask_bbox"][1] - dx_ - u0, *s_["mask_bbox"][2:]])
                if s_["sheet"] == "main"
                else s_
                for s_ in strokes
            ]
        )
        return _score_ink_at(np.asarray(ink)[sc], _Overlap(target, st), moved, tol_mm, cfg)

    base = at(0, 0)
    m = dict(base) if (dy, dx) == (0, 0) else at(dy, dx)
    m.update(_register_fields(dy, dx, edge, px_mm, R, b))
    for k in ("iou", "boundary_f", "min_stroke_coverage", "stray_frac"):
        m[f"{k}_unregistered"] = base.get(k, 0.0)
    return m


def is_success(m: dict[str, float], cfg: dict[str, Any]) -> bool:
    return bool(
        m.get("iou", 0) >= cfg["iou"]
        and m.get("boundary_f", 0) >= cfg["boundary_f"]
        and m.get("min_stroke_coverage", 0) >= cfg["min_stroke_coverage"]
        and m.get("stray_frac", 1) <= cfg["max_stray_frac"]
        and m.get("stroke_count_ok", 0) >= 1.0
    )


def final_reward(m: dict[str, float]) -> float:
    iou = float(m.get("iou", 0.0))
    n, cap = float(m.get("n_strokes", 0.0)), float(m.get("max_strokes", 1.0))
    return round(iou * (min(1.0, cap / n) if n > cap else 1.0), 6)


def _ssim(a: np.ndarray, b: np.ndarray, sigma: float) -> float:
    L = 100.0
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    mu_a, mu_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    saa = gaussian_filter(a * a, sigma) - mu_a ** 2
    sbb = gaussian_filter(b * b, sigma) - mu_b ** 2
    sab = gaussian_filter(a * b, sigma) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))).mean())


def _score_paint_at(rgb: np.ndarray, alpha: np.ndarray, target, strokes: list[dict] | None, cfg: dict) -> dict[str, float]:
    px_mm = target.sheet.px_m * 1000.0
    sig = float(cfg.get("blur_mm", 1.0)) / px_mm
    A = gaussian_filter(srgb_to_lab(np.asarray(rgb, np.float64)), (sig, sig, 0))
    T = gaussian_filter(target.lab, (sig, sig, 0))
    de = np.sqrt(((A - T) ** 2).sum(-1))
    P = np.asarray(alpha) >= 0.5
    region = ndimage.binary_dilation(P | target.mask, iterations=max(1, int(round(2.0 / px_mm))))
    dr = de[region] if region.any() else np.zeros(1)
    inter = int((P & target.mask).sum())
    union = int((P | target.mask).sum())
    sc = float(cfg.get("coarse_mm", 4.0)) / px_mm
    Ac = gaussian_filter(A, (sc, sc, 0))
    Tc = gaussian_filter(T, (sc, sc, 0))
    dc = np.sqrt(((Ac - Tc) ** 2).sum(-1))
    sf = float(cfg.get("fine_mm", 0.5)) / px_mm
    Lf_a = gaussian_filter(srgb_to_lab(np.asarray(rgb, np.float64))[..., 0], sf)
    Lf_t = gaussian_filter(target.lab[..., 0], sf)
    ga = np.hypot(*np.gradient(A[..., 0]))
    gt = np.hypot(*np.gradient(T[..., 0]))
    ga_r, gt_r = ga[region] - ga[region].mean(), gt[region] - gt[region].mean()
    den = float(np.sqrt((ga_r ** 2).sum() * (gt_r ** 2).sum()))
    extra: dict[str, float] = {
        "de_mean_coarse": round(float(dc[region].mean()) if region.any() else 0.0, 4),
        "ssim_L_fine": round(_ssim(Lf_a, Lf_t, 1.5 / px_mm), 6),
        "edge_corr": round(float((ga_r * gt_r).sum()) / den, 6) if den > 0 else 0.0,
    }
    if getattr(target, "regions", None) is not None:
        lab_ = target.regions.ravel()
        R_ = int(lab_.max())
        n_ = np.bincount(lab_, minlength=R_ + 1)[1:]
        k_ = np.bincount(lab_, weights=(de.ravel() <= float(cfg.get("region_de", 10.0))).astype(np.float64), minlength=R_ + 1)[1:]
        ok_ = n_ > 0
        cov_ = k_[ok_] / n_[ok_]
        extra["region_cov_min"] = round(float(cov_.min()), 6) if cov_.size else 1.0
        extra["region_cov_mean"] = round(float(k_[ok_].sum() / n_[ok_].sum()), 6) if cov_.size else 1.0
        extra["n_regions"] = float(cov_.size)
    out: dict[str, float] = {
        "de_mean": round(float(dr.mean()), 4),
        "de_p90": round(float(np.percentile(dr, 90)), 4),
        "de_bad_frac": round(float((dr > 10.0).mean()), 6),
        "de_mean_sheet": round(float(de.mean()), 4),
        "ssim_L": round(_ssim(A[..., 0], T[..., 0], 1.5 / px_mm), 6),
        "paint_iou": round(inter / union, 6) if union else 0.0,
        "paint_area_mm2": round(int(P.sum()) * px_mm ** 2, 1),
        "target_paint_area_mm2": round(int(target.mask.sum()) * px_mm ** 2, 1),
        "n_target_strokes": float(target.n_strokes),
        **extra,
    }
    if strokes is not None:
        main = [s_ for s_ in strokes if s_["sheet"] == "main" and s_["inked"]]
        out["n_strokes"] = float(len(main))
        out["n_practice_strokes"] = float(sum(1 for s_ in strokes if s_["sheet"] == "practice" and s_["inked"]))
        out["n_dry_strokes"] = float(sum(1 for s_ in strokes if not s_["inked"]))
        cap = int(cfg.get("max_strokes", 10 ** 6))
        out["max_strokes"] = float(cap)
        out["stroke_count_ok"] = float(len(main) <= cap)
    return out


def score_paint(rgb: np.ndarray, alpha: np.ndarray, target: PaintTarget, strokes: list[dict] | None = None, cfg: dict | None = None) -> dict[str, float]:
    cfg = cfg or {}
    px_mm = target.sheet.px_m * 1000.0
    R = register_window_px(cfg, px_mm)
    rgb, alpha = np.asarray(rgb, np.float64), np.asarray(alpha)
    b = score_inset_px(cfg, px_mm)

    def at(dy_: int, dx_: int) -> dict[str, float]:
        if (dy_, dx_) == (0, 0) and b == 0:
            return _score_paint_at(rgb, alpha, target, strokes, cfg)
        st, sc, _ = _overlap_slices(rgb.shape, dy_, dx_, b)
        return _score_paint_at(rgb[sc], alpha[sc], _Overlap(target, st), strokes, cfg)

    base = at(0, 0)
    dy = dx = 0
    edge = False
    if R > 0:
        sig = float(cfg.get("blur_mm", 1.0)) / px_mm
        dy, dx, edge = register_paint(
            gaussian_filter(srgb_to_lab(rgb), (sig, sig, 0)),
            gaussian_filter(target.lab, (sig, sig, 0)),
            R,
        )
        if edge:
            dy = dx = 0
    m = dict(base) if (dy, dx) == (0, 0) else at(dy, dx)
    m.update(_register_fields(dy, dx, edge, px_mm, R, b))
    for k in ("de_mean", "de_p90", "ssim_L", "edge_corr", "paint_iou"):
        m[f"{k}_unregistered"] = base.get(k, 0.0)
    return m


def is_success_paint(m: dict[str, float], cfg: dict[str, Any]) -> bool:
    ok = bool(
        m.get("de_mean", 1e9) <= cfg["de_mean"]
        and m.get("de_p90", 1e9) <= cfg.get("de_p90", 1e9)
        and m.get("ssim_L", 0) >= cfg["ssim_L"]
        and m.get("paint_iou", 0) >= cfg["paint_iou"]
        and m.get("stroke_count_ok", 0) >= 1.0
    )
    ok = ok and all(m.get(k, 1e9) <= cfg[k] for k in PAINT_RULE_MAX if k in cfg)
    return bool(ok and all(m.get(k, -1e9) >= cfg[k] for k in PAINT_RULE_MIN if k in cfg))


def final_reward_paint(m: dict[str, float]) -> float:
    v = max(0.0, 1.0 - float(m.get("de_mean", 20.0)) / 20.0)
    n, cap = float(m.get("n_strokes", 0.0)), float(m.get("max_strokes", 1e9))
    return round(v * (min(1.0, cap / n) if n > cap else 1.0), 6)


# --------------------------------------------------------------------------- strict process rules (rcb_brush_strict.py)
def _path_mm(P: np.ndarray) -> float:
    return float(np.sum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1])))) * 1000.0 if len(P) > 1 else 0.0


def stroke_stats(strokes: list[dict], cur: dict | None = None, px_mm2: float = 0.0) -> list[tuple[float, float, float]]:
    out = []
    for s in list(strokes) + ([cur] if cur is not None else []):
        if s.get("sheet") != "main" or not s.get("inked"):
            continue
        P = np.asarray(s.get("samples", ()), np.float64).reshape(-1, 9)
        L = _path_mm(P)
        d = float(np.hypot(*(P[:, :2].max(0) - P[:, :2].min(0)))) * 1000.0 if len(P) > 1 else 0.0
        m = s.get("mask")
        if m is not None and np.size(m):
            own = float(np.count_nonzero(np.asarray(m) >= 128)) * px_mm2
        elif s.get("acc") is not None:
            own = float(np.count_nonzero(np.asarray(s["acc"]) >= 0.5)) * px_mm2
        else:
            own = 0.0
        out.append((L, d, own))
    return out


def marked_pieces(P: np.ndarray, min_w_mm: float, gap_mm: float) -> list[tuple[int, int]]:
    idx = np.flatnonzero(P[:, 3] >= min_w_mm / 1000.0) if len(P) else np.zeros(0, np.int64)
    if not len(idx):
        return []
    out, a, prev = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i != prev + 1 and _path_mm(P[prev : i + 1]) > gap_mm:
            out.append((a, prev + 1))
            a = i
        prev = i
    out.append((a, prev + 1))
    return out


def piece_stats(strokes: list[dict], cur: dict | None, cfg: dict[str, Any]) -> list[tuple[float, float]] | None:
    if not all(k in cfg for k in SPLIT_KEYS):
        return None
    out = []
    for s in list(strokes) + ([cur] if cur is not None else []):
        if s.get("sheet") != "main" or not s.get("inked"):
            continue
        P = np.asarray(s.get("samples", ()), np.float64).reshape(-1, 9)
        for a, b in marked_pieces(P, float(cfg["mark_min_width_mm"]), float(cfg["stroke_gap_mm"])):
            Q = P[a:b]
            d = float(np.hypot(*(Q[:, :2].max(0) - Q[:, :2].min(0)))) * 1000.0 if len(Q) > 1 else 0.0
            out.append((_path_mm(Q), d))
    return out


def counted_strokes(pieces: list[tuple[float, float]], cfg: dict[str, Any]) -> int:
    lim = float(cfg["max_stroke_path_mm"])
    return int(sum(max(1, math.ceil(L / lim - 1e-9)) for L, _ in pieces))


def process_metrics(
    stats: list[tuple[float, float, float]],
    cfg: dict[str, Any],
    marks: bool = True,
    pieces: list[tuple[float, float]] | None = None,
) -> dict[str, float]:
    L = np.asarray([x[0] for x in stats], np.float64)
    D = np.asarray([x[1] for x in stats], np.float64)
    A = np.asarray([x[2] for x in stats], np.float64)
    total = float(L.sum())
    m: dict[str, float] = {"path_mm": round(total, 2), "longest_stroke_mm": round(float(L.max()), 2) if len(L) else 0.0}
    if marks:
        m["mark_width_mm"] = round(float(A.sum()) / total, 4) if total > 0 else 0.0
    ok = True
    if "max_path_mm" in cfg and "min_mark_width_mm" in cfg:
        m["max_path_mm"], m["min_mark_width_mm"] = float(cfg["max_path_mm"]), float(cfg["min_mark_width_mm"])
        m["colour_in"] = float(total > m["max_path_mm"] and m.get("mark_width_mm", 0.0) < m["min_mark_width_mm"])
        ok = ok and not m["colour_in"]
    elif "max_path_mm" in cfg:
        m["max_path_mm"] = float(cfg["max_path_mm"])
        m["path_budget_ok"] = float(total <= m["max_path_mm"])
        ok = ok and bool(m["path_budget_ok"])
    if pieces is not None:
        L = np.asarray([x[0] for x in pieces], np.float64)
        D = np.asarray([x[1] for x in pieces], np.float64)
        n = counted_strokes(pieces, cfg)
        m["n_marked_pieces"] = float(len(pieces))
        m["n_strokes_counted"] = float(n)
        m["max_stroke_path_mm"] = float(cfg["max_stroke_path_mm"])
        m["longest_counted_stroke_mm"] = round(float(L.max()), 2) if len(L) else 0.0
        m["strokes_counted_ok"] = float(n <= int(cfg["max_strokes"]))
        ok = ok and bool(m["strokes_counted_ok"])
    ratio = L / np.maximum(D, float(cfg.get("scribble_min_mm", 10.0))) if len(L) else L
    m["scribble_max"] = round(float(ratio.max()), 4) if len(L) else 0.0
    if "max_scribble" in cfg:
        tot = float(L.sum())
        share = float(L[ratio > float(cfg["max_scribble"])].sum() / tot) if tot > 0 else 0.0
        m["scribble_share"] = round(share, 6)
        m["max_scribble"] = float(cfg["max_scribble"])
        m["max_scribble_share"] = float(cfg.get("max_scribble_share", 0.0))
        m["scribble_ok"] = float(share <= m["max_scribble_share"])
        ok = ok and bool(m["scribble_ok"])
    m["strict_ok"] = float(ok)
    return m


def apply_rules(
    m: dict[str, float],
    stats: list[tuple[float, float, float]],
    cfg: dict[str, Any],
    marks: bool = True,
    pieces: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = dict(m)
    pm = process_metrics(stats, cfg, marks, pieces)
    out.update(pm)
    image_ok = bool(m.get("success"))
    if "n_strokes_counted" in pm and "stroke_count_ok" in m:
        rule = is_success_paint if "paint_iou" in cfg else is_success
        image_ok = bool(rule({**m, "stroke_count_ok": 1.0}, cfg))
    out["image_success"] = bool(image_ok)
    out["image_final_reward"] = float(m.get("final_reward") or 0.0)
    out["strict_ok"] = bool(pm["strict_ok"])
    out["success"] = bool(image_ok and bool(pm["strict_ok"]))
    f = out["image_final_reward"]
    if (pm.get("colour_in") or pm.get("path_budget_ok") == 0.0) and pm["path_mm"] > pm["max_path_mm"] > 0:
        f *= pm["max_path_mm"] / pm["path_mm"]
    if not pm.get("scribble_ok", 1.0):
        f *= 1.0 - pm["scribble_share"]
    if "n_strokes_counted" in pm:
        cap, n_raw, n = float(cfg["max_strokes"]), float(m.get("n_strokes") or 0.0), pm["n_strokes_counted"]
        f *= min(1.0, cap / n if n > 0 else 1.0) / min(1.0, cap / n_raw if n_raw > 0 else 1.0)
    out["final_reward"] = round(f, 6)
    return out


def score_painter(painter, inst: dict[str, Any], truth) -> dict[str, Any]:
    """Score a live painter with RoboPaint's exact picture rule + strict process rules."""
    cfg = inst["target"]["success"]
    strokes = list(painter.strokes)
    cur = painter.cur
    cur_s = None
    if cur is not None:
        acc = cur.get("acc")
        bb = cur.get("bbox")
        cur_s = {
            "sheet": cur["sheet"],
            "inked": cur["inked"],
            "samples": cur["samples"],
            "acc": acc[bb[0] : bb[1], bb[2] : bb[3]] if (acc is not None and bb is not None) else None,
        }
        strokes = strokes + [
            {"sheet": cur["sheet"], "inked": cur["inked"], "mask_bbox": (0, 0), "mask": np.zeros((0, 0), np.uint8)}
        ]
    if inst["target"]["kind"] == "painting":
        m = score_paint(painter.display("main"), painter.display_ink("main"), truth, strokes, cfg=cfg)
        m["success"] = float(is_success_paint(m, cfg))
        m["final_reward"] = final_reward_paint(m)
    else:
        m = score_ink(painter.display_ink("main"), truth, strokes, cfg=cfg)
        m["success"] = float(is_success(m, cfg))
        m["final_reward"] = final_reward(m)
    px_mm2 = (float(painter.sheets["main"].px_m) * 1000.0) ** 2
    return apply_rules(
        m,
        stroke_stats(painter.strokes, cur_s, px_mm2),
        cfg,
        marks=inst["medium"] != "mypaint",
        pieces=piece_stats(painter.strokes, cur_s, cfg),
    )
