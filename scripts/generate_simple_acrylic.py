#!/usr/bin/env python3
"""Generate simple, progressive acrylic painting tasks for RoboPaint on MuJoCo YAM.

Each task uses the exact same `tanda/acrylic-03-paint` libmypaint 1.6.1 brush preset, sheet geometry
(227.18 mm square, 1024x1024), single-row paint plate, and strict PaintTarget grader as upstream RoboPaint,
with 4-5 vivid well-separated colours and 8-24 physically realised strokes so agents can iterate and solve
them cleanly in simulation.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from tasks.robopaint_engine import (
    TargetPicture,
    Wells,
    make_painter,
    sha16,
    sheets_from_inst,
)
from tasks.robopaint_score import PaintTarget, score_painter

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "tasks" / "robopaint_data"
TEMPLATE_INST = DATA_DIR / "acrylic-sunflowers-i00" / "instance.json"
TIP_DOWN_R = np.diag([1.0, -1.0, -1.0])
PAPER_Z = 0.02
PLATE_CENTER = (-0.10, 0.150)
PLATE_HALF = (0.100, 0.022, 0.003)


def _hex_rgb(hx: str) -> list[float]:
    h = hx.lstrip("#")
    return [round(int(h[i : i + 2], 16) / 255.0, 6) for i in (0, 2, 4)]


def _build_single_row_wells(wells: list[tuple[str, str]], radius_m: float = 0.014, spacing: float = 0.038) -> dict[str, Any]:
    """Place 3..5 large circular paint wells in a single row along x on the left (+y) plate."""
    n = len(wells)
    hx, hy, hz = PLATE_HALF
    top = PAPER_Z + 2.0 * hz
    ws = []
    for i, (name, col_hex) in enumerate(wells):
        x = PLATE_CENTER[0] + (i - (n - 1) / 2.0) * spacing
        ws.append(
            {
                "name": name,
                "hex": col_hex,
                "rgb": _hex_rgb(col_hex),
                "center_xy": [round(float(x), 6), round(float(PLATE_CENTER[1]), 6)],
                "radius_m": float(radius_m),
            }
        )
    return {
        "plate_center_xy": [float(PLATE_CENTER[0]), float(PLATE_CENTER[1])],
        "plate_half_size": [float(hx), float(hy), float(hz)],
        "plate_top_z": round(float(top), 6),
        "surface_z": round(float(top + 0.002), 6),
        "wells": ws,
        "rule": (
            "a tip inside a well's circle and below the paint surface loads that paint on a fresh brush "
            "(the previous paint is gone: no mixing on the palette, no depletion); the brush starts dry"
        ),
    }


def _mm_to_world(X_mm: float, Y_mm: float, sh) -> tuple[float, float]:
    """Paper millimetres (X right = -world y, Y toward robot = -world x, origin at far-left corner) -> world xy."""
    x = sh.center[0] + sh.size_x / 2.0 - Y_mm / 1000.0
    y = sh.center[1] + sh.size_y / 2.0 - X_mm / 1000.0
    return float(x), float(y)


def _line_pts(x0: float, y0: float, x1: float, y1: float, p0: float, p1: float | None = None, step_mm: float = 2.0):
    p1 = p0 if p1 is None else p1
    dist = math.hypot(x1 - x0, y1 - y0)
    n = max(6, int(math.ceil(dist / step_mm)) + 1)
    t = np.linspace(0.0, 1.0, n)
    xs = x0 + (x1 - x0) * t
    ys = y0 + (y1 - y0) * t
    ps = p0 + (p1 - p0) * t
    return list(zip(xs.tolist(), ys.tolist(), ps.tolist()))


def _arc_pts(cx: float, cy: float, rx: float, ry: float, a0_deg: float, a1_deg: float, press_mm: float, step_mm: float = 2.0):
    rad0, rad1 = math.radians(a0_deg), math.radians(a1_deg)
    arc_len = abs(rad1 - rad0) * max(rx, ry)
    n = max(12, int(math.ceil(arc_len / step_mm)) + 1)
    ang = np.linspace(rad0, rad1, n)
    xs = cx + rx * np.cos(ang)
    ys = cy + ry * np.sin(ang)
    # Slight smooth ramp at ends for painterly taper
    t = np.linspace(0.0, 1.0, n)
    taper = np.minimum(1.0, np.minimum(t / 0.08, (1.0 - t) / 0.08))
    ps = press_mm * (0.75 + 0.25 * taper)
    return list(zip(xs.tolist(), ys.tolist(), ps.tolist()))


def _quad_pts(p0, p1, p2, press0: float, press1: float | None = None, press2: float | None = None, step_mm: float = 2.0):
    """Quadratic Bezier in paper mm with smooth pressure profile."""
    press1 = press0 if press1 is None else press1
    press2 = press0 if press2 is None else press2
    approx = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) + math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    n = max(12, int(math.ceil(approx / step_mm)) + 1)
    t = np.linspace(0.0, 1.0, n)
    u = 1.0 - t
    xs = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
    ys = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
    ps = u * u * press0 + 2 * u * t * press1 + t * t * press2
    return list(zip(xs.tolist(), ys.tolist(), ps.tolist()))


def _disc_strokes(cx: float, cy: float, r_mm: float, press_mm: float = 13.5, spacing_mm: float = 12.0) -> list[list[tuple[float, float, float]]]:
    """Fill a clean painted circle using semicircular rim sweeps + inner bars (every stroke L/diag <= 1.6 < 2.5)."""
    strokes = []
    if r_mm <= 10.0:
        strokes.append(_line_pts(cx - r_mm * 0.45, cy, cx + r_mm * 0.45, cy, press_mm, press_mm, step_mm=1.2))
        return strokes
    # Two clean semicircles form a smooth round perimeter without violating max_scribble (pi/2 = 1.57 < 2.5)
    rim_r = max(4.0, r_mm - 9.0)
    strokes.append(_arc_pts(cx, cy, rim_r, rim_r, -5.0, 185.0, press_mm))
    strokes.append(_arc_pts(cx, cy, rim_r, rim_r, 175.0, 365.0, press_mm))
    # Fill center if radius is larger than a single rim stroke covers
    inner_r = r_mm - 16.0
    if inner_r > 2.0:
        n_rows = max(1, int(math.ceil(2.0 * inner_r / spacing_mm)))
        ys = np.linspace(cy - inner_r * 0.65, cy + inner_r * 0.65, n_rows) if n_rows > 1 else [cy]
        for y in ys:
            half = math.sqrt(max(4.0, inner_r * inner_r - (y - cy) ** 2))
            strokes.append(_line_pts(cx - half, float(y), cx + half, float(y), press_mm, press_mm))
    return strokes


def _rect_strokes(x0: float, y0: float, x1: float, y1: float, press_mm: float = 14.0, spacing_mm: float = 14.0, horizontal: bool = True):
    """Fill a rectangle with clean parallel sweeps."""
    strokes = []
    inset = 8.0
    if horizontal:
        n = max(1, int(math.ceil(max(1.0, (y1 - y0) - 2 * inset) / spacing_mm)) + 1)
        ys = np.linspace(y0 + inset, y1 - inset, n) if n > 1 else [(y0 + y1) / 2.0]
        for y in ys:
            strokes.append(_line_pts(x0 + inset, float(y), x1 - inset, float(y), press_mm, press_mm))
    else:
        n = max(1, int(math.ceil(max(1.0, (x1 - x0) - 2 * inset) / spacing_mm)) + 1)
        xs = np.linspace(x0 + inset, x1 - inset, n) if n > 1 else [(x0 + x1) / 2.0]
        for x in xs:
            strokes.append(_line_pts(float(x), y0 + inset, float(x), y1 - inset, press_mm, press_mm))
    return strokes


def _paint_recipe(painter, recipe: list[tuple[str, list[tuple[float, float, float]]]]) -> None:
    """Execute a list of (well_name, [(X_mm, Y_mm, press_mm), ...]) strokes cleanly on the main sheet."""
    sh = painter.sheets["main"]
    well_idx = {n: i for i, n in enumerate(painter.wells.names)}
    last_well = None
    hover_z = sh.z + 0.04
    for wname, pts in recipe:
        if wname != last_well:
            wi = well_idx[wname]
            wx, wy = painter.wells.xy[wi]
            painter.sample(np.array([wx, wy, painter.wells.surface_z + 0.03]), TIP_DOWN_R)
            painter.sample(np.array([wx, wy, painter.wells.surface_z - 0.002]), TIP_DOWN_R)
            painter.sample(np.array([wx, wy, painter.wells.surface_z + 0.03]), TIP_DOWN_R)
            last_well = wname
        x0, y0 = _mm_to_world(pts[0][0], pts[0][1], sh)
        painter.sample(np.array([x0, y0, hover_z]), TIP_DOWN_R)
        for X_mm, Y_mm, press_mm in pts:
            wx, wy = _mm_to_world(X_mm, Y_mm, sh)
            painter.sample(np.array([wx, wy, sh.z - press_mm / 1000.0]), TIP_DOWN_R)
        xl, yl = _mm_to_world(pts[-1][0], pts[-1][1], sh)
        painter.sample(np.array([xl, yl, hover_z]), TIP_DOWN_R)
    painter.finish()


def _compute_regions(rgb_u8: np.ndarray, alpha_u8: np.ndarray, wells_rgb: list[list[float]], min_px: int = 120) -> np.ndarray:
    """Label connected painted regions by nearest palette colour (uint16, 0=background)."""
    mask = alpha_u8 >= 128
    if not mask.any():
        return np.zeros(alpha_u8.shape, dtype=np.uint16)
    pal = np.asarray(wells_rgb, dtype=np.float32) * 255.0
    rgb_f = rgb_u8.astype(np.float32)
    dists = np.sum((rgb_f[..., None, :] - pal[None, None, :, :]) ** 2, axis=-1)
    nearest = np.argmin(dists, axis=-1)
    regions = np.zeros(alpha_u8.shape, dtype=np.uint16)
    next_id = 1
    for k in range(len(pal)):
        lbl, n = ndimage.label(mask & (nearest == k))
        if n == 0:
            continue
        counts = np.bincount(lbl.ravel())
        for cid in range(1, n + 1):
            if counts[cid] >= min_px:
                regions[lbl == cid] = next_id
                next_id += 1
    return regions


def _specs() -> list[dict[str, Any]]:
    # 1. Rainbow & Sun (4 colours, ~8 strokes) — easiest acrylic starter
    rainbow_recipe = [
        ("red", _arc_pts(113.6, 178.0, 84.0, 84.0, 198.0, 342.0, 13.5)),
        ("yellow", _arc_pts(113.6, 178.0, 67.0, 67.0, 198.0, 342.0, 13.5)),
        ("green", _arc_pts(113.6, 178.0, 50.0, 50.0, 198.0, 342.0, 13.0)),
        ("blue", _arc_pts(113.6, 178.0, 34.0, 34.0, 198.0, 342.0, 12.5)),
        # Small bright sun in upper-right corner (2 short sweeps)
        *[("yellow", st) for st in _disc_strokes(186.0, 44.0, 17.0, press_mm=12.5, spacing_mm=10.0)],
        # Calm horizontal baseline stripe under the rainbow
        ("blue", _line_pts(26.0, 188.0, 201.0, 188.0, 11.5, 11.5)),
    ]

    # 2. Tulip (4 colours, ~10 strokes) — curved botanical shapes + layering on clean paper
    tulip_recipe = [
        # Main stem (curved gracefully upward from bottom)
        ("stem_dark", _quad_pts((114.0, 205.0), (108.0, 155.0), (114.0, 108.0), 8.5, 9.5, 8.0)),
        # Left & right leaves (sweeping upward arcs)
        ("leaf_green", _quad_pts((111.0, 188.0), (74.0, 166.0), (50.0, 130.0), 11.0, 13.5, 6.5)),
        ("leaf_green", _quad_pts((111.0, 192.0), (80.0, 180.0), (56.0, 142.0), 10.0, 12.5, 6.0)),
        ("leaf_green", _quad_pts((114.0, 186.0), (154.0, 164.0), (178.0, 128.0), 11.0, 13.5, 6.5)),
        ("leaf_green", _quad_pts((114.0, 190.0), (148.0, 178.0), (172.0, 140.0), 10.0, 12.5, 6.0)),
        # Tulip cup: lush overlapping left/right/center petals + rounded base
        ("crimson", _quad_pts((114.0, 114.0), (80.0, 96.0), (92.0, 44.0), 13.0, 14.4, 10.5)),
        ("crimson", _quad_pts((114.0, 114.0), (148.0, 96.0), (136.0, 44.0), 13.0, 14.4, 10.5)),
        ("crimson", _quad_pts((114.0, 114.0), (114.0, 74.0), (114.0, 36.0), 14.2, 14.5, 11.5)),
        ("crimson", _quad_pts((96.0, 98.0), (114.0, 116.0), (132.0, 98.0), 13.0, 14.2, 13.0)),
        # Warm golden highlight nestled in the bloom
        ("warm_yellow", _quad_pts((114.0, 90.0), (114.0, 74.0), (114.0, 58.0), 9.0, 10.5, 8.0)),
    ]

    # 3. Bauhaus Geometric Composition (4 colours, ~14 strokes) — blocks, circle, and crisp black axes
    bauhaus_recipe = [
        # Warm ochre vertical rectangle on upper-left
        *[("ochre_yellow", st) for st in _rect_strokes(26.0, 26.0, 96.0, 140.0, press_mm=14.0, spacing_mm=15.0, horizontal=False)],
        # Deep cobalt filled circle on middle-right
        *[("cobalt_blue", st) for st in _disc_strokes(158.0, 94.0, 38.0, press_mm=14.0, spacing_mm=13.5)],
        # Vermilion horizontal bar along lower section
        *[("vermilion", st) for st in _rect_strokes(44.0, 158.0, 198.0, 196.0, press_mm=14.0, spacing_mm=14.0, horizontal=True)],
        # Two crisp charcoal structural lines (vertical + horizontal)
        ("charcoal", _line_pts(108.0, 22.0, 108.0, 204.0, 8.5, 8.5)),
        ("charcoal", _line_pts(22.0, 148.0, 204.0, 148.0, 8.5, 8.5)),
    ]

    # 4. Minimalist Sunrise over Sea (5 colours, ~22 strokes) — full-canvas layered acrylic landscape
    sunrise_recipe = [
        # Upper sky: soft blue top -> warm peach horizon
        *[("sky_blue", st) for st in _rect_strokes(10.0, 10.0, 217.0, 76.0, press_mm=14.5, spacing_mm=15.0, horizontal=True)],
        *[("peach_glow", st) for st in _rect_strokes(10.0, 68.0, 217.0, 120.0, press_mm=14.5, spacing_mm=14.5, horizontal=True)],
        # Rising coral-gold sun resting on horizon
        *[("sun_coral", st) for st in _disc_strokes(113.6, 104.0, 26.0, press_mm=13.5, spacing_mm=11.0)],
        # Lower sea: deep cobalt blue
        *[("sea_blue", st) for st in _rect_strokes(10.0, 118.0, 217.0, 217.0, press_mm=14.5, spacing_mm=15.0, horizontal=True)],
        # Three sunlit golden reflection strokes tapering down the water
        ("gold_reflect", _line_pts(76.0, 136.0, 151.0, 136.0, 9.5, 9.5)),
        ("gold_reflect", _line_pts(88.0, 158.0, 139.0, 158.0, 8.5, 8.5)),
        ("gold_reflect", _line_pts(98.0, 180.0, 129.0, 180.0, 7.5, 7.5)),
    ]

    return [
        {
            "slug": "acrylic-rainbow-i00",
            "task": "robopaint_acrylic_rainbow",
            "name": "rainbow",
            "description": "Minimalist four-colour acrylic rainbow with a golden sun and blue baseline on paper",
            "wells": [
                ("red", "#d93b34"),
                ("yellow", "#f0c238"),
                ("green", "#36944e"),
                ("blue", "#2b63b8"),
            ],
            "recipe": rainbow_recipe,
            "paint_iou": 0.80,
            "de_mean": 6.0,
            "de_p90": 18.0,
            "ssim_L": 0.85,
            "edge_corr": 0.65,
        },
        {
            "slug": "acrylic-tulip-i00",
            "task": "robopaint_acrylic_tulip",
            "name": "tulip",
            "description": "Minimalist four-colour acrylic red tulip with green leaves and warm yellow centre on paper",
            "wells": [
                ("stem_dark", "#245c34"),
                ("leaf_green", "#3d9448"),
                ("crimson", "#d63638"),
                ("warm_yellow", "#f2c94c"),
            ],
            "recipe": tulip_recipe,
            "paint_iou": 0.80,
            "de_mean": 6.0,
            "de_p90": 18.0,
            "ssim_L": 0.85,
            "edge_corr": 0.65,
        },
        {
            "slug": "acrylic-bauhaus-i00",
            "task": "robopaint_acrylic_bauhaus",
            "name": "bauhaus",
            "description": "Minimalist four-colour Bauhaus geometric acrylic composition (ochre block, cobalt circle, vermilion bar, charcoal axes)",
            "wells": [
                ("ochre_yellow", "#eab63e"),
                ("cobalt_blue", "#2457a7"),
                ("vermilion", "#d94330"),
                ("charcoal", "#26262a"),
            ],
            "recipe": bauhaus_recipe,
            "paint_iou": 0.82,
            "de_mean": 6.0,
            "de_p90": 18.0,
            "ssim_L": 0.85,
            "edge_corr": 0.65,
        },
        {
            "slug": "acrylic-sunrise-i00",
            "task": "robopaint_acrylic_sunrise",
            "name": "sunrise",
            "description": "Minimalist five-colour acrylic sunrise over sea (blue/peach sky, coral sun, cobalt sea, gold reflections)",
            "wells": [
                ("sky_blue", "#7ab3e0"),
                ("peach_glow", "#f4b183"),
                ("sun_coral", "#e85434"),
                ("sea_blue", "#1e4d8c"),
                ("gold_reflect", "#f7d154"),
            ],
            "recipe": sunrise_recipe,
            "paint_iou": 0.88,
            "de_mean": 5.5,
            "de_p90": 16.0,
            "ssim_L": 0.86,
            "edge_corr": 0.65,
        },
    ]


def main() -> None:
    template = json.load(open(TEMPLATE_INST, encoding="utf-8"))
    for spec in _specs():
        out_dir = DATA_DIR / spec["slug"]
        out_dir.mkdir(parents=True, exist_ok=True)

        inst = copy.deepcopy(template)
        inst["task"] = spec["task"]
        inst["family"] = "robopaint_acrylic_simple"
        inst["wells"] = _build_single_row_wells(spec["wells"])

        # Paint the reference picture with the exact libmypaint brush engine
        sheets = sheets_from_inst(inst)
        painter = make_painter(inst, sheets, Wells(inst["wells"]))
        try:
            _paint_recipe(painter, spec["recipe"])
            rgb_u8 = painter.display_u8("main")
            alpha_u8 = np.round(np.clip(painter.display_ink("main"), 0.0, 1.0) * 255.0).astype(np.uint8)
            regions = _compute_regions(rgb_u8, alpha_u8, [w["rgb"] for w in inst["wells"]["wells"]])

            main_strokes = [s for s in painter.strokes if s["sheet"] == "main" and s["inked"]]
            n_target_strokes = len(main_strokes)
            target_path_mm = sum(float(s["length_mm"]) for s in main_strokes)
            px_mm = sheets["main"].px_m * 1000.0
            area_mm2 = round(float((alpha_u8 >= 128).sum()) * px_mm * px_mm, 1)

            # Write target.png and truth_alpha.npz
            tgt_path = out_dir / "target.png"
            alpha_path = out_dir / "truth_alpha.npz"
            Image.fromarray(rgb_u8).save(tgt_path)
            np.savez_compressed(alpha_path, alpha=alpha_u8, regions=regions)

            truth_sha = sha16(rgb_u8.tobytes(), alpha_u8.tobytes(), regions.astype(np.uint16).tobytes())
            max_strokes = max(n_target_strokes + 8, int(math.ceil(n_target_strokes * 1.6)))
            max_path_mm = float(max(2000, int(math.ceil(target_path_mm * 1.8 / 100.0)) * 100))

            inst["target"] = {
                "kind": "painting",
                "image": "target.png",
                "success": {
                    "de_mean": float(spec["de_mean"]),
                    "de_p90": float(spec["de_p90"]),
                    "ssim_L": float(spec["ssim_L"]),
                    "edge_corr": float(spec["edge_corr"]),
                    "paint_iou": float(spec["paint_iou"]),
                    "blur_mm": 1.0,
                    "register_mm": 5.0,
                    "max_strokes": max_strokes,
                    "max_path_mm": max_path_mm,
                    "max_scribble": 2.5,
                    "max_scribble_share": 0.1,
                    "scribble_min_mm": 10.0,
                },
                "truth_sha": truth_sha,
            }
            inst["truth"] = {
                "name": spec["name"],
                "alpha": "truth_alpha.npz",
                "n_strokes": n_target_strokes,
                "source": f"Original simple acrylic exemplar painted by scripts/generate_simple_acrylic.py ({spec['description']})",
                "license": "CC0-1.0",
                "area_mm2": area_mm2,
            }
            inst["instance_sha"] = sha16(
                json.dumps({k: v for k, v in inst.items() if k != "instance_sha"}, sort_keys=True).encode()
            )
            with open(out_dir / "instance.json", "w", encoding="utf-8") as f:
                json.dump(inst, f, indent=2)
            with open(out_dir / "NOTICE-exemplar.md", "w", encoding="utf-8") as f:
                f.write(
                    f"# {spec['task']}\n\n"
                    f"{spec['description']}.\n\n"
                    f"Generated deterministically via `scripts/generate_simple_acrylic.py` using the `tanda/acrylic-03-paint` "
                    f"libmypaint brush preset. Released under CC0-1.0.\n"
                )

            # Self-verify: re-score the painted canvas against its own PaintTarget!
            truth = PaintTarget(inst["truth"], sheets["main"], str(out_dir), TargetPicture(str(tgt_path)))
            assert truth.sha == truth_sha
            res = score_painter(painter, inst, truth)
            assert res["success"] is True and res["strict_ok"] is True, f"{spec['slug']} self-check failed: {res}"
            print(
                f"{spec['slug']:22s} task={spec['task']:28s} "
                f"wells={len(spec['wells'])} strokes={n_target_strokes:2d}/{max_strokes:2d} "
                f"path={target_path_mm:6.0f}/{max_path_mm:6.0f}mm regions={int(regions.max()):2d} "
                f"area={area_mm2:7.1f}mm2 sha={truth_sha} self_ok={res['success']}"
            )
        finally:
            painter.close()


if __name__ == "__main__":
    main()
