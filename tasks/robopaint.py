"""RoboPaint tasks ported to the MuJoCo bimanual YAM station (`tasks/robopaint_data/<slug>/`).

Source: Embodied First Exam (github.com/mll-lab-nu/embodied-first-exam @ 3407d5f7, MIT License) +
public target exemplars from MLL-Lab/embodied-first-exam-public @ 5618643e.

Layout in YAM world frame (origin midway between bases on the table top z=0, +x forward, +y left, +z up;
left base at y=+0.305, right base at y=-0.305):
  - Every upstream RoboPaint instance's sheets and ink/paint wells are rigidly translated by
    YAM_SHIFT = (+0.38, -0.28, 0.0) so the main sheet sits directly in front of the right arm at (0.28, -0.28, 0.02),
    the practice sheet lies to its right (-y) and the ink stone / paint plate to its left (+y).
  - The right arm carries the brush/pen rigidly mounted along tcp_right +z (rigid colliding handle + collision-free
    tuft/nib of length bristle_m). All sheet dimensions (227.18 mm), pixel scale (0.2219 mm/px), brush dynamics
    (sampled at 100 Hz), and strict grading thresholds remain identical to upstream RoboPaint.
  - Nothing privileged (glyph outlines, truth_alpha, brush width model, sheet/well world coordinates, or live score)
    reaches the agent: the agent receives target.png in its workspace, calibrated RGB-D cameras (including overhead
    canvas_cam / practice_cam and grazing side_cam), and the public RoboPaint spec on r.description["robopaint"].
"""
from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from robotd.core.kinematics import Kinematics
from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station.description import description as yam_description
from tasks import Task
from tasks.robopaint_engine import (
    DRY_TUFT_RGB,
    PAPER_RGB,
    TargetPicture,
    Wells,
    make_painter,
    sheets_from_inst,
    srgb_to_linear,
    translate_instance,
)
from tasks.robopaint_score import load_truth, score_painter

EFE_COMMIT = "3407d5f731a3a2ba8d5db337af41fb8456ae6dec"
HF_REVISION = "5618643e18fdb74af477382e44197aa9a9c9e041"

# Pure rigid translation from upstream RoboPaint Panda world (-0.10, 0.00, 0.02) into YAM right-arm workspace.
# Verified 100% IK reachable across all 43 upstream layouts (calligraphy, mypaint, pointed_pen) from full press to lift.
YAM_SHIFT = (0.38, -0.28, 0.0)
PAINT_ARM = "right"
HANDLE_BELOW_TCP_M = 0.030
TIP_DOWN_R = np.diag([1.0, -1.0, -1.0])

DATA_DIR = Path(__file__).resolve().parent / "robopaint_data"

_PROCESS_RULE_KEYS = (
    "max_strokes",
    "max_path_mm",
    "min_mark_width_mm",
    "stroke_gap_mm",
    "mark_min_width_mm",
    "max_stroke_path_mm",
    "max_scribble",
    "max_scribble_share",
    "scribble_min_mm",
)


def _data_roots() -> list[Path]:
    roots = []
    extra = os.environ.get("ROBOPAINT_DATA_DIR")
    if extra:
        roots.append(Path(extra))
    roots.append(DATA_DIR)
    return roots


@functools.lru_cache(maxsize=64)
def _load_raw_instance(task_dir: str) -> dict[str, Any]:
    with open(os.path.join(task_dir, "instance.json"), encoding="utf-8") as f:
        return json.load(f)


def _yam_instance(task_dir: str) -> dict[str, Any]:
    return translate_instance(_load_raw_instance(task_dir), *YAM_SHIFT)


@functools.lru_cache(maxsize=64)
def _load_truth_cached(task_dir: str):
    inst = _yam_instance(task_dir)
    sheets = sheets_from_inst(inst)
    pic = TargetPicture(os.path.join(task_dir, inst["target"].get("image", "target.png")))
    return load_truth(inst, sheets["main"], task_dir, pic)


def _make_tool(inst: dict[str, Any]) -> S.ArmTool:
    br = inst["brush"]
    nib_w = br.get("nib_width_m") or br.get("visual_w_m")
    tuft_rgb = (0.62, 0.62, 0.66) if inst["medium"] in ("broad_nib", "pointed_pen") else DRY_TUFT_RGB
    return S.ArmTool(
        arm=PAINT_ARM,
        handle_below_tcp_m=HANDLE_BELOW_TCP_M,
        bristle_m=float(br["bristle_m"]),
        bristle_r=float(br["bristle_r"]),
        nib_w_m=float(nib_w) if nib_w else None,
        tuft_rgba=(*tuft_rgb, 1.0),
    )


@functools.lru_cache(maxsize=16)
def _start_q_for_tool(bristle_m: float, main_cx: float, main_cy: float, paper_z: float) -> tuple[float, ...]:
    """Compute a clean right-arm start pose: brush vertical, tip hovering 6 cm above the back edge of the sheet."""
    m = S.kinematic_model()
    desc = yam_description()
    all_j = [j for a in S.ARMS for j in desc["arm_joints"][a] + [desc["finger_joint"][a]]]
    kin = Kinematics(m, desc["arm_joints"], desc["tcp_sites"], all_j)
    tool = S.ArmTool(arm=PAINT_ARM, handle_below_tcp_m=HANDLE_BELOW_TCP_M, bristle_m=bristle_m)
    T = np.eye(4)
    T[:3, :3] = TIP_DOWN_R
    # Hover near the rear gap between main and practice sheets so both canvas_cam and practice_cam start 100% clear
    T[:3, 3] = [main_cx - 0.14, main_cy - 0.11, paper_z + 0.10]
    q, ok, _ = kin.ik(PAINT_ARM, T, S.READY_Q[PAINT_ARM], tcp=tool.tcp_offset(), restarts=4)
    if not ok:
        return tuple(float(v) for v in S.READY_Q[PAINT_ARM])
    return tuple(float(v) for v in q)


def _extra_cameras(sheets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cams: dict[str, dict[str, Any]] = {}
    main = sheets["main"]
    cx, cy, z = main.center[0], main.center[1], main.z
    cams["canvas_cam"] = {
        "position_m": (cx, cy, z + 0.60),
        "look_at_m": (cx, cy, z),
        "up_hint": (1.0, 0.0, 0.0),
        "fovy_deg": math.degrees(0.43),
        "size_px": (1024, 1024),
        "description": "static overhead over the main sheet (1024x1024, image top=+x far edge, image left=+y)",
    }
    if "practice" in sheets:
        pr = sheets["practice"]
        px_, py_, pz = pr.center[0], pr.center[1], pr.z
        fov = 2.0 * math.atan((pr.size_x / 2.0 + 0.012) / 0.45)
        cams["practice_cam"] = {
            "position_m": (px_, py_, pz + 0.45),
            "look_at_m": (px_, py_, pz),
            "up_hint": (1.0, 0.0, 0.0),
            "fovy_deg": math.degrees(fov),
            "size_px": (512, 1024),
            "description": "static overhead over the practice sheet (512x1024, image top=+x, image left=+y)",
        }
    cams["side_cam"] = {
        "position_m": (cx, cy - 0.42, z + 0.05),
        "look_at_m": (cx, cy, z),
        "up_hint": (0.0, 0.0, 1.0),
        "fovy_deg": math.degrees(0.9),
        "size_px": (640, 360),
        "description": "static low grazing view from the right (-y) showing brush height above the paper",
    }
    return cams


def _tool_public_desc(inst: dict[str, Any], tool: S.ArmTool) -> dict[str, Any]:
    br = inst["brush"]
    med = inst["medium"]
    base = {
        "arm": tool.arm,
        "tcp_offset": np.round(tool.tcp_offset(), 6).tolist(),
        "tip_down_R": TIP_DOWN_R.tolist(),
        "handle_stop_depth_m": float(br["bristle_m"]),
        "hold": "vertical (tool +z straight down; tip_down_R = diag(1, -1, -1))",
    }
    if med == "calligraphy":
        return {**base, "kind": "Chinese calligraphy brush (rigid handle + soft hair tuft)", "tuft_length_m": float(br["bristle_m"])}
    if med == "mypaint":
        return {**base, "kind": "paint brush (rigid handle + soft hair tuft)", "tuft_length_m": float(br["bristle_m"])}
    if med == "pointed_pen":
        return {
            **base,
            "kind": "pointed flexible dip pen (split steel nib; tines spread along tool y axis)",
            "hairline_m": float(br["hairline_m"]),
            "max_width_m": float(br["max_width_m"]),
        }
    if med == "broad_nib":
        return {
            **base,
            "kind": "broad-edge chisel dip pen (writing edge along tool y axis)",
            "nib_width_m": float(br["nib_width_m"]),
        }
    return {**base, "kind": med}


def _public_spec(inst: dict[str, Any], sheets: dict[str, Any], tool: S.ArmTool) -> dict[str, Any]:
    """Strictly public static task facts (no world positions of sheets/wells, no brush formula, no target truth)."""
    med = inst["medium"]
    word = "paint" if med == "mypaint" else "ink"
    main = sheets["main"]
    succ = inst["target"]["success"]
    where = ("center_xy", "surface_z")
    return {
        "task": inst["task"],
        "medium": med,
        "arm": tool.arm,
        "tool": _tool_public_desc(inst, tool),
        "sheets": {
            n: {
                **{k: v for k, v in sh.facts().items() if k not in where},
                "scored": n == "main",
                "note": "scored" if n == "main" else "for test strokes: never scored, never counted",
            }
            for n, sh in sheets.items()
        },
        "paper_frame": (
            "each sheet is axis-aligned; its millimetres: X to the robot's right (-world y), "
            "Y towards the robot (-world x), origin at the sheet's far-left corner (+x, +y)"
        ),
        "target_image": {
            "file": "target.png",
            "size_px": [main.rows, main.cols],
            "covers": "the whole main sheet",
            "mm_per_px": round(main.px_m * 1000.0, 6),
            "pixel_to_paper_mm": "pixel (col u, row v) from top-left: X = (u + 0.5) * mm_per_px, Y = (v + 0.5) * mm_per_px",
            "orientation": "row 0 = far edge (+x), col 0 = left edge (+y), matching canvas_cam",
        },
        "strokes": {
            "max_strokes_on_main_sheet": int(succ["max_strokes"]),
            "stroke": f"one continuous contact of the {word}-loaded tip with the main sheet (tip below its surface)",
            "practice_sheet": "strokes there are never scored and never counted",
        },
        "wells": {
            "wells": [{k: w[k] for k in ("name", "hex", "rgb", "radius_m")} for w in inst["wells"]["wells"]],
            "plate_half_size_m": list(inst["wells"]["plate_half_size"]),
            "rule": inst["wells"]["rule"],
        },
        "brush_starts": f"dry (no {word}: dip in a well first; the tuft changes colour on camera when loaded)",
        "process_rules": {k: succ[k] for k in _PROCESS_RULE_KEYS if k in succ},
    }


def _instruction(inst: dict[str, Any]) -> str:
    med = inst["medium"]
    succ = inst["target"]["success"]
    max_strokes = int(succ["max_strokes"])
    bristle_mm = float(inst["brush"]["bristle_m"]) * 1000.0
    n_wells = len(inst["wells"]["wells"])
    word = "paint" if med == "mypaint" else "ink"

    if med == "mypaint":
        goal_line = (
            f"Copy the painting in `target.png` onto the main paper sheet using the paint brush mounted on the right arm, "
            f"in at most {max_strokes} painted strokes."
        )
        well_line = (
            f"There are {n_wells} premixed paint wells on a rigid plate to the left (+y) of the main sheet "
            f"(see `r.description['robopaint']['wells']['wells']` for their names, colours and radii). "
            f"Dip the brush tip inside a well below the paint surface to load that colour (previous paint is replaced, "
            f"no depletion)."
        )
        rules_lines = (
            f"- Paint path budget: total pressed path on the main sheet `path_mm <= {succ['max_path_mm']:.0f} mm`.\n"
            f"- Sweeps only: at most {succ['max_scribble_share'] * 100:.0f}% of `path_mm` may lie in strokes whose "
            f"length exceeds {succ['max_scribble']:.1f}x their bounding-box diagonal (no zigzag, serpentine or spiral fills)."
        )
    else:
        chars = inst.get("truth", {}).get("characters") or inst.get("truth", {}).get("character") or inst.get("truth", {}).get("word")
        subject = f" (`{chars}`)" if chars else ""
        tool_name = "Chinese calligraphy brush" if med == "calligraphy" else "pointed dip pen"
        goal_line = (
            f"Copy the exemplar{subject} in `target.png` onto the main paper sheet using the {tool_name} mounted on the "
            f"right arm, in at most {max_strokes} strokes."
        )
        well_line = (
            "The ink stone lies on a rigid plate to the left (+y) of the main sheet. Dip the tip inside its circle "
            "below the ink surface to load ink and restore the brush (the brush starts dry and never runs dry once dipped)."
        )
        parts = []
        if "max_path_mm" in succ and "min_mark_width_mm" in succ:
            parts.append(
                f"- No colouring in: `path_mm > {succ['max_path_mm']:.0f} mm` combined with average mark width "
                f"`mark_width_mm < {succ['min_mark_width_mm']:.2f} mm` fails."
            )
        if "max_stroke_path_mm" in succ:
            parts.append(
                f"- Stroke counting: a contact moving > {succ['stroke_gap_mm']:.0f} mm without marking splits into "
                f"separate strokes, and a stroke longer than {succ['max_stroke_path_mm']:.0f} mm counts as multiple strokes."
            )
        if "max_scribble" in succ:
            parts.append(
                f"- Sweeps only: at most {succ['max_scribble_share'] * 100:.0f}% of marked path may have "
                f"length > {succ['max_scribble']:.0f}x bounding-box diagonal (no zigzag/spiral fills)."
            )
        rules_lines = "\n".join(parts)

    return (
        f"{goal_line}\n\n"
        f"Setup & tool:\n"
        f"- The brush/pen is rigidly mounted to the `right` arm. Pass `tcp=np.array(r.description['robopaint']['tool']['tcp_offset'])` "
        f"to `r.move`, `r.ik` and `r.reachable` so poses control the brush tip directly (`tip_down_R = diag(1, -1, -1)` points "
        f"the tool straight down). The rigid handle hits the board when the tip is {bristle_mm:.0f} mm below the paper surface; "
        f"the tuft itself has no collision so pressing 0–{bristle_mm:.0f} mm below the paper controls mark width/pressure.\n"
        f"- One episode, no reset: {word} on the paper is permanent. Use the practice sheet on the right (-y) of the main sheet "
        f"for test strokes to learn how press depth and speed map to mark width (practice strokes are never scored or counted).\n"
        f"- {well_line}\n"
        f"- Target & cameras: `target.png` (1024x1024 RGB, 0.2219 mm/px) covers the main sheet with the exact same orientation "
        f"as `canvas_cam` (row 0 = +x far edge, col 0 = +y left edge). Use calibrated RGB-D cameras (`canvas_cam`, "
        f"`practice_cam`, `side_cam`, `top`, `front`, `right_wrist`) to measure the sheet and well positions in the world; "
        f"static task metadata is in `r.description['robopaint']`.\n\n"
        f"Process rules (scored on the main sheet at `r.finish()`):\n"
        f"{rules_lines}\n\n"
        f"Inspect your work with `canvas_cam` before calling `r.finish()` with a short summary."
    )


def build_scene(task_dir: str, seed: int = 0) -> S.SceneConfig:
    del seed  # RoboPaint instances are deterministic frozen scenes
    inst = _yam_instance(task_dir)
    sheets = sheets_from_inst(inst)
    main = sheets["main"]
    tool = _make_tool(inst)

    # Drawing board: covers main sheet, practice sheet, and ink/paint plate with rigid collision at top z = main.z
    board_z = float(main.z)
    board = S.Obj(
        name="drawing_board",
        shape="box",
        size=(0.145, 0.255, board_z / 2.0),
        pos=(main.center[0], main.center[1] - 0.015, board_z / 2.0),
        rgba=(0.50, 0.48, 0.45, 1.0),
        fixed=True,
        friction=(0.7, 0.0015, 0.001),
    )

    # Ink / paint plate (collidable) with visual-only liquid puddles for each well
    wd = inst["wells"]
    px_, py_ = wd["plate_center_xy"]
    hx, hy, hz = wd["plate_half_size"]
    plate_top_z = float(wd["plate_top_z"])
    liquid_h = max(0.001, float(wd["surface_z"]) - plate_top_z)
    puddles = []
    for idx, w in enumerate(wd["wells"]):
        wx, wy = w["center_xy"]
        lin = [float(v) for v in srgb_to_linear(w["rgb"])]
        puddles.append(
            S.Part(
                name=f"well_{idx:02d}_{w['name']}",
                shape="cylinder",
                size=(float(w["radius_m"]), liquid_h / 2.0, 0.0),
                pos=(float(wx) - float(px_), float(wy) - float(py_), float(hz) + liquid_h / 2.0),
                rgba=(*lin, 1.0),
                mass=0.0,
                contype=0,
                conaffinity=0,
            )
        )
    plate = S.Obj(
        name="paint_plate",
        shape="box",
        size=(float(hx), float(hy), float(hz)),
        pos=(float(px_), float(py_), plate_top_z - float(hz)),
        rgba=(0.90, 0.90, 0.88, 1.0),
        fixed=True,
        parts=tuple(puddles),
    )

    sheet_geoms = [
        S.SheetGeom(
            name=sh.name,
            center_xy=sh.center,
            size_m=(sh.size_x, sh.size_y),
            z=sh.z,
            rows=sh.rows,
            cols=sh.cols,
            rgb=PAPER_RGB,
        )
        for sh in sheets.values()
    ]

    q_right = _start_q_for_tool(tool.bristle_m, main.center[0], main.center[1], board_z)
    init_q = {n: float(v) for n, v in zip(S.ARM_JOINTS[PAINT_ARM], q_right)}

    def _make_painter(_cfg):
        return make_painter(inst, sheets_from_inst(inst), Wells(inst["wells"]))

    return S.SceneConfig(
        objects=[board, plate],
        sheets=sheet_geoms,
        arm_tools=[tool],
        extra_cameras=_extra_cameras(sheets),
        painter_factory=_make_painter,
        public_spec=_public_spec(inst, sheets, tool),
        initial_q=init_q,
        noise_info={
            "robopaint": {
                "task": inst["task"],
                "medium": inst["medium"],
                "yam_shift": list(YAM_SHIFT),
                "efe_commit": EFE_COMMIT,
                "hf_revision": HF_REVISION,
            }
        },
    )


def evaluate_task(task_dir: str, backend) -> dict[str, Any]:
    painter = getattr(backend, "painter", None)
    if painter is None:
        return {"success": False, "error": "backend has no RoboPaint painter"}
    painter.finish()
    inst = _yam_instance(task_dir)
    truth = _load_truth_cached(task_dir)
    result = score_painter(painter, inst, truth)
    result["painter_stats"] = dict(painter.stats)
    result["source"] = {
        "task": inst["task"],
        "medium": inst["medium"],
        "efe_commit": EFE_COMMIT,
        "hf_revision": HF_REVISION,
        "yam_shift": list(YAM_SHIFT),
    }
    return result


def workspace_files_for(task_dir: str) -> dict[str, str]:
    files = {"target.png": os.path.join(task_dir, "target.png")}
    for extra in ("NOTICE-exemplar.md", "ARPHICPL.TXT"):
        p = os.path.join(task_dir, extra)
        if os.path.exists(p):
            files[extra] = p
    return files


def discover_tasks() -> dict[str, Task]:
    """Discover every installed RoboPaint task under ROBOPAINT_DATA_DIR / tasks/robopaint_data/."""
    found: dict[str, Task] = {}
    for root in _data_roots():
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            inst_path = entry / "instance.json"
            tgt_path = entry / "target.png"
            if not (inst_path.is_file() and tgt_path.is_file()):
                continue
            task_dir = str(entry)
            inst = _load_raw_instance(task_dir)
            name = str(inst["task"])
            if name in found:
                continue
            found[name] = Task(
                name=name,
                robot="yam_station",
                scene=functools.partial(build_scene, task_dir),
                instruction=_instruction(inst),
                evaluate=functools.partial(evaluate_task, task_dir),
                ends_at_finish=True,
                workspace_files=functools.partial(workspace_files_for, task_dir),
            )
    return found


TASKS: dict[str, Task] = discover_tasks()
