"""RoboPaint end-to-end sensor-only smoke policy (works for calligraphy and acrylic tasks).

Measures the main sheet, practice sheet, and ink/paint well purely from calibrated RGB-D cameras
(`canvas_cam`, `practice_cam`, `top`), dips the mounted brush, draws a test stroke on the practice sheet,
draws a stroke on the main sheet aligned with `target.png`, verifies the marks on camera, and calls `r.finish()`.
"""
from __future__ import annotations

import os
import numpy as np
from PIL import Image
import robot


def pose_down(x: float, y: float, z: float, R_down: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R_down
    T[:3, 3] = [x, y, z]
    return T


def find_sheet(frame) -> tuple[np.ndarray, float]:
    """Locate the white paper sheet in an overhead camera frame -> (center_xy, surface_z)."""
    rgb = frame.rgb
    white = (rgb[..., 0] > 235) & (rgb[..., 1] > 235) & (rgb[..., 2] > 235)
    # Keep pixels near the image centre so the paint plate at the far edge is excluded
    h, w = white.shape
    mask = np.zeros_like(white)
    mask[int(h * 0.12) : int(h * 0.88), int(w * 0.15) : int(w * 0.85)] = True
    pts = frame.points(white & mask)
    assert len(pts) > 500, "could not find paper sheet in overhead camera"
    center_xy = np.array([(pts[:, 0].min() + pts[:, 0].max()) / 2.0,
                          (pts[:, 1].min() + pts[:, 1].max()) / 2.0])
    surface_z = float(np.median(pts[:, 2]))
    return center_xy, surface_z


def find_well(top_frame, main_xy: np.ndarray, sheet_size_xy: tuple[float, float], medium: str) -> tuple[np.ndarray, float]:
    """Locate a target ink/paint well on the plate to the left (+y) of the main sheet using top RGB-D."""
    rgb = top_frame.rgb.astype(int)
    pts_all = top_frame.points()
    h, w = rgb.shape[:2]
    # Region to the left (+y) of the main sheet on the drawing board
    left_edge_y = main_xy[1] + sheet_size_xy[1] / 2.0
    in_plate_zone = (
        (pts_all[:, 0] > main_xy[0] - 0.11)
        & (pts_all[:, 0] < main_xy[0] + 0.11)
        & (pts_all[:, 1] > left_edge_y + 0.005)
        & (pts_all[:, 1] < left_edge_y + 0.11)
        & (pts_all[:, 2] > 0.015)
        & (pts_all[:, 2] < 0.05)
    )
    rgb_flat = rgb.reshape(-1, 3)
    if medium == "mypaint":
        # Pick the most saturated coloured paint puddle on the plate (non-white, non-grey)
        chroma = rgb_flat.max(axis=1) - rgb_flat.min(axis=1)
        cand = in_plate_zone & (chroma > 45)
        assert cand.sum() > 20, "could not find a coloured paint well in top camera"
        pts = pts_all[cand]
        # Cluster around the first (farthest +x, nearest -y) coloured well by taking points near the top-chroma pixel
        best_idx = np.argmax(chroma[cand])
        seed_xy = pts[best_idx, :2]
        near = np.linalg.norm(pts[:, :2] - seed_xy, axis=1) < 0.012
        wpts = pts[near]
    else:
        # Dark ink stone on the light plate
        cand = in_plate_zone & (rgb_flat.max(axis=1) < 70)
        assert cand.sum() > 20, "could not find the black ink stone in top camera"
        wpts = pts_all[cand]
    return np.median(wpts[:, :2], axis=0), float(np.percentile(wpts[:, 2], 80))


def main() -> None:
    r = robot.connect()
    spec = r.description["robopaint"]
    arm = spec["arm"]
    tip = np.asarray(spec["tool"]["tcp_offset"], float)
    R_down = np.asarray(spec["tool"]["tip_down_R"], float)
    bristle_m = float(spec["tool"]["handle_stop_depth_m"])
    medium = spec["medium"]
    main_size = tuple(spec["sheets"]["main"]["size_m"])

    # Confirm target.png is staged in the workspace / run dir
    run_dir = os.environ.get("ROBOT_RUN_DIR", ".")
    tgt_path = os.path.join(run_dir, spec["target_image"]["file"])
    assert os.path.exists(tgt_path), f"missing {tgt_path}"
    tgt = np.asarray(Image.open(tgt_path).convert("RGB"))
    print(f"task={spec['task']} medium={medium} target={tgt.shape}")

    # 1. Measure main sheet, practice sheet, and ink/paint well purely from RGB-D cameras
    cams0 = r.cameras(["canvas_cam", "practice_cam", "top"])
    main_xy, main_z = find_sheet(cams0["canvas_cam"])
    prac_xy, prac_z = find_sheet(cams0["practice_cam"])
    well_xy, well_z = find_well(cams0["top"], main_xy, main_size, medium)
    print(f"main={np.round(main_xy, 4)} z={main_z:.4f} | practice={np.round(prac_xy, 4)} z={prac_z:.4f} "
          f"| well={np.round(well_xy, 4)} z={well_z:.4f}")

    # 2. Dip into the well
    hover_z = main_z + 0.045
    dip_z = well_z - 0.0025
    r.move(pose_down(well_xy[0], well_xy[1], hover_z, R_down), ee=arm, tcp=tip, speed=0.6)
    res = r.move(pose_down(well_xy[0], well_xy[1], dip_z, R_down), ee=arm, tcp=tip, line=True, speed=0.12)
    print("dip:", res.status, res.reason)
    r.move(pose_down(well_xy[0], well_xy[1], hover_z, R_down), ee=arm, tcp=tip, line=True, speed=0.25)

    # 3. Calibration test stroke on the practice sheet (press ~40% of bristle length)
    press = min(0.007, 0.45 * bristle_m)
    p_z = prac_z - press
    p0 = [prac_xy[0] + 0.04, prac_xy[1], p_z]
    p1 = [prac_xy[0] - 0.04, prac_xy[1], p_z]
    r.move(pose_down(p0[0], p0[1], hover_z, R_down), ee=arm, tcp=tip, speed=0.6)
    r.move(pose_down(*p0, R_down), ee=arm, tcp=tip, line=True, speed=0.10)
    res = r.move(pose_down(*p1, R_down), ee=arm, tcp=tip, line=True, speed=0.10)
    print("practice stroke:", res.status, res.reason)
    r.move(pose_down(p1[0], p1[1], hover_z, R_down), ee=arm, tcp=tip, line=True, speed=0.25)

    # 4. One demo stroke on the main sheet through the target's dark/painted centroid
    paper_diff = np.linalg.norm(tgt.astype(float) - np.array([253.0, 252.0, 248.0]), axis=-1)
    ys, xs = np.where(paper_diff > 25)
    mm_per_px = float(spec["target_image"]["mm_per_px"]) / 1000.0
    v_mid = float(np.median(ys)) if len(ys) else tgt.shape[0] / 2.0
    u_mid = float(np.median(xs)) if len(xs) else tgt.shape[1] / 2.0
    # Sheet origin (+x, +y) is far-left corner; row v goes along -x, col u goes along -y
    cx_t = main_xy[0] + main_size[0] / 2.0 - (v_mid + 0.5) * mm_per_px
    cy_t = main_xy[1] + main_size[1] / 2.0 - (u_mid + 0.5) * mm_per_px
    m_z = main_z - press
    m0 = [cx_t + 0.04, cy_t, m_z]
    m1 = [cx_t - 0.04, cy_t, m_z]
    r.move(pose_down(m0[0], m0[1], hover_z, R_down), ee=arm, tcp=tip, speed=0.6)
    r.move(pose_down(*m0, R_down), ee=arm, tcp=tip, line=True, speed=0.10)
    res = r.move(pose_down(*m1, R_down), ee=arm, tcp=tip, line=True, speed=0.10)
    print("main stroke:", res.status, res.reason)
    r.move(pose_down(m1[0], m1[1], hover_z, R_down), ee=arm, tcp=tip, line=True, speed=0.25)

    # Move arm clear of canvas_cam before verifying
    r.move(pose_down(main_xy[0] - 0.14, main_xy[1] - 0.11, main_z + 0.10, R_down), ee=arm, tcp=tip, speed=0.6)

    # 5. Verify both practice and main sheets changed visibly on camera
    cams1 = r.cameras(["canvas_cam", "practice_cam"])
    main_delta = int((np.abs(cams1["canvas_cam"].rgb.astype(int) - cams0["canvas_cam"].rgb.astype(int)).max(axis=-1) > 20).sum())
    prac_delta = int((np.abs(cams1["practice_cam"].rgb.astype(int) - cams0["practice_cam"].rgb.astype(int)).max(axis=-1) > 20).sum())
    print(f"changed pixels: main={main_delta}, practice={prac_delta}")
    assert prac_delta > 200, f"expected visible mark on practice_cam, got {prac_delta} changed px"
    assert main_delta > 200, f"expected visible mark on canvas_cam, got {main_delta} changed px"

    print("finish:", r.finish(f"smoke test complete on {spec['task']}: main_delta={main_delta}px, prac_delta={prac_delta}px"))


if __name__ == "__main__":
    main()
