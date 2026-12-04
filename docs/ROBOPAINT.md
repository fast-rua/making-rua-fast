# RoboPaint on MuJoCo YAM

This repository ports the **RoboPaint** suite from [Embodied First Exam](https://github.com/mll-lab-nu/embodied-first-exam)
(commit `3407d5f731a3a2ba8d5db337af41fb8456ae6dec`, MIT License) and its public exemplars
(`MLL-Lab/embodied-first-exam-public` @ `5618643e18fdb74af477382e44197aa9a9c9e041`) onto the MuJoCo bimanual YAM station.

## What is preserved vs adapted

- **Preserved verbatim:** sheet geometry (227.18 mm square main sheet at 1024×1024 / 0.2219 mm/px, 227.18×99.4 mm
  practice sheet), ink stone & multi-well paint palettes, all virtual brush engines (`WangBrush` calligraphy,
  `PointedPenPainter`, `NibPainter`, and deterministic single-threaded `libmypaint 1.6.1` acrylic/oil), 100 Hz
  tip sampling, exact target truths (`truth_sha` matches upstream bit-for-bit), and the full strict process grader
  (`rcb_brush_strict` rules: stroke count, colouring-in, stroke-gap splitting, scribble share, paint path budget).
- **Adapted for MuJoCo YAM:**
  - Every upstream instance is rigidly translated by `YAM_SHIFT = (+0.38, -0.28, 0.0)` so the main sheet sits directly
    in front of the `right` arm at `(0.28, -0.28, 0.02)`, the practice sheet to its right (`-y`), and the ink stone /
    paint plate to its left (`+y`). Verified 100% IK reachable across all 43 upstream task layouts.
  - The brush or dip pen (`scene.ArmTool`) is rigidly mounted on `right_gripper` along `tcp_right +z` with a colliding
    lower handle (hard stop at press depth `bristle_m`) and a collision-free visual tuft/nib whose colour updates on dip.
    `ArmTool.tcp_offset()` applies `diag(-1, -1, 1)` so YAM's natural vertical wrist maps cleanly to upstream
    `tip_down_R = diag(1, -1, -1)`.
  - Textured sheet meshes (`scene.SheetGeom`) upload live canvas pixels into MuJoCo's GPU renderer via
    `mjr_uploadTexture` and sync across processes to `robotd.camerad --sim` over the control-only `camera_textures` op.
  - Three task cameras are added alongside the four station cameras: `canvas_cam` (1024×1024 overhead main sheet,
    exact same orientation as `target.png`), `practice_cam` (512×1024 overhead practice sheet), and `side_cam`
    (640×360 low grazing view). Both `canvas_cam` and `practice_cam` start completely unobstructed by the robot arm.
  - **Privilege boundary:** `r.description["robopaint"]` contains only public static task facts (no sheet/well world
    coordinates, no brush formulas, no glyph outlines / `truth_alpha.npz`, no live score). `target.png` and license
    notices are staged into the agent's workspace (`Task.workspace_files`).

## Bundled tasks & fetching all 43 tasks

Two representative tasks are bundled under `tasks/robopaint_data/`:
- `robopaint_kaishu_yongzibafa` — Chinese calligraphy (永字八法, `WangBrush`, black ink stone).
- `robopaint_acrylic_sunflowers` — Acrylic painting (Sunflowers, `libmypaint 1.6.1`, 10-well palette).

Any additional RoboPaint tasks can be fetched on demand and are auto-discovered at import time (or set
`ROBOPAINT_DATA_DIR=/path/to/dir`):

```bash
python scripts/fetch_robopaint_assets.py --list
python scripts/fetch_robopaint_assets.py kaishu-yong-i00 acrylic-starrynight-i01
python scripts/fetch_robopaint_assets.py --all
```

## One-time `libmypaint` build (for acrylic / oil tasks)

No `sudo` required; installs deterministic `--disable-openmp` `libmypaint 1.6.1` + `librcbmypaint.so` into
`$ROBOT_HOME/mypaint` (or `--prefix DIR`, override runtime search with `RCB_MYPAINT_LIB`):

```bash
bash scripts/install_robopaint_mypaint.sh
```

## Running

```bash
source "$ROBOT_HOME/env.sh"
export MUJOCO_GL=egl

# 1. Sensor-only smoke policy (measures sheets & wells from RGB-D, dips, draws, checks verdict.json)
python scripts/run_sim.py --scene robopaint_kaishu_yongzibafa --policy examples/robopaint_smoke.py
python scripts/run_sim.py --scene robopaint_acrylic_sunflowers --policy examples/robopaint_smoke.py

# 2. Full sandboxed agent episode (with separate camerad --sim and /workspace/target.png)
python scripts/agent_run_real.py --sim robopaint_kaishu_yongzibafa --lockstep --tag rp-kaishu
python scripts/agent_run_real.py --sim robopaint_acrylic_sunflowers --lockstep --tag rp-sunflowers

# 3. Tests
pytest -v tests/test_robopaint.py
```
