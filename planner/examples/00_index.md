# Tutorials

<!-- fork: from ORA's ora/policy/tutorials/primitives-v1-background/00_index.md (ORA 09cb6a24f); each change is
marked `fork:`. Where ORA names its typed `robot` package, its host's checks or its descriptor files, this names the
robot API here (docs/MANUAL.md), the kernel's queue and the planner package. -->

Short worked examples of the planner, on objects your task does not have (a cup, a block, a coaster). Read one when
you need it, then write your own code for your task in `/workspace`. Every signature and field is in
`/opt/robot-api/planner/curobo_client.py` and `planner/timing.py`; these files only show how the calls fit together.
(fork: ORA's are not importable; these run in the kernel, `python -m robot.kernel FILE`, in order 01, 02, 03, 05: each
leaves its functions in the kernel's namespace, where your later calls and your `kernel.queue(fn)` actions use them.)
(fork: ORA's index states a required order, plan, check, time, queue, verify, and calls 05 "the way to move here";
both are dropped: these files show one way to use the planner, not a procedure. The planner is optional, and the
driver checks every move whatever made it.) 01 and 02 are the planner's chapter (cuRobo's), joint rows from where the
arm is or will be; 03 and 05 run them, in the kernel's queue so that planning overlaps motion.

| File | Shows |
|---|---|
| `01_curobo_kinematics.py` | cuRobo's chapter: the planner, state, FK, IK of a batch from explicit seeds and every seed's outcome, an approach-tilt cone, the jaw's twin, a reachability map of a grid in one call; a free path and a straight line as joint rows |
| `02_curobo_world.py` | cuRobo's chapter: depth to world points, the robot's own points out, voxels into the planner's layer as signed distance, carve or keep a mask, plan in it; the support height; a thin object; what the jaw holds, as spheres; (fork:) the world of every fixed camera in one call, `world_from_depth`, and the same grid for the other arm, `for_arm` |
| `03_move.py` | time and queue one path (`run()`, with cuRobo's own check of it if you ask), read how it ended in a later call (`arrived()`); one height mistake and its fix |
| `04_debugging.md` | every refusal and stop, and what to change |
| `05_queued_motion.py` | planning overlapped with motion: each segment planned from where the last queued one ends and queued while the arm moves; a grasp and a lift in three calls, the close's `stalled` read from its report |

## Frames

- **world**: metres, +Z up (MANUAL, World frame). `r.state().ee[arm].T`, `r.cameras()`' `T` and every pose `r.move`
  takes are in it, as 4 x 4 matrices of the TCP. (fork: ORA's `robot.Pose`, `robot.current()`.)
- **the TCP**: where `r.move(T, ee=arm)` puts T, the centre between the fingertip pads; its z axis is where the
  fingers point (the approach), its y axis the jaw line (fork: ORA's tool frame and `spec.local_axes`). The
  planner's tool frame (`planner.tool_frames[0]`, ORA's `left_tcp`) is the same point turned a quarter turn about z:
  `T_planner = T_tcp @ planner.TCP_TO_PLANNER` (01's `goal` and `tcp_world` convert; fork: ORA's tool frame is the
  planner's).
- **base**: each arm's own base. `planner.curobo` is cuRobo's client: every pose it takes or answers (a goal, FK, a
  voxel grid's pose) is in the planning arm's base frame. `planner.arm_bases[arm]` is that base in the world:
  `arm_bases[arm].multiply(pose)` carries a base pose to the world, `arm_bases[arm].inverse().multiply(...)` back.
  One planner serves either arm, its joints `left_joint1..6` read as that arm's joints 1-6
  (`planner.joints(r, arm)` names them for `r.move`), its world one grid in one arm's base: load it again before
  planning the other (02's `for_arm`).
- **the jaw's contact centre**: the TCP itself here (fork: ORA's `contact_center_distance_m` from its descriptor;
  01's `CONTACT_M` is 0). The fingertips reach 2 mm past it (02's `PAD_INTERVAL_M`).
- **cameras**: OpenCV (x right, y down, z forward). `r.cameras([name])[name]` is one grab: `rgb`, `depth` (metres
  along z; 0 or NaN where there is none), `K` and `T` (world <- camera); `frame.points(mask)` back-projects a mask
  to world points (MANUAL, Cameras and point clouds). Space no camera has seen is not free, though a grid holds it as
  free (02).

## Units and orders

- Metres, radians, seconds. A timed path has one row every `planner.settings["interpolation_dt_s"]` (0.02 s),
  `retime`'s `knots` and `times` (fork: ORA's native action and `max_joint_step_rad`).
- Quaternions: `planner.curobo.Pose` is `w, x, y, z` (cuRobo's); `Pose.from_matrix(T)` and `.get_matrix()` read and
  give 4 x 4 matrices, `robot.wxyz(T)` and `robot.xyzw(T)` a matrix's quaternion in either order.
- A joint row is one arm's six joints in the planner's order; a path is rows per arm, `{arm: rows}`.

## Where the facts live

Read them in code. A robot number typed from memory is a bug waiting for another robot.

- `r.description`: the arms (`arms[arm]`: `joints`, `urdf`, `T_world_base`), joint velocity limits
  (`velocity_limit`), the gripper's range, the cameras, the fence (fork: ORA's `/ora/robot/spec.json` and
  descriptor).
- The planner's own: `planner.joint_names`, `tool_frames`, `settings` (IK seeds, tolerances, the plan's dt),
  `collision_cache["voxel"]` (its one voxel layer's dims and voxel size), `kinematics.get_joint_limits()`,
  `kinematics.lock_jointstate` (the fingers' locked joints: the open jaw), `identity()` (the robot file, the
  spheres).
- The current state: `r.state()` (joints, TCP poses, grippers), `r.cameras()`. Plan from it, or from where the queue
  leaves the arm (`kernel.planned_end()`), not from an older one.

## When the episode ends

No success signal comes back. Reach the final state the task requires only as the very last step, after checking
every other clause with the cameras and your own measurements; park away from it while you work. Then
`r.finish(summary)`. (fork: ORA's episode ends by itself on its external judgment, or with `finish_episode`.)

## Codes

What each means, in a few words; what to change for each is in `04_debugging.md`.

| Where | Code | Means |
|---|---|---|
| `plan_pose`, `plan_cspace` (cuRobo's answer, not raised) | `None`: no IK attempt solved | `goal_unreachable` (`solve_pose` of the goal: no seed converges) or `goal_in_collision` (converged, not `.feasible`: the world, the arm itself) |
| | `.success` False | the goal solves, no clear path does (`path_blocked`; `get_interpolated_plan()` is the best one); or the start: `start_in_collision` (`RobotCollisionChecker(planner).validate(start.position[None])` False), `start_outside_limits` (`.get_bound(...)` not zero) |
| your own height check (cuRobo has no support rule) | `goal_below_support` | the goal puts a fingertip, or the held load, below the surface under the hand |
| `ik_solver.solve_pose` (`.success`, `.feasible`, per goal and seed) | True; `feasible` only | converged and feasible; clear and within the limits, the pose missed (`.position_error`) |
| `RobotCollisionChecker(planner).check` (fork: ORA's `screen_path`) | `within_limits` False, `self_collision`, `world_collision` > 0 | past a limit, the robot model meets itself, meets your grid |
| `retime` (`.reason`) | `paced_path_wrist_unwind`, `paced_motion_budget` | the wrist turns the long way round; the path does not fit the budget |
| `r.move` in an action (its report) | `InvalidCommand`, `Aborted`, `Fault` | refused before it moved; it could not go on (`cannot_track`, a guard); a guard latched (MANUAL, Results and errors) |
| `r.gripper` close (its Result) | reason `stalled` | the jaw stopped short: something may be between the fingers (not proof of a grasp) |
| `kernel.queue` | raises | the queue is full (`kernel.QUEUE_MAX` waiting): nothing changed |
