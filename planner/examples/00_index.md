# Tutorials

Short worked examples of the `robot` primitives, on objects your task does not have (a cup, a block, a coaster).
Read one when you need it, then write your own code for your task in `/work`: these files are not importable and
not a library. Every signature and field is in `/ora/robot.pyi`; these files only show how the calls fit together.
A move is plan, check, time, queue, verify. The plan is the planner's chapter (cuRobo's: 01, 02), joint rows from
where the arm will be; the rest is 03 and 05, the same for every planner and every robot. Here motions run in the
background: `follow_joint_trajectory` and `gripper_command` always queue and answer at once, `wait=True` is refused
(`use_background_actions`), and you are called again when the queue is empty. Start from 05, the way to move here.

| File | Shows |
|---|---|
| `01_curobo_kinematics.py` | cuRobo's chapter: the planner, state, FK, IK of a batch from explicit seeds and every seed's outcome, an approach-tilt cone, the jaw's twin, a reachability map of a grid in one call; a free path and a straight line as joint rows |
| `02_curobo_world.py` | cuRobo's chapter: depth to world points, the robot's own points out, voxels into the planner's layer as signed distance, carve or keep a mask, plan in it; the support height; a thin object; what the jaw holds, as spheres |
| `03_move.py` | any planner: check, time and queue one path (`run()`), verify it from its report in the next script (`arrived()`); one refusal and its fix |
| `04_debugging.md` | every refusal and stop, and what to change |
| `05_queued_motion.py` | the way to move here, complete: plan each segment from the last `planned_end` (`wait=False`, the default) and queue it while the arm moves, end the script and let each report call you; a grasp and a lift in three scripts, the close's `stalled` read from its report; perception batched in one `robot.vision.ground_many` |

## Frames

- **world**: metres, +Z up. `robot.Pose`, `robot.current().pose(arm)`, the calibrations and every `robot.checks`
  answer are in it.
- **the tool frame** (`spec.tool_frame`): one frame for every arm pose a script reads and every goal it plans:
  `robot.current().pose(arm)`, `robot.Pose.from_axes` (its local axes `spec.local_axes["approach"]`, where the
  fingers point, and `["closing"]`, the jaw line), the descriptor's jaw geometry, held spheres, and the planner's
  goals, FK and IK. A simulator's own pose in the raw observation may be another frame, named by its `pose_frame`.
- **base**: each arm's own base. `robot.curobo` is cuRobo's client: every pose it takes or answers (a goal, FK, a
  voxel grid's pose) is in the planning arm's base frame. `planner.arm_bases[arm]` is that base in the world:
  `arm_bases[arm].multiply(pose)` carries a base pose to the world, `arm_bases[arm].inverse().multiply(...)` back.
  One planner serves either of two arms, its world one grid in one arm's base: load it again before planning the
  other (`MotionPlanner.connect(robot=curobo.DUAL_ROBOT)` plans both, its base the world, where it is not None). ORA's
  own world, where it is served, is too: `robot.world.content(arm).grid` is laid out on the base's axes.
- **the jaw's contact centre**: `contact_center_distance_m` (signed: negative where the tool frame lies ahead of the
  pads' middle) along the approach axis from the tool frame (`/ora/robot/descriptor.json`,
  `geometry.grippers[*].reference_parameters`). To put the contact centre at `p` with approach `a`, the goal is the
  tool frame at `p - d * a`. Forgetting `d`, or its sign, is the most common height bug.
- **cameras**: OpenCV (x right, y down, z forward), named in `spec.cameras` with their mounting.
  `robot.calibration(camera)` has `K`, `camera_to_world` (4 x 4) and `mount` (a wrist camera moves with its arm).
  `robot.depth(camera)` is metres along z, H x W; a pixel with no depth is not finite or not positive. Space no
  camera has seen is not free, though a grid holds it as free (02).

## Units and orders

- Metres, radians, seconds. One native action is `spec.native_action_s`; a trajectory has one point per action,
  each joint at most `spec.max_joint_step_rad` from the last.
- Quaternions: `robot.Pose` is `x, y, z, w` (ORA's order), `robot.curobo.Pose` is `w, x, y, z` (cuRobo's).
  `curobo.Pose.from_xyzw(pose.tolist())` reads a `robot.Pose`'s numbers (still in the world: carry it to the base),
  `robot.Pose(curobo_pose.to_xyzw()[0])` the other way; plain numbers leave the order unsaid.
- A joint row is one arm's joints in `spec.joint_names` order; a path is rows per arm, `{arm: rows}`, of `spec.arms`.

## Where the facts live

Read them in code. A robot number typed from memory is a bug waiting for another robot.

- `/ora/robot/spec.json` (`robot.spec()`): arms, joint names and limits, tool frame, finger links and joints,
  local axes, cameras, the native action, the largest step per point, the longest trajectory, the motion profile;
  with the open driver, `spec.get("table")` (None: no table is stated; measure the support, 02).
- `/ora/robot/descriptor.json`: finger boxes, the contact centre, the nominal aperture.
- `/ora/robot/motion-profile.json`, where the plan binds one: the fast pace, the settle, the jaw's forms.
- The planner's own: `curobo.ROBOT`, `DUAL_ROBOT` (what `connect` reaches), `planner.settings` (IK seeds,
  tolerances, the plan's dt), `planner.collision_cache["voxel"]` (its one voxel layer's dims and voxel size),
  `joint_names`, `tool_frames`, `kinematics.lock_jointstate` (the fingers' locked joints, the robot file's: the open
  jaw; `spec.finger_joints_at(opening)` gives them for a measured opening). `robot.world.content(arm).world_parameters`,
  where ORA's world is served: its voxel size, margins and support tolerance (`robot.checks.SUPPORT_TOLERANCE_M`).
- The current observation: `robot.joint_state`, `current()`, `gripper_state`, `depth`, `calibration`. Every
  action publishes a new one; plan from it, not from an older one.
- `robot.budget().native_actions`: what a trajectory may spend now. A result's `allowance_left`: the queries,
  calls and actions this command has left.

## When the episode ends

The official judgment is external and cannot be asked; when the task is done correctly the episode ends by itself,
with nothing to submit. Entering the final state the task contract requires is when the task is judged; the contract
and the run's rules say exactly what that state is and how it is judged. Reach it only as the very last step, after
checking every other clause with the cameras and your own measurements, never to find out whether an arrangement
passes; park away from it while you work. If a clause cannot be verified, keep working or end with `finish_episode`.

## Codes

What each means, in a few words; what to change for each is in `04_debugging.md`.

| Where | Code | Means |
|---|---|---|
| `plan_pose`, `plan_cspace` (cuRobo's answer, not raised) | `None`: no IK attempt solved | `goal_unreachable` (`solve_pose` of the goal: no seed converges) or `goal_in_collision` (converged, not `.feasible`: the world, the arm itself) |
| | `.success` False | the goal solves, no clear path does (`path_blocked`; `get_interpolated_plan()` is the best one); or the start: `start_in_collision` (`RobotCollisionChecker(planner).validate(start.position[None])` False), `start_outside_limits` (`.get_bound(...)` not zero) |
| your own height check (cuRobo has no support rule) | `goal_below_support` | the goal puts a fingertip, or the held load, below the surface under the hand |
| `ik_solver.solve_pose` (`.success`, `.feasible`, per goal and seed) | True; `feasible` only | converged and feasible; clear and within the limits, the pose missed (`.position_error`) |
| `screen_path` (`.status`) | `self_collision`, `table_collision`, `inter_arm_collision` | the robot model meets itself, the table, the other arm (each where the robot has one) |
| `support_path`, `contact_path` | `below`; `blocked` | a row goes under the support; a link other than the allowed ones touches the world |
| `retime` (`.reason`) | `paced_path_wrist_unwind`, `paced_motion_budget` | the wrist turns the long way round; the path does not fit the budget |
| `follow_joint_trajectory`, raised `robot.TrajectoryRefused` (nothing ran) | `trajectory_start_discontinuous`, `trajectory_step_exceeds_limit`, `trajectory_joint_limit` | not from the measured joints; a step too large; past a limit |
| | `self_collision`, `table_collision`, `inter_arm_collision` | the re-check's screen failed, where the robot's backend serves one |
| | `trajectory_over_budget`, `guards_not_accepted` | longer than the budget; a tolerance was passed |
| `follow_joint_trajectory`, ran (its report; `robot.action(action_id).results[-1]`: `error_code`) | `0`, `-4`, `-5` | reached; a guard stopped the arm on its path (`.stop` says which); it ended away from the goal |
| `gripper_command`, ran (its report; `results[-1]`) | `stalled` | the jaw stopped short: something may be between the fingers (not proof of a grasp) |
| either, `wait=True` | `use_background_actions` | nothing was queued: here no script waits for a motion; queue it, end the script and read its report |
| any call | `robot.InvalidArguments`, `StaleTarget`, `LimitReached` | an argument (read `.fix`); a target from an old observation; the command's allowance is spent |
