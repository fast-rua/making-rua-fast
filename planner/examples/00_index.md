# Planner examples

Short worked examples of the planner, on objects your task may not have (a cup, a block, a coaster, bowls). They show
one way to use it; take what helps. Every signature and field is in `/opt/robot-api/planner/curobo_client.py` and
`planner/timing.py`. Each file runs in the kernel (`python -m robot.kernel FILE`, in order 01, 02, 03, 05) and leaves
its functions in the kernel's namespace, where your later calls and your `kernel.queue(fn)` actions use them.

| File | Shows |
|---|---|
| `01_curobo_kinematics.py` | the planner, state, FK, IK of a batch from explicit seeds and every seed's outcome, an approach-tilt cone, the jaw's twin, a reachability map of a grid in one call; a free path and a straight line as joint rows |
| `02_curobo_world.py` | depth to world points, the robot's own points out, voxels into the planner's layer as signed distance, carve or keep a mask, plan in it; the world of every fixed camera in one call (`world_from_depth`) and the same grid for the other arm (`for_arm`); the support height; a thin object; what the jaw holds, as spheres |
| `03_move.py` | a planned path retimed and queued as an action (`run()`), with cuRobo's own check of it if you ask; how it ended, read later (`arrived()`); one height mistake and its fix |
| `04_debugging.md` | what the planner's answers mean when it does not plan, and what to change |
| `05_queued_motion.py` | a grasp and a lift as one action that decides in code on the close's result, and the place queued behind it while it runs, checked from where the queue leaves the arm |

## Frames

- **world**: metres, +Z up (MANUAL, World frame). `r.state().ee[arm].T`, a frame's `T` and every pose `r.move` takes
  are in it, as 4 x 4 matrices of the TCP.
- **the TCP**: where `r.move(T, ee=arm)` puts T, the centre between the fingertip pads; its z axis is where the
  fingers point (the approach), its y axis the jaw line. The planner's tool frame (`planner.tool_frames[0]`) is the
  same point turned a quarter turn about z: `T_planner = T_tcp @ planner.TCP_TO_PLANNER` (01's `goal` and
  `tcp_world` convert).
- **base**: each arm's own base. Every pose the planner takes or answers (a goal, FK, a voxel grid's pose) is in the
  planning arm's base frame. `planner.arm_bases[arm]` is that base in the world: `arm_bases[arm].multiply(pose)`
  carries a base pose to the world, `arm_bases[arm].inverse().multiply(...)` back. One planner serves either arm,
  its joints `left_joint1..6` read as that arm's joints 1-6 (`planner.joints(r, arm)` names them for `r.move`), its
  world one grid in one arm's base: load it again before planning the other (02's `for_arm`).
- **the jaw's contact centre**: the TCP itself (01's `CONTACT_M` is 0). The fingertips reach 2 mm past it (02's
  `PAD_INTERVAL_M`).
- **cameras**: OpenCV (x right, y down, z forward). `r.cameras([name])[name]` is one grab: `rgb`, `depth` (metres
  along z; 0 or NaN where there is none), `K` and `T` (world <- camera); `frame.points(mask)` back-projects a mask to
  world points (MANUAL, Cameras and point clouds). Space no camera has seen is not free, though a grid holds it as
  free (02).

## Units and orders

- Metres, radians, seconds. A plan's rows are 0.02 s apart (`planner.settings["interpolation_dt_s"]`), and so are
  `retime`'s `knots` (`times`).
- Quaternions: `planner.curobo.Pose` is `w, x, y, z` (cuRobo's); `Pose.from_matrix(T)` and `.get_matrix()` read and
  give 4 x 4 matrices, `robot.wxyz(T)` and `robot.xyzw(T)` a matrix's quaternion in either order.
- A joint row is one arm's six joints in the planner's order; a path is rows per arm, `{arm: rows}`.

## Where the facts live

- `r.description`: the arms (`arms[arm]`: `joints`, `urdf`, `T_world_base`), joint velocity limits
  (`velocity_limit`), the gripper's range, the cameras, the fence.
- The planner's own: `planner.joint_names`, `tool_frames`, `settings` (IK seeds, tolerances, the plan's dt),
  `collision_cache["voxel"]` (its one voxel layer's dims and voxel size), `kinematics.get_joint_limits()`,
  `kinematics.lock_jointstate` (the fingers' locked joints: the open jaw), `identity()` (the robot file, the spheres).
- The current state: `r.state()` (joints, TCP poses, grippers), `r.cameras()`; where the queue will leave the arms:
  `kernel.planned_end()`.

## What the answers mean

| Where | Answer | Means |
|---|---|---|
| `plan_pose`, `plan_cspace` | `None` | no IK attempt solved: the goal is out of reach (`solve_pose` of it converges nowhere) or in collision (it converges, not `.feasible`) |
| | `.success` False | the goal solves, no clear path does (`get_interpolated_plan()` is the best one); or the start is in collision (`RobotCollisionChecker(planner).validate(start.position[None])` False) or past a limit (`.get_bound(...)` not zero) |
| `ik_solver.solve_pose` (`.success`, `.feasible`, per goal and seed) | True; `feasible` only | converged and feasible; clear and within the limits, the pose missed (`.position_error`) |
| `RobotCollisionChecker(planner).check` | `within_limits` False, `self_collision`, `world_collision` > 0 | past a limit, the robot model meets itself, meets your grid |
| `retime` (`.reason`) | `paced_path_wrist_unwind`, `paced_motion_budget` | the wrist turns the long way round; the path does not fit the budget you gave |
| `r.move` | `InvalidCommand`, `Aborted`, `Fault` | refused before it moved; it could not go on; a guard latched (MANUAL, Results and errors) |
| `r.gripper` close | reason `stalled`; `.empty` | it stopped on something; it closed on nothing |
