# Planner

A motion planner, cuRobo, is served for this episode. It is optional: use it when a plain `r.move` is not enough,
for a collision-free path around what the cameras show, IK of many candidate poses at once, or FK and collision
spheres of the arm. Its code is in `/opt/robot-api/planner/`; worked examples are in
`/opt/robot-api/planner/examples/` (`00_index.md` lists them).

- **Connect:** `import planner; P = planner.connect()` gives cuRobo's `MotionPlanner` (`planner.curobo`, cuRobo's
  own client: `curobo_client.py`). Make it once in the kernel and keep it; it works in any kernel call and in a
  `kernel.queue(fn)` action.
- **Calls:** `P.plan_pose(goal, start)` (a collision-free joint path to a pose goal, None when no IK solves),
  `P.plan_cspace(goal_state, start)`, `P.ik_solver.solve_pose(goals, current_state=..., return_seeds=n)` (a batch of
  goals in one call), `P.compute_kinematics(state)` (FK and the collision spheres), `P.update_world(scene)`,
  `curobo.RobotCollisionChecker(P)` (`validate`, `check`), `P.attachment_manager` and `P.update_locked_joints` (a held
  object, the jaw). `curobo_client.py`'s docstring lists what each takes and answers.
- **Frames:** every pose the planner takes or gives is in the planned arm's base frame; `P.arm_bases[arm]` is that
  base in the world (`P.arm_bases[arm].inverse().multiply(curobo.Pose.from_matrix(T))` carries a world pose there).
  The planner is one arm's model: its joints `left_joint1..6` are either arm's joints 1-6, and
  `planner.joints(r, arm)` names them for `r.move`. Its tool frame is the TCP turned a quarter turn about z:
  `T_planner = T_tcp @ planner.TCP_TO_PLANNER`.
- **World:** the planner sees only the voxel grid you load (`P.collision_cache["voxel"]` is its size), nothing else:
  no table, no other arm, unless your grid has them. `examples/02_curobo_world.py` builds one from `r.cameras()`
  depth.
- **Running a path:** a plan's `get_interpolated_plan()` has one row every 0.02 s: `r.move(rows, joints=
  planner.joints(r, arm), dt=0.02)` runs it as planned. `planner.timing.retime({arm: rows}, caps, r=r, planner=P)`
  retimes a path under speed caps (`timing.FAST`, `NORMAL`, `CAREFUL`, or your own `timing.Pace`) and gives
  `knots[arm]` and `times` for `r.move(knots, joints=..., times=times)`. The driver checks every path as it checks
  any move.
- **Errors:** `curobo.BridgeError` (the service did not answer), `curobo.EngineError` (cuRobo raised; its message),
  `curobo.ServiceRestarted` (the world and held spheres you set are gone: set them again).
