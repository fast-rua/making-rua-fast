# Debugging a move

<!-- fork: from ORA's ora/policy/tutorials/primitives-v1/04_debugging.md (ORA 09cb6a24f); the sections on the planner and IK are ORA's; each change is marked `fork:`. Where ORA names its host's checks, re-check and receipts, this names the driver's (docs/MANUAL.md) and the kernel's queue. -->

Read the whole answer first: cuRobo's results are numbers (`.success`, `.feasible`, `.position_error`), the
checks name what and where (fork: cuRobo's `check` per row; the driver's refusal and `Result.reason`). Change what the attempt
rests on before trying again: the same call on the same premise fails the same way, and two failures alike mean the
premise is what to test.

## The planner: `plan_pose`, `plan_cspace`

cuRobo plans in the grid you loaded (`planner.update_world`) and nothing else: no support rule, no carve of the goal,
no other arm. Tell the cases apart with its own calls, named here as the pipeline's refusals name them:

| What you see | Case | What to change |
|---|---|---|
| your fingertip height below the support | `goal_below_support` | cuRobo may well solve it. Print your fingertip height against the support you measured (02, `support_height`): most often it is a sign or an offset in your own height (03, `worked_refusal`): fix that, not the world. Pinching a thin object on a surface: state the claim of 02 (`thin_object_claim`). |
| `None`, and `solve_pose` of the goal converges nowhere (`.position_error` large) | `goal_unreachable` | No joints at that orientation: solve the approach cone and the jaw's twin (01) in one call; try a higher or nearer goal, or the other arm where there is one. |
| `None`, the goal converges but is not `.feasible` | `goal_in_collision` | The goal joints touch your grid or the arm itself. cuRobo carves nothing: carve the target's mask out of your grid (02). |
| `.success` False; `RobotCollisionChecker(planner).validate(start.position[None])` False | `start_in_collision` | The hand already touches your grid (after a grasp or a stop): back out first with a short straight line along minus the approach (03, `touching=True`), or carve where the hand is. |
| `.success` False; `.get_bound(start.position[None])` not zero | `start_outside_limits` | A joint sits past a limit: `plan_cspace` to joints inside `spec.joint_limits_rad` first. |
| `.success` False, the start clear | `path_blocked` | The goal solves, the route does not (`get_interpolated_plan()` is the best, colliding one): a waypoint higher up; on two arms, the other moved away first, or both in one planner, `MotionPlanner.connect(robot=curobo.DUAL_ROBOT)` where it is not None. |
| `curobo.BridgeError` (fork: ORA's `robot.NotFromScripts` too) | | No planner answers now: read the joints again (`r.state()`) and plan again. `curobo.ServiceRestarted`: the world, held spheres and locked joints you set are gone: set them again. |

## IK: `ik_solver.solve_pose` (`.success`, `.feasible`, `(goals, seeds)`)

- No seed succeeds for any goal: the orientation, not the seed. Widen the cone; try the other arm where there is one.
- One seed fails where another succeeds: a wrist branch. Keep the seed that solved; with empty jaws, try the twin.
- Your chain (01, `straight_path`) steps more than its limit: the line crosses a branch. Split it there, or
  `plan_pose` to its end.
- One pose per call is one request each: one call takes every pose of a batch (01, `reach_map`). (fork: ORA counts them against an allowance, `script_query_limit`; here they cost time.)

## Your checks: cuRobo's `RobotCollisionChecker(planner).check`, your support height (fork: ORA's `screen_path`, `support_path`, `contact_path` are its host's)

- `within_limits` False, `self_collision` > 0: the row index says where. The other arm is not in the planner's model:
  keep the arms apart (the driver refuses moves that bring them too close), or move one at a time.
- `world_collision` > 0 at the end of a descent: the fingers meet what your grid holds. Only for a move meant to
  touch (03's `touching=True`) is that allowed, and then nothing else in the grid is checked: carve the object
  instead where you can (02).
- Check the timed points, not the goal: an arm with a spare joint swings its elbow even on a straight line.
- Below the support (03's `support_z`): a path goes under the support, which cuRobo does not know: a higher waypoint,
  a goal above the surface.
- Clear, and the arm still meets something: no camera saw it. Look first, with a camera on the arm.

## Timing: `retime` (`.reason`)

- `paced_path_wrist_unwind`: the wrist turns the long way round. Empty jaws: the twin (01). Holding: `plan_pose`.
- `paced_motion_budget`: longer than `budget`. A shorter move; or `cut=True`, which keeps the first part that fits
  (`fraction_of_move`): go on from where it ends. (fork: no budget is set here unless you give one.)

## The driver refused it (fork: ORA's re-check, `robot.TrajectoryRefused`)

`r.move` checks every path before it moves (MANUAL, The calls): the joint limits, each point's speed against
`r.description["velocity_limit"]`, the fence and the gripper floor where the driver has them, the arms' separation.
A refusal is `InvalidCommand`, nothing ran, and its message names the point, the joint and the limit (fork: ORA says
such a refusal means a check of yours was skipped; here the driver's check is the check):

| What it says | Why it usually happens | Change |
|---|---|---|
| a joint past its limit | a seed on another branch | check the rows against `planner.kinematics.get_joint_limits()` before timing; another seed |
| too fast, stretch the times | points made by hand, or timed faster than the limits | `retime`, or longer times |
| `fence: ...` | the path leaves the arm's box | a goal and waypoints inside `r.description["fence"]` |
| the arms too close | the other arm stands where this one goes | move it away first |

A path whose first row is not where the arm is moves there within one tick: plan from the measured joints, or from
where the queue leaves the arm (`kernel.planned_end()`), never from a stored state.

## It ran and did not arrive (fork: the action's report; ORA's `.error_code`)

- `Aborted` (`cannot_track`): the arm was held back, usually by contact: re-measure, back off, plan with more
  clearance. `Fault`: a guard latched (`r.recover()`, then look before moving again).
- It ended away from the goal (03's `arrived()` says by how much): go on from where it is. The arm lags its path by up
  to about 1 cm while it moves and settles within a few mm (MANUAL, Accuracy).
- After any stop the next plan starts from the joints the arm has now, measured again.

## The jaw: `r.gripper` (fork: ORA's `gripper_command`)

- reason `stalled` on a close: something may be between the fingers (`Result.width` is what it holds). Verify it:
  lift a little and measure the object again; it rose with the jaw, or it did not.
- reason `reached` on a close: it closed on nothing. Open, measure again, choose a new grasp.
