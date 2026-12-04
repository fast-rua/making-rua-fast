# Debugging a move

Read the whole answer first: cuRobo's results are numbers (`.success`, `.feasible`, `.position_error`), the
checks' and the re-check's name a code and where (`.limiting_link`, `constraints`, `.stop`). Change what the attempt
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
| `robot.NotFromScripts` (`query_unavailable`), `curobo.BridgeError` | | No planner answers now: read `robot.joint_state` again and plan again. `curobo.ServiceRestarted`: the world, held spheres and locked joints you set are gone: set them again. |

## IK: `ik_solver.solve_pose` (`.success`, `.feasible`, `(goals, seeds)`)

- No seed succeeds for any goal: the orientation, not the seed. Widen the cone; try the other arm where there is one.
- One seed fails where another succeeds: a wrist branch. Keep the seed that solved; with empty jaws, try the twin.
- Your chain (01, `straight_path`) steps more than its limit: the line crosses a branch. Split it there, or
  `plan_pose` to its end.
- `script_query_limit`: one pose per call spends the allowance. One call takes every pose of a batch (01, `reach_map`).

## Your checks: `screen_path`, `support_path`, `contact_path`

- `self_collision`, `table_collision`, `inter_arm_collision`: `first_blocked_segment` (segment k ends at row k) and
  `limiting_link` say where. The table at the end of a descent: declare `fingers_may_touch` only if the touch is
  meant. The other arm: move it away first, or plan both arms together.
- Screen the timed points, not the goal: an arm with a spare joint swings its elbow even on a straight line.
- `support_path` below: a path goes under the support (the depth's, or with the open driver the height you give,
  the table's top where the robot states one), which cuRobo does not know: a higher waypoint, a goal above the surface.
- `contact_path` blocked: a link other than the fingers enters the world (`limiting_link`, `penetration_m`):
  tilt the approach, come from higher, or open the jaw wider.
- Clear, and the arm still meets something: no camera saw it. Look first, with a camera on the arm.

## Timing: `retime` (`.reason`)

- `paced_path_wrist_unwind`: the wrist turns the long way round. Empty jaws: the twin (01). Holding: `plan_pose`.
- `paced_motion_budget`: longer than `budget`. A shorter move; or `cut=True` with `goals=` given to
  `follow_joint_trajectory`, which then answers `-5` with the distance left: go on from there.

## The re-check refused it (`robot.TrajectoryRefused`, nothing ran)

`follow_joint_trajectory` checks every trajectory again outside your program: the joint limits, the first point at
the measured joints, each step, the budget, and, where the robot's backend serves it, the screen of the robot model,
the table's plane and the other arm, never your grid. It runs no support or contact check: those are yours, before
you follow. A refusal there means a check of yours was skipped or ran on other rows:

| Code | Why it usually happens | Change |
|---|---|---|
| `trajectory_start_discontinuous` | planned before the last action, or from a stored state | plan from `robot.joint_state(arm)` after it |
| `trajectory_step_exceeds_limit` | points made by hand, not retimed | always `retime` |
| `trajectory_joint_limit` | a seed on another branch | `spec.within_limits(rows)` before timing; another seed |
| `self_collision`, `table_collision`, `inter_arm_collision` | you screened the planned rows, not the timed points from the measured joints, or with another `fingers_may_touch` | screen `[q0, *knots]` with the flag you give `follow_joint_trajectory` |
| `trajectory_over_budget` | retimed without `budget=` | `robot.budget().native_actions` less the settle |
| `guards_not_accepted` | a tolerance was passed | pass none: the robot's tolerances are fixed |

## It ran and did not arrive (`.error_code`)

- `-4` `PATH_TOLERANCE_VIOLATED`: a guard stopped the arm on its path; `.stop` says which and where. `tracking`
  is the arm held back, usually by contact: re-measure, back off, plan with more clearance. For a deliberate push
  declare `expect_contact=True` (the tracking bound stays). `progress` is a stalled arm.
- `-5` `GOAL_TOLERANCE_VIOLATED`: it ended away from the goal (cut short: `.part_of_move`). Go on from where it is.
- After any stop the next plan starts from the joints the arm has now, measured again.
- It took longer than its points: a controller that lags stretches a move and does not refuse it. What it spent is
  the receipt's `native_actions`, not the trajectory's `ticks`.

## The jaw: `gripper_command`

- `.stalled` on a close: something may be between the fingers. Verify it: lift a little and measure the object
  again; it rose with the jaw, or it did not.
- `.reached_goal` on a close: it closed on nothing. Open, measure again, choose a new grasp.
