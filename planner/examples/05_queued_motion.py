"""Tutorial 05: the way to move here, where motion runs while you plan and think. follow_joint_trajectory and
gripper_command always queue: each checks its motion, puts it behind the ones queued and answers at once with where it
will end (planned_end); wait=True is refused (use_background_actions). Plan the next segment from planned_end, queue
it, end the script; you are called again when the queue is empty, when a motion fails or is stopped and when a closing
jaw ends, with the reports of the motions that ended since. On 03's block with 03's run(), three scripts: approach()
queues the open jaw, the hover and the descent; grasp(), after the descent's report, queues the close and ends, since
what comes next depends on whether the jaw stalled; lift(), after the close's report, reads it and queues the lift.
While the arm moves, look for what comes next in one call, robot.vision.ground_many(cameras, texts): every text on
every camera at once, not a robot.vision.ground per object and camera. The queue refuses:
- rows not starting at the last queued motion's planned_end: trajectory_start_discontinuous; over the budget the
  queue leaves: trajectory_over_budget; three already waiting: queue_full; over the script's calls: script_action_limit.
- when its turn comes a motion is checked again on the measured joints: an arm more than one step from its first
  row fails it (trajectory_start_too_far) and drops everything behind it. After a failed or stopped motion nothing
  is queued (ended_since_planned) until you have read its report: plan again from robot.joint_state(arm).
"""
import numpy as np

import robot
from robot import curobo, timing

SPEC, DOWN, TOL_M, MAX_STEP_RAD = robot.spec(), np.array([0.0, 0.0, -1.0]), 0.01, 0.25
ARM = SPEC.arms[0]


def state_at(row):                                        # the planner's state at a planned_end, not the measured one
    return curobo.JointState.from_position(np.asarray(row, float)[None], joint_names=list(SPEC.joint_names))


def free_from(planner, row, goal):                        # 01's free_path from row; goal: 01's goal(arm, [pose])
    plan = planner.plan_pose(goal, state_at(row))
    if plan is None or not plan.success.all():
        raise RuntimeError("no IK solved the goal" if plan is None else "no clear path from the planned end")
    return plan.get_interpolated_plan().position


def line_from(planner, to_goal, arm, row, pose, step_m=0.003):
    """01's straight_path from row: the tool frame there is the planner's FK, carried to the world by the arm's base."""
    start = state_at(row)
    tool = planner.compute_kinematics(start).tool_poses.get_link_pose(SPEC.tool_frame)
    here = np.asarray(planner.arm_bases[arm].multiply(tool).position[0], float)
    count = max(2, int(np.ceil(np.linalg.norm(pose.xyz - here) / step_m)))
    line = [robot.Pose(here + (pose.xyz - here) * k / count, pose.xyzw) for k in range(1, count + 1)]
    ik, rows = planner.ik_solver.solve_pose(to_goal(arm, line), current_state=start, return_seeds=4), [np.asarray(row)]
    for k in range(count):
        step = np.where(ik.success[k], np.abs(ik.solution[k] - rows[-1]).max(axis=1), np.inf)
        if step.min() > MAX_STEP_RAD:
            raise RuntimeError(f"no straight line: pose {k} {'flips a branch' if ik.success[k].any() else 'has no IK'}")
        rows.append(ik.solution[k, int(np.argmin(step))])
    return np.array(rows)


def approach(planner, to_goal, run, hover, grasp, support_z, world):
    """Script 1; run is 03's. Each segment is planned from the planned_end before it while the arm is on its way.
    Then return: no sleep, no poll. You are called once, as the descent ends, with the three reports."""
    jaw = robot.gripper_command(ARM, 1.0)                 # queued, opening now; planned_end: the arms as they stand
    first = run(free_from(planner, jaw.planned_end[ARM], to_goal(ARM, [hover])), support_z=support_z)
    second = run(line_from(planner, to_goal, ARM, first.planned_end[ARM], grasp), slow=timing.CAREFUL,
                 touching=True, world=world)              # planned and queued while the first one moves
    return [jaw.action_id, first.action_id, second.action_id]


def ended():
    """Every motion of this instruction as it is now: status queued, running, done, failed, stopped or dropped;
    results[-1] a trajectory's ok, error_code or a jaw's position, stalled, reached_goal; error where it failed.
    robot.action(action_id) reads one, robot.stop() stops the running one and drops the rest, robot.look() looks now."""
    print([(item.action_id, item.name, item.status, item.error) for item in robot.actions()])
    return {item.action_id: item for item in robot.actions()}


def grasp(ids, grasp_pose):
    """Script 2, after the descent's report: queue the close and end. Nothing is queued behind it: whether the jaw
    stalled decides what comes next, and that is in the close's report, which calls you again."""
    miss_m = float(np.linalg.norm(robot.current().pose(ARM).xyz - grasp_pose.xyz))
    if any(robot.action(number).status != "done" for number in ids) or miss_m > TOL_M:
        robot.handoff("the approach did not arrive", miss_m=miss_m)
    return robot.gripper_command(ARM, 0.0).action_id      # a QueuedAction: the jaw's result is not here yet


def lift(close_id, planner, to_goal, run, held, hold):
    """Script 3, after the close's report (its text says position, stalled, reached_goal; robot.action reads the
    same). A close that stalled is done, on something between the fingers; reached_goal: closed all the way."""
    jaw = robot.action(close_id).results[-1]
    if not jaw["stalled"]:
        robot.handoff("the jaw closed on nothing", position=jaw["position"])
    hold(ARM, held)                                       # 02's hold: the planner carries what the jaw holds
    here = robot.current().pose(ARM)                      # measured after the close: the queue is empty
    park = robot.Pose(here.xyz - 0.05 * DOWN, here.xyzw)  # a park, never the reset pose
    return run(line_from(planner, to_goal, ARM, robot.joint_state(ARM).position[0], park), held=held).action_id
