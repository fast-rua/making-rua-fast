"""Tutorial 05: planning overlapped with motion, one way to keep the arm moving while you plan and think. kernel.queue(fn) queues an action
behind the running one and answers at once with the Action; give it ends={arm: joints} and kernel.planned_end() says
where the queue will leave the arm. Plan the next segment from there, queue it, end the call; each action's report
comes to you as it ends (and when one fails or is stopped), with the reports of the actions that ended since. On 03's
block with 03's run(), three calls: approach() queues the open jaw, the hover and the descent; grasp(), after the
descent's report, queues the close and ends, since what comes next depends on whether the jaw stalled; lift(), after
the close's report, reads it and queues the lift. While the arm moves, look for what comes next. The queue refuses:
- more than kernel.QUEUE_MAX actions waiting behind the running one: it raises and nothing changes.
- an action that ends with an error or is stopped drops everything queued behind it (what was planned on its success
  never runs); its report says so. Plan again from the measured joints, joint_state(r, arm).

fork: from ORA's ora/policy/tutorials/primitives-v1-background/05_queued_motion.py (ORA 09cb6a24f); each change is
marked `fork:`. ORA's follow_joint_trajectory and gripper_command queue on ORA's host and answer a QueuedAction with
planned_end; here kernel.queue does (AGENTS.md), and an action whose motion is a path declares its last row as its end.
ORA's vision (robot.vision.ground_many) is not here: find what comes next with your own code on r.cameras(). ORA
calls this file the way to move and its policy text requires it; here it is one way among others.
Run 01, 02 and 03 first in the same kernel.
"""
import numpy as np

import planner
from planner import curobo, timing
from robot import kernel

DOWN, TOL_M, MAX_STEP_RAD = np.array([0.0, 0.0, -1.0]), 0.01, 0.25


def state_at(row):                                        # the planner's state at a planned end, not the measured one
    return curobo.JointState.from_position(np.asarray(row, float)[None], joint_names=PLANNER.joint_names)


def free_from(r, row, pose, arm=ARM):
    """01's free_path from row. fork: pose is a world TCP pose (01's goal() is made inside)."""
    plan = PLANNER.plan_pose(goal(arm, [pose]), state_at(row))
    if plan is None or not plan.success.all():
        raise RuntimeError("no IK solved the goal" if plan is None else "no clear path from the planned end")
    return plan.get_interpolated_plan().position


def line_from(r, arm, row, pose, step_m=0.003):
    """01's straight_path from row: the TCP there is the planner's FK, carried to the world by the arm's base."""
    return straight_path(r, arm, pose, step_m, start=row)    # fork: 01's straight_path takes the start row


def planned_end(r, arm):
    """fork: where the queue leaves the arm (kernel.planned_end, joint values), else the measured joints."""
    end = kernel.planned_end().get(arm)
    return np.asarray(end, float) if isinstance(end, (list, tuple, np.ndarray)) else joint_state(r, arm).position[0]


def approach(r, hover, grasp, support_z):
    """Call 1; run is 03's. Each segment is planned from the end of the one before while the arm is on its way.
    Then return: no sleep, no poll. You are called as each action ends, and once the descent is over.
    fork: the open jaw is an action of its own; it leaves the arm where it is."""
    jaw = kernel.queue(lambda r: r.gripper(ARM, 0.09), name="open", ends={ARM: planned_end(r, ARM).tolist()})
    first, end = run(r, free_from(r, planned_end(r, ARM), hover), support_z=support_z)
    second, end = run(r, line_from(r, ARM, end, grasp), caps=timing.NORMAL, slow=timing.CAREFUL,
                      touching=True)                      # planned and queued while the first one moves
    return [jaw, first, second]


def ended():
    """Every action as it is now: queued, running, done, stopped or error, its result and error.
    fork: kernel.actions() reads them, a.stop() stops the running one, kernel.flush() drops what waits."""
    print([(item.id, item.name, item.status(), item.error) for item in kernel.actions()])
    return {item.id: item for item in kernel.actions()}


def grasp(r, actions, grasp_pose):
    """Call 2, after the descent's report: queue the close and end. Nothing is queued behind it: whether the jaw
    stalled decides what comes next, and that is in the close's report, which comes to you as it ends."""
    miss_m = float(np.linalg.norm(r.state().ee[ARM].T[:3, 3] - np.asarray(grasp_pose)[:3, 3]))
    if any(a.error is not None or a.stopped for a in actions) or miss_m > TOL_M:
        raise RuntimeError(f"the approach did not arrive: miss {miss_m:.4f} m")   # fork: ORA's robot.handoff
    return kernel.queue(lambda r: r.gripper(ARM, 0.0, force=15), name="close")   # an Action: no result here yet


def lift(r, close, held, hold_spheres=True):
    """Call 3, after the close's report. A close that stalled is done, on something between the fingers; one that
    reached its width closed on nothing. fork: the close's Result (close.result) says it: reason `stalled`, width."""
    jaw = close.result
    if jaw is None or jaw.reason != "stalled":
        raise RuntimeError(f"the jaw closed on nothing: {jaw}")
    if hold_spheres:
        hold(r, ARM, held)                                # 02's hold: the planner carries what the jaw holds
    here = r.state().ee[ARM].T                            # measured after the close: the queue is empty
    park = here.copy()
    park[:3, 3] = here[:3, 3] - 0.05 * DOWN               # a park, never the start pose
    queued, _ = run(r, line_from(r, ARM, joint_state(r, ARM).position[0], park))
    return queued
