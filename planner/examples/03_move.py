"""Tutorial 03, where motion runs in the background, for any planner and any robot: time and queue the joint rows
your planner's chapter gives (cuRobo's: 01, 02), then read how each motion ended from its report in a later call.
Here kernel.queue(fn) queues an action and answers at once with the Action, never with the motion's result, so no
call waits for a motion: run() queues one and returns, the call plans the next segment from where it ends (its last
row, kernel.planned_end()[arm]) and queues it too (05 is the whole way, a grasp and a lift), then ends; the action's
report comes to you as it ends, and arrived() reads it. run() and arrived() can go into your own code. Park away from
the start pose: the final state the task requires (every arm back at its start, say) is entered only as the last step.

fork: from ORA's ora/policy/tutorials/primitives-v1-background/03_move.py (ORA 09cb6a24f); each change is marked
`fork:`. ORA's follow_joint_trajectory queues on ORA's host; here an action runs `r.move(knots, joints=..., times=...)`
in the kernel's queue (kernel.queue, AGENTS.md). ORA's run() must screen every path and the re-check refuses what was
not; here the driver checks every move on every tick, so run() checks only when asked (check=True, cuRobo's own
checker on your world) and does no dry run. Run 01 and 02 first in the same kernel.
"""
import numpy as np

import planner
from planner import curobo, timing
from robot import kernel                                 # fork: the queue (ORA: robot.follow_joint_trajectory's)

DOWN, TOL_M = np.array([0.0, 0.0, -1.0]), 0.01           # TOL_M: how far from its goal a move may end
TIP_M = PAD_INTERVAL_M[1]                                # fork: the fingertip past the TCP (02); ORA's descriptor


def at_contact(r, point, approach, jaw_line=None, arm=ARM):
    """The goal that puts the jaws' contact centre at point: the TCP at point - CONTACT_M * approach, the jaw line as
    measured unless given. fork: 01's from_axes; the measured jaw line is the TCP's y axis."""
    jaw_line = r.state().ee[arm].T[:3, 1] if jaw_line is None else jaw_line
    return from_axes(np.asarray(point, float) - CONTACT_M * approach, approach, jaw_line)


def run(r, rows, *, arm=ARM, caps=timing.FAST, slow=None, touching=False, support_z=None, check=False):
    """Time and queue one path (check=True: check it first); answers at once. rows[0] is where the motion queued last ends (its last row,
    kernel.planned_end()[arm]: plan from it, 05's free_from and line_from); with nothing running or waiting, the
    measured joints, joint_state(r, arm).position[0]. touching: the fingers may touch what the loaded world holds;
    support_z: the support measured under the hand (02), for a path made without a support rule.
    fork: no budget (this robot has none); the optional check is cuRobo's own checker on your world (ORA's
    robot.checks are its host's: screen_path, support_path, contact_path); the motion is an action."""
    trajectory = timing.retime({arm: rows}, caps, slow_caps=slow, r=r, planner=PLANNER)
    if not trajectory.ok:
        raise RuntimeError(f"retime refused: {trajectory.reason}: {trajectory.message}")
    # the timed points from the first row, not the start or the goal: on a straight line of the hand an arm with a
    # spare joint still swings its elbow
    knots, names = trajectory.knots[arm], planner.joints(r, arm)
    if check:                                             # fork: optional; cuRobo's own checker
        found = curobo.RobotCollisionChecker(PLANNER).check(np.vstack([rows[0], knots])[None])
        blocked = ~found.within_limits | (found.self_collision > 0) | ((found.world_collision > 0) & (not touching))
        if support_z is not None:                         # cuRobo has no support rule: your height (fork: by FK)
            tips = tcp_world(arm, knots)[:, :3, 3] + TIP_M * tcp_world(arm, knots)[:, :3, 2]
            blocked[0, 1:] |= tips[:, 2] < support_z - SUPPORT_TOLERANCE_M
        if blocked.any():
            raise RuntimeError(f"checked before anything was queued: rows {np.nonzero(blocked[0])[0].tolist()}")
    times = trajectory.times

    def motion(r):                                        # fork: the action; r is its own connection
        return r.move(knots, joints=names, times=times)
    queued = kernel.queue(motion, name=f"{arm}-path", ends={arm: knots[-1].tolist()})   # queued: no wait, no result
    print({"action": queued.id, "status": queued.status(), "knots": trajectory.ticks,
           "duration_s": trajectory.duration_s})
    return queued, knots[-1]                              # fork: the next segment's first row (ORA: .planned_end[arm])


def arrived(r, action, goal, *, arm=ARM):
    """In the next call, after the motion's report: did it end done, and at goal? The report's text says the same.
    fork: the Action's status() is queued, running, done, stopped or error; .result the move's Result, .error why it
    failed. After a failed or stopped motion the queue behind it is dropped: plan again from the measured joints."""
    miss_m = float(np.linalg.norm(r.state().ee[arm].T[:3, 3] - np.asarray(goal)[:3, 3]))   # measured: queue empty
    print({"action": action.id, "status": action.status(), "result": action.result, "error": action.error,
           "miss_m": miss_m})
    return action.error is None and not action.stopped and not action.running and miss_m <= TOL_M


def worked_refusal(r, block_top_world, support_z):
    """The contact distance added with the wrong sign moves the TCP 2*|CONTACT_M| along the approach from where
    at_contact puts it: into the block where CONTACT_M > 0, above it where CONTACT_M < 0. Your check against 02's
    heights catches the first; the second closes the jaws on air, which the close's report catches (reached its
    width, not stalled): fix the sign. fork: CONTACT_M is 0 here (the TCP is the pads' centre), so the two agree."""
    jaw_line = r.state().ee[ARM].T[:3, 1]                            # as measured, as at_contact takes it
    wrong = from_axes(np.asarray(block_top_world) + CONTACT_M * DOWN, DOWN, jaw_line)
    tip_z = wrong[2, 3] + TIP_M * DOWN[2]
    print({"goal_below_support": tip_z < support_z - SUPPORT_TOLERANCE_M, "fingertip_z": round(tip_z, 4),
           "support_z": support_z})
    return at_contact(r, block_top_world, DOWN)                    # the contact centre at the top
