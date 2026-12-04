"""Tutorial 03, for any planner: time a planned path and run it, here in the kernel's queue so the arm moves while you
plan and think. run() retimes the joint rows your planner's chapter gives (cuRobo's: 01, 02) and queues an action that
runs `r.move(knots, joints=..., times=...)`; it answers at once with the Action and the path's last row, where the
next segment starts (kernel.planned_end()[arm] says the same). The action's report comes to you as it ends; arrived()
reads it in a later call. Park away from the start pose: the final state the task requires (every arm back at its
start, say) is entered only as the last step. Run 01 and 02 first in the same kernel.
"""
import numpy as np

import planner
from planner import curobo, timing
from robot import kernel

DOWN = np.array([0.0, 0.0, -1.0])
TIP_M = PAD_INTERVAL_M[1]                                # the fingertip past the TCP (02)


def at_contact(r, point, approach, jaw_line=None, arm=ARM):
    """The goal that puts the jaws' contact centre at point: the TCP at point - CONTACT_M * approach, the jaw line as
    measured unless given (the TCP's y axis)."""
    jaw_line = r.state().ee[arm].T[:3, 1] if jaw_line is None else jaw_line
    return from_axes(np.asarray(point, float) - CONTACT_M * approach, approach, jaw_line)


def run(r, rows, *, arm=ARM, caps=timing.FAST, slow=None, touching=False, support_z=None, check=False):
    """Time and queue one path; answers at once with (Action, last row). rows[0] is where the motion queued last ends
    (kernel.planned_end()[arm]) or, with nothing running or waiting, the measured joints. check=True first asks
    cuRobo's own checker about the timed points (the limits, the arm itself, the loaded world; touching: the world
    may be touched) and, with support_z, the fingertips' height against the support measured under the hand (02)."""
    trajectory = timing.retime({arm: rows}, caps, slow_caps=slow, r=r, planner=PLANNER)
    if not trajectory.ok:
        raise RuntimeError(f"retime refused: {trajectory.reason}: {trajectory.message}")
    knots, names = trajectory.knots[arm], planner.joints(r, arm)
    if check:          # the timed points from the first row: on a straight line of the hand the elbow still swings
        found = curobo.RobotCollisionChecker(PLANNER).check(np.vstack([rows[0], knots])[None])
        blocked = ~found.within_limits | (found.self_collision > 0) | ((found.world_collision > 0) & (not touching))
        if support_z is not None:                         # cuRobo has no support rule: your height, by FK
            T = tcp_world(arm, knots)
            blocked[0, 1:] |= (T[:, :3, 3] + TIP_M * T[:, :3, 2])[:, 2] < support_z - SUPPORT_TOLERANCE_M
        if blocked.any():
            raise RuntimeError(f"checked before anything was queued: rows {np.nonzero(blocked[0])[0].tolist()}")
    times = trajectory.times

    def motion(r):                                        # the action; r is its own connection
        return r.move(knots, joints=names, times=times)
    queued = kernel.queue(motion, name=f"{arm}-path", ends={arm: knots[-1].tolist()})
    print({"action": queued.id, "status": queued.status(), "knots": trajectory.ticks,
           "duration_s": trajectory.duration_s})
    return queued, knots[-1]


def arrived(r, action, goal, *, arm=ARM):
    """In a later call, after the action's report: how it ended (status() is queued, running, done, stopped or error;
    .result the move's Result, .error what it raised) and how far the TCP is from goal now. After a failed or stopped
    action the queue behind it is dropped: plan again from the measured joints."""
    miss_m = float(np.linalg.norm(r.state().ee[arm].T[:3, 3] - np.asarray(goal)[:3, 3]))
    print({"action": action.id, "status": action.status(), "result": action.result, "error": action.error,
           "miss_m": miss_m})
    return miss_m


def worked_refusal(r, block_top_world, support_z):
    """The contact distance added with the wrong sign moves the TCP 2*|CONTACT_M| along the approach from where
    at_contact puts it: into the block where CONTACT_M > 0, above it where CONTACT_M < 0. A height check against 02's
    support catches the first; the second closes the jaws on air, which the close's Result shows (it reaches its
    width, not stalled): fix the sign. Here CONTACT_M is 0 (the TCP is the pads' centre), so the two agree."""
    jaw_line = r.state().ee[ARM].T[:3, 1]
    wrong = from_axes(np.asarray(block_top_world) + CONTACT_M * DOWN, DOWN, jaw_line)
    tip_z = wrong[2, 3] + TIP_M * DOWN[2]
    print({"goal_below_support": tip_z < support_z - SUPPORT_TOLERANCE_M, "fingertip_z": round(tip_z, 4),
           "support_z": support_z})
    return at_contact(r, block_top_world, DOWN)
