"""Tutorial 03, where motion runs in the background, for any planner and any robot: check, time and queue the joint
rows your planner's chapter gives (cuRobo's: 01, 02), then verify each motion from its report in your next script.
Here follow_joint_trajectory and gripper_command always queue: they answer at once with a QueuedAction (action_id,
status, planned_end), never with the motion's result, and wait=True is refused (use_background_actions). So no script
waits for a motion: run() queues one and returns, the script plans the next segment from planned_end and queues it too
(05 is the whole way, a grasp and a lift), then ends; you are called as the queue empties, and arrived() reads it.
Copy run() and arrived() into your own lib. Park away from the reset pose: the final state the task contract requires
(every arm at reset, say) is entered only as the last step.
"""
import json

import numpy as np

import robot
from robot import checks, timing

SPEC, DOWN, TOL_M = robot.spec(), np.array([0.0, 0.0, -1.0]), 0.01   # TOL_M: how far from its goal a move may end
ARM, OPEN = SPEC.arms[0], bool(SPEC.get("open_driver"))   # the arm; whether robot.checks is the open driver's own
with open(SPEC.files["descriptor"]) as stream:   # the jaws' contact centre and fingertips, along the approach
    PADS = next(g for g in json.load(stream)["geometry"]["grippers"] if g["end_effector_id"] == f"{ARM}_gripper"
                )["reference_parameters"]
CONTACT_M, TIP_M = PADS["contact_center_distance_m"], PADS["pad_approach_interval_m"][1]


def at_contact(point, approach, jaw_line=None):
    """The goal that puts the jaws' contact centre at point: the tool frame at point - CONTACT_M * approach, the jaw
    line as measured unless given."""
    jaw_line = robot.current().pose(ARM).jaw_line if jaw_line is None else jaw_line
    return robot.Pose.from_axes(np.asarray(point, float) - CONTACT_M * approach, approach, jaw_line)


def run(rows, *, arm=ARM, caps=timing.FAST, slow=None, touching=False, support_z=None, held=None, world=None):
    """Check, time and queue one path; answers at once. rows[0] is where the motion queued last ends (its
    planned_end[arm]: plan from it, 05's free_from and line_from); with nothing running or waiting, the measured
    joints, robot.joint_state(arm).position[0]. touching: the fingers may touch what world (02's grid) holds;
    support_z: the support measured under the hand (02), for a path made without a support rule."""
    budget = robot.budget().native_actions - timing.FAST_SETTLE["native_actions"]
    trajectory = timing.retime({arm: rows}, caps, slow_caps=slow, budget=budget, cut=False)
    if not trajectory.ok:
        raise RuntimeError(f"retime refused: {trajectory.reason}: {trajectory.message}")
    # the timed points from the first row, not the start or the goal: on a straight line of the hand an arm with a
    # spare joint still swings its elbow
    found = [checks.screen_path({arm: np.vstack([rows[0], trajectory.knots[arm]])}, fingers_may_touch=touching)]
    if support_z is not None:                             # cuRobo has no support rule; the open check takes your height
        found.append(checks.support_path({arm: rows}, held=held, **({"support_z_m": support_z} if OPEN else {})))
    if touching:                                          # only the fingers may enter the world
        found.append(checks.contact_path({arm: rows}, world=world))
    if not all(check.clear for check in found):
        raise RuntimeError(f"checked before anything was queued: {[check for check in found if not check.clear]}")
    queued = robot.follow_joint_trajectory(trajectory, fingers_may_touch=touching)   # queued: no wait, no result yet
    print({"action_id": queued.action_id, "status": queued.status, "knots": trajectory.ticks})
    return queued                                         # .planned_end[arm]: the next segment's first row


def arrived(action_id, goal, *, arm=ARM):
    """In the next script, after the motion's report: did it end done, and at goal? The report's text says the same.
    status is queued, running, done, failed, stopped or dropped; results[-1] a trajectory's ok, error_code and
    summary (a jaw's position, stalled, reached_goal); error where it failed. After a failed or stopped motion
    nothing is queued until you have read its report: plan again from the measured joints."""
    motion = robot.action(action_id)
    miss_m = float(np.linalg.norm(robot.current().pose(arm).xyz - goal.xyz))   # measured: the queue is empty now
    print({"action_id": action_id, "status": motion.status, "result": motion.results[-1:], "error": motion.error,
           "miss_m": miss_m})
    return motion.status == "done" and miss_m <= TOL_M


def worked_refusal(block_top_world, support_z):
    """The contact distance added with the wrong sign moves the tool frame 2*|CONTACT_M| along the approach from where
    at_contact puts it: into the block where CONTACT_M > 0, above it where CONTACT_M < 0. Your check against 02's
    heights catches the first; the second closes the jaws on air, which the close's report catches (reached_goal, not
    stalled): fix the sign."""
    jaw_line = robot.current().pose(ARM).jaw_line                    # as measured, as at_contact takes it
    wrong = robot.Pose.from_axes(np.asarray(block_top_world) + CONTACT_M * DOWN, DOWN, jaw_line)
    tip_z = wrong.xyz[2] + TIP_M * DOWN[2]
    print({"goal_below_support": tip_z < support_z - checks.SUPPORT_TOLERANCE_M, "fingertip_z": round(tip_z, 4),
           "support_z": support_z})
    return at_contact(block_top_world, DOWN)                       # the contact centre at the top
