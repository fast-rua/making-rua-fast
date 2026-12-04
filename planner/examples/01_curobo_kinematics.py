"""Tutorial 01, cuRobo's chapter: state, FK, IK of a batch from explicit seeds, an approach-tilt cone, the twin, a
reach map; and 03's plan step, a free path and a straight line as joint rows. Every pose is taken from where the
robot is measured, never typed: another robot's workspace is not this one's.

robot.curobo is cuRobo's client (/ora/lib/curobo_client.py): poses in the arm's base frame, quaternions w, x, y, z.
A curobo.Pose is a batch (.position n x 3, .quaternion n x 4, no .xyz), from_xyzw its constructor alone: a robot.Pose
is robot.Pose([x, y, z, qx, qy, qz, qw]). Signatures: /ora/robot.pyi; robot facts: /ora/robot/. Yours go in /work."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

import robot
from robot import curobo

SPEC = robot.spec()                                    # /ora/robot/spec.json, read once
ARM, JOINTS, MAX_STEP_RAD = SPEC.arms[0], len(SPEC.joint_names), 0.25   # the arm; a row; a line's step between poses
PLANNER = curobo.MotionPlanner.connect()               # the episode's planner, once per program (two queries)
with open(SPEC.files["descriptor"]) as stream:         # the jaws' contact centre, from the robot's own file
    JAWS = {g["end_effector_id"]: g["reference_parameters"] for g in json.load(stream)["geometry"]["grippers"]}


def goal(arm, poses):
    """World robot.Poses (x, y, z, w) of the tool frame as one goal batch in the arm's base frame (w, x, y, z)."""
    base = PLANNER.arm_bases[arm].inverse().multiply(curobo.Pose.from_xyzw([pose.tolist() for pose in poses]))
    return curobo.GoalToolPose.from_poses({SPEC.tool_frame: base}, ordered_tool_frames=PLANNER.tool_frames)


def free_world():
    """A grid free everywhere (signed distance > 0): the planner's world until you load one from the depth (02)."""
    cache = PLANNER.collision_cache["voxel"]             # the one voxel layer the planner's world loads into
    free = np.ones([round(dim / cache["voxel_size"]) for dim in cache["dims"]], np.float16)
    return curobo.Scene(voxel=[curobo.VoxelGrid("free", None, cache["dims"], cache["voxel_size"], free)])


def check_frames(arm):
    """FK of the measured joints, into the world by the arm's base, against the measured pose: a frame bug shows."""
    state = PLANNER.compute_kinematics(robot.joint_state(arm))
    tool = PLANNER.arm_bases[arm].multiply(state.tool_poses.get_link_pose(SPEC.tool_frame))
    error_m = float(np.linalg.norm(tool.position[0] - robot.current().pose(arm).xyz))
    print({"fk_vs_measured_m": round(error_m, 4), "collision_spheres": state.robot_spheres.shape[-2]})


def cone(axis, half_angle_deg, rings=2, per_ring=6):
    """Unit approach directions within half_angle_deg of axis: the axis first, then rings of growing tilt."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    side = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    tilts = np.radians(half_angle_deg) * np.arange(1, rings + 1) / rings
    tilted = [Rotation.from_rotvec(tilt * side / np.linalg.norm(side)).apply(axis) for tilt in tilts]
    turns = np.linspace(0.0, 2 * np.pi, per_ring, endpoint=False)
    return np.array([axis, *(Rotation.from_rotvec(turn * axis).apply(ring) for ring in tilted for turn in turns)])


def contact_poses(point, approaches, jaw_hint, distance_m, twin=True):
    """World poses putting the contact centre at point, one per approach; with twin also the jaw line reversed, a
    half-turn about the approach: the same grasp for empty jaws, a different pose for anything held."""
    approaches = np.asarray(approaches, float)
    jaws = [np.asarray(jaw_hint, float) - np.dot(jaw_hint, a) * a for a in approaches]
    return [robot.Pose.from_axes(np.asarray(point) - distance_m * a, a, sign * jaw)
            for a, jaw in zip(approaches, jaws) for sign in ((1.0, -1.0) if twin else (1.0,))]


def solve(arm, poses, seed, seeds=4):
    """IK of every pose in one call (one query) from seed, in the planner's world: success, feasible per goal, seed."""
    PLANNER.reset_seed()                                 # the same seeds every time: a repeatable answer
    result = PLANNER.ik_solver.solve_pose(goal(arm, poses), current_state=seed, return_seeds=seeds)
    solved, feasible = result.success.any(axis=1), result.feasible.any(axis=1)   # feasible, unsolved: missed the pose
    print({"seed": np.round(seed.position[0], 2).tolist(), "solved": int(solved.sum()), "of": len(poses),
           "feasible_not_solved": int((feasible & ~solved).sum()), "error_m": float(result.position_error.min())})
    return result


def best(result, seed_row):
    """The solved (goal, seed) moving the joints least from seed_row, the last joint (the wrist roll) off its limits."""
    q, (low, high) = result.solution, SPEC.joint_limits_rad[-1]       # (goals, seeds, joints)
    cost = np.abs(q - np.asarray(seed_row)).sum(axis=-1) - np.minimum(q[..., -1] - low, high - q[..., -1])
    cost[~result.success] = np.inf
    return tuple(int(i) for i in np.unravel_index(np.argmin(cost), cost.shape)) if np.isfinite(cost).any() else None


def reach_map(arm, dxs, dys):
    """Which x-y offsets (m) from where the tool frame is now it reaches, at its height and turned as measured: the
    whole grid one solve_pose."""
    here = robot.current().pose(arm)
    poses = [robot.Pose(here.xyz + [dx, dy, 0.0], here.xyzw) for dx in dxs for dy in dys]
    return solve(arm, poses, robot.joint_state(arm), seeds=1).success.any(axis=1).reshape(len(dxs), len(dys))


def free_path(arm, pose):
    """cuRobo's collision-free route from the measured joints to pose in the loaded world: joint rows, start first."""
    start = robot.joint_state(arm)
    plan = PLANNER.plan_pose(goal(arm, [pose]), start)
    if plan is None or not plan.success.all():               # None: no IK; else its best path, which collides
        clear = curobo.RobotCollisionChecker(PLANNER).validate(start.position[None]).all()   # the start itself
        raise RuntimeError(f"{'no IK solved the goal' if plan is None else 'no clear path'}; start clear: {clear}")
    return plan.get_interpolated_plan().position


def straight_path(arm, pose, step_m=0.003):
    """The tool frame in a straight line from where it is to pose, the orientation held: IK of every point in one
    call, then the chain in your loop: each takes its solved seed nearest the last row; a larger step flips a branch."""
    start, here = robot.joint_state(arm), robot.current().pose(arm).xyz
    count = max(2, int(np.ceil(np.linalg.norm(pose.xyz - here) / step_m)))
    line = [robot.Pose(here + (pose.xyz - here) * k / count, pose.xyzw) for k in range(1, count + 1)]
    ik, rows = PLANNER.ik_solver.solve_pose(goal(arm, line), current_state=start, return_seeds=4), [start.position[0]]
    for k in range(count):
        step = np.where(ik.success[k], np.abs(ik.solution[k] - rows[-1]).max(axis=1), np.inf)
        if step.min() > MAX_STEP_RAD:
            raise RuntimeError(f"no straight line: pose {k} {'flips a branch' if ik.success[k].any() else 'has no IK'}")
        rows.append(ik.solution[k, int(np.argmin(step))])
    return np.array(rows)


def example(offset_m=(0.06, 0.04, -0.03)):
    """The contact centre offset_m from where it is now (in a task: above what 02 measured), from within 30 degrees
    of the approach measured, the jaw line as measured: pose, joints."""
    PLANNER.update_world(free_world())                   # IK checks the world the planner holds: load one first
    check_frames(ARM)
    here, d = robot.current().pose(ARM), JAWS[f"{ARM}_gripper"]["contact_center_distance_m"]
    approach = np.asarray(here.approach, float)
    point = here.xyz + d * approach + np.asarray(offset_m)               # the contact centre, moved
    poses = contact_poses(point, cone(approach, 30.0), np.asarray(here.jaw_line, float), d)
    measured = robot.joint_state(ARM)
    turn = np.eye(JOINTS)[-1] * (-np.pi if measured.position[0, -1] > 0 else np.pi)    # the wrist half a turn round
    roll = np.clip(measured.position + turn, *SPEC.joint_limits_rad.T)                 # another branch, in limits
    for seed in (measured, curobo.JointState.from_position(roll, joint_names=PLANNER.joint_names)):
        result = solve(ARM, poses, seed)
        if (found := best(result, seed.position[0])) is not None:
            return poses[found[0]], result.solution[found]
    return None, None          # nothing solves: a smaller offset, a wider cone, another arm if any (04_debugging.md)
