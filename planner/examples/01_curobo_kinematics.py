"""Tutorial 01, cuRobo's chapter: state, FK, IK of a batch from explicit seeds, an approach-tilt cone, the twin, a
reach map; and 03's plan step, a free path and a straight line as joint rows. Every pose is taken from where the
robot is measured, never typed: another robot's workspace is not this one's.

planner.curobo is cuRobo's client (/opt/robot-api/planner/curobo_client.py): poses in the arm's base frame, quaternions
w, x, y, z. A curobo.Pose is a batch (.position n x 3, .quaternion n x 4), from_matrix and from_xyzw its constructors;
a pose of this robot is a 4 x 4 world matrix of the TCP. Yours go in /workspace.

fork: from ORA's ora/policy/tutorials/primitives-v1/01_curobo_kinematics.py (ORA 09cb6a24f); each change is marked
`fork:`. Run it in the kernel (`python -m robot.kernel /opt/robot-api/planner/examples/01_curobo_kinematics.py`):
its names stay in the kernel's namespace, PLANNER among them, for later calls and for kernel.queue(fn). ORA's `robot`
package is module-level; here every function that reads the robot takes `r`, the call's or the action's connection
(a kernel call closes the connections it opens).
"""
import numpy as np
from scipy.spatial.transform import Rotation

import planner                                         # fork: ORA's `robot.curobo` is `planner.curobo` here
from planner import curobo

ARM, MAX_STEP_RAD = "left", 0.25                       # fork: the arm (r.description["arms"]); a line's step
PLANNER = globals().get("PLANNER") or planner.connect()   # fork: one per kernel, kept in its namespace (two requests)
JOINTS = len(PLANNER.joint_names)
LIMITS = np.asarray(PLANNER.kinematics.get_joint_limits().position)   # fork: (2, joints), ORA's spec.joint_limits_rad.T
CONTACT_M = 0.0     # fork: the TCP is the pads' centre (MANUAL, Tool point); ORA reads the jaws' contact centre from
                    # its descriptor file


def joint_state(r, arm):
    """fork: ORA's robot.joint_state(arm): the measured joints as the planner's JointState (either arm: the planner's
    joint i is the arm's joint i)."""
    return curobo.JointState.from_position(r.state().q(planner.joints(r, arm))[None], joint_names=PLANNER.joint_names)


def from_axes(point, approach, jaw_line):
    """fork: ORA's robot.Pose.from_axes: the TCP at point, its z axis along approach (where the fingers point), its
    y axis along the jaw line (the jaws close along the TCP's y), as a 4 x 4 world pose."""
    z = np.asarray(approach, float) / np.linalg.norm(approach)
    y = np.asarray(jaw_line, float) - np.dot(jaw_line, z) * z
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([np.cross(y, z), y, z]), point
    return T


def goal(arm, poses):
    """World TCP poses (4 x 4) as one goal batch of the planner's tool frame in the arm's base frame (w, x, y, z).
    fork: the planner's tool frame is the TCP turned by planner.TCP_TO_PLANNER."""
    base = PLANNER.arm_bases[arm].inverse().multiply(curobo.Pose.from_matrix(
        np.asarray(poses, float).reshape(-1, 4, 4) @ planner.TCP_TO_PLANNER))
    return curobo.GoalToolPose.from_poses({PLANNER.tool_frames[0]: base}, ordered_tool_frames=PLANNER.tool_frames)


def tcp_world(arm, rows):
    """fork: FK of joint rows as world TCP poses (n x 4 x 4): the planner's tool frame carried to the world by the
    arm's base, turned back to the TCP."""
    state = PLANNER.compute_kinematics(curobo.JointState.from_position(np.atleast_2d(rows),
                                                                       joint_names=PLANNER.joint_names))
    tool = PLANNER.arm_bases[arm].multiply(state.tool_poses.get_link_pose(PLANNER.tool_frames[0]))
    return tool.get_matrix() @ np.linalg.inv(planner.TCP_TO_PLANNER)


def free_world():
    """A grid free everywhere (signed distance > 0): the planner's world until you load one from the depth (02)."""
    cache = PLANNER.collision_cache["voxel"]             # the one voxel layer the planner's world loads into
    free = np.ones([round(dim / cache["voxel_size"]) for dim in cache["dims"]], np.float16)
    return curobo.Scene(voxel=[curobo.VoxelGrid("free", None, cache["dims"], cache["voxel_size"], free)])


def check_frames(r, arm):
    """FK of the measured joints, into the world by the arm's base, against the measured pose: a frame bug shows."""
    state = PLANNER.compute_kinematics(joint_state(r, arm))
    measured = r.state().ee[arm].T                       # fork: ORA's robot.current().pose(arm)
    error_m = float(np.linalg.norm(tcp_world(arm, joint_state(r, arm).position)[0][:3, 3] - measured[:3, 3]))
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
    return [from_axes(np.asarray(point) - distance_m * a, a, sign * jaw)          # fork: from_axes above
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
    q, (low, high) = result.solution, LIMITS[:, -1]     # (goals, seeds, joints); fork: the planner's limits
    cost = np.abs(q - np.asarray(seed_row)).sum(axis=-1) - np.minimum(q[..., -1] - low, high - q[..., -1])
    cost[~result.success] = np.inf
    return tuple(int(i) for i in np.unravel_index(np.argmin(cost), cost.shape)) if np.isfinite(cost).any() else None


def reach_map(r, arm, dxs, dys):
    """Which x-y offsets (m) from where the tool frame is now it reaches, at its height and turned as measured: the
    whole grid one solve_pose."""
    here = r.state().ee[arm].T                           # fork: ORA's robot.current().pose(arm)
    poses = []
    for dx in dxs:
        for dy in dys:
            T = here.copy()
            T[:3, 3] += [dx, dy, 0.0]
            poses.append(T)
    return solve(arm, poses, joint_state(r, arm), seeds=1).success.any(axis=1).reshape(len(dxs), len(dys))


def free_path(r, arm, pose, start=None):
    """cuRobo's collision-free route from the measured joints to pose in the loaded world: joint rows, start first.
    fork: start, a joint row, plans from there instead (where a queued action leaves the arm:
    kernel.planned_end()[arm])."""
    start = joint_state(r, arm) if start is None else curobo.JointState.from_position(
        np.asarray(start, float)[None], joint_names=PLANNER.joint_names)
    plan = PLANNER.plan_pose(goal(arm, [pose]), start)
    if plan is None or not plan.success.all():               # None: no IK; else its best path, which collides
        clear = curobo.RobotCollisionChecker(PLANNER).validate(start.position[None]).all()   # the start itself
        raise RuntimeError(f"{'no IK solved the goal' if plan is None else 'no clear path'}; start clear: {clear}")
    return plan.get_interpolated_plan().position


def straight_path(r, arm, pose, step_m=0.003, start=None):
    """The tool frame in a straight line from where it is to pose, the orientation held: IK of every point in one
    call, then the chain in your loop: each takes its solved seed nearest the last row; a larger step flips a branch.
    fork: start as free_path's; where it is: the FK of the start row."""
    start = joint_state(r, arm) if start is None else curobo.JointState.from_position(
        np.asarray(start, float)[None], joint_names=PLANNER.joint_names)
    here = tcp_world(arm, start.position)[0][:3, 3]
    count = max(2, int(np.ceil(np.linalg.norm(pose[:3, 3] - here) / step_m)))
    line = []
    for k in range(1, count + 1):                        # fork: 4 x 4 poses, the orientation of pose
        T = np.array(pose, float)
        T[:3, 3] = here + (pose[:3, 3] - here) * k / count
        line.append(T)
    ik, rows = PLANNER.ik_solver.solve_pose(goal(arm, line), current_state=start, return_seeds=4), [start.position[0]]
    for k in range(count):
        step = np.where(ik.success[k], np.abs(ik.solution[k] - rows[-1]).max(axis=1), np.inf)
        if step.min() > MAX_STEP_RAD:
            raise RuntimeError(f"no straight line: pose {k} {'flips a branch' if ik.success[k].any() else 'has no IK'}")
        rows.append(ik.solution[k, int(np.argmin(step))])
    return np.array(rows)


def example(r, offset_m=(0.06, 0.04, -0.03)):
    """The contact centre offset_m from where it is now (in a task: above what 02 measured), from within 30 degrees
    of the approach measured, the jaw line as measured: pose, joints."""
    PLANNER.update_world(free_world())                   # IK checks the world the planner holds: load one first
    check_frames(r, ARM)
    here, d = r.state().ee[ARM].T, CONTACT_M             # fork: the measured TCP; the contact distance above
    approach = here[:3, 2]                               # fork: the TCP's z axis is where the fingers point
    point = here[:3, 3] + d * approach + np.asarray(offset_m)            # the contact centre, moved
    poses = contact_poses(point, cone(approach, 30.0), here[:3, 1], d)   # fork: the jaw line is the TCP's y axis
    measured = joint_state(r, ARM)
    turn = np.eye(JOINTS)[-1] * (-np.pi if measured.position[0, -1] > 0 else np.pi)    # the wrist half a turn round
    roll = np.clip(measured.position + turn, *LIMITS)                                  # another branch, in limits
    for seed in (measured, curobo.JointState.from_position(roll, joint_names=PLANNER.joint_names)):
        result = solve(ARM, poses, seed)
        if (found := best(result, seed.position[0])) is not None:
            return poses[found[0]], result.solution[found]
    return None, None          # nothing solves: a smaller offset, a wider cone, the other arm (04_debugging.md)
