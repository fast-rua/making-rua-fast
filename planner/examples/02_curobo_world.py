"""Tutorial 02, cuRobo's chapter: what the planner sees: a world from depth, the support height, a thin object, a held
object. On a cup and a coaster: back-project the depth, drop the robot's points, voxelise into the planner's layer,
carve the cup out (to reach into it) or keep only it (to measure it), each by its pixel mask (mask, ~mask), a region
by one array test: never a Python loop over points (seconds). cuRobo sees the grid you load, nothing else: no support,
no other arm, and space no camera has seen is free to it."""
import json

import numpy as np
from scipy import ndimage, spatial

import robot
from robot import checks, curobo

SPEC, PLANNER = robot.spec(), curobo.MotionPlanner.connect()       # the planner's one voxel layer is of fixed size:
VOXEL_M, DIMS = PLANNER.collision_cache["voxel"]["voxel_size"], np.asarray(PLANNER.collision_cache["voxel"]["dims"])
ARM = SPEC.arms[0]
FIXED = next(camera["public_name"] for camera in SPEC.cameras if camera["mounting"] == "fixed_world")  # not on an arm
with open(SPEC.files["descriptor"]) as stream:   # each jaw's geometry, from the robot's own file
    JAWS = {g["end_effector_id"]: g["reference_parameters"] for g in json.load(stream)["geometry"]["grippers"]}


def backproject(camera, mask=None):
    """World points (N x 3) of the camera's valid depth pixels; only those in mask where one is given."""
    depth, calibration = robot.depth(camera), robot.calibration(camera)  # current().camera(c).calibration is a dict
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0) & (True if mask is None else mask))
    z, K = depth[v, u].astype(float), calibration.K
    rays = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)])
    return (calibration.camera_to_world @ rays)[:3].T


def without_robot(points, margin_m=0.03):
    """The points off every arm: beyond each collision sphere at the measured joints, plus margin_m. One KD-tree of
    the points, one ball query a sphere: a distance per sphere over the whole cloud takes thirty times as long."""
    tree, hit = spatial.cKDTree(points, balanced_tree=False, compact_nodes=False), []
    for arm in SPEC.arms:
        spheres = PLANNER.compute_kinematics(robot.joint_state(arm)).robot_spheres.reshape(-1, 4)
        centres, reach = PLANNER.arm_bases[arm].transform_points(spheres[:, :3]), spheres[:, 3] + margin_m
        hit += list(tree.query_ball_point(centres[reach > 0], reach[reach > 0]))    # an empty held slot: radius < 0
    return np.delete(points, np.concatenate([[], *hit]).astype(int), axis=0)


def voxelize(points, arm, centre, camera=None, behind_m=0.02):
    """A bool grid of the planner's layer (DIMS on the arm's base axes, centred at centre in that frame) of the world
    points; with the camera each point fills behind_m behind itself too: what a camera cannot see is not free. Space no
    camera saw stays empty here: keep a path over what the depth shows, or look first with a camera on the arm."""
    base, corner, shape = PLANNER.arm_bases[arm].inverse(), np.asarray(centre) - DIMS / 2, np.round(DIMS / VOXEL_M)
    cells, rays, grid = (base.transform_points(points) - corner) / VOXEL_M, 0.0, np.zeros(shape.astype(int), bool)
    if camera is not None:                                # the cloud in voxels, once; then a voxel a step along a ray
        eye = (base.transform_points(robot.calibration(camera).camera_to_world[None, :3, 3]) - corner) / VOXEL_M
        rays = (cells - eye) / np.linalg.norm(cells - eye, axis=1, keepdims=True)
    for step in range(1 if camera is None else int(behind_m / VOXEL_M + 1e-9) + 1):
        index = np.floor(cells + rays * step).astype(int)
        grid[tuple(index[((index >= 0) & (index < shape)).all(axis=1)].T)] = True
    return grid


def planner_world(grid, centre, name="depth", clamp_m=0.15):
    """A grid of at least one voxel as cuRobo's world: signed distance (m, negative inside, the surface half a voxel
    off each centre) up to clamp_m, past any sphere's reach, so only the box that far around the occupied voxels is
    transformed; for PLANNER.update_world and checks.contact_path(world=...)."""
    reach, found = int(np.ceil(clamp_m / VOXEL_M)), np.argwhere(grid)
    box = tuple(slice(max(a - reach, 0), b + reach + 1) for a, b in zip(found.min(axis=0), found.max(axis=0)))
    near = ndimage.distance_transform_edt(~grid[box]) - ndimage.distance_transform_edt(grid[box]) - 0.5
    sdf = np.full(grid.shape, reach * VOXEL_M, np.float16)
    sdf[box] = np.minimum(near, reach) * VOXEL_M
    return curobo.Scene(voxel=[curobo.VoxelGrid(name, [*centre, 1, 0, 0, 0], DIMS, VOXEL_M, sdf)])


def support_height(camera, mask):
    """The surface an object stands on: the median height of the depth in a ring just outside its mask."""
    ring = ndimage.binary_dilation(mask, iterations=6) & ~ndimage.binary_dilation(mask, iterations=2)
    return float(np.median(backproject(camera, ring)[:, 2]))


def thin_object_claim(camera, mask, thickness_m, arm=ARM):
    """A thin object (the coaster) as a claim you state and check: its pixels stay out of your grid (and, the edit, of
    ORA's world where served), the surface its support; a pinch at mid-thickness keeps the fingertips in tolerance."""
    pads, support_z = JAWS[f"{arm}_gripper"], support_height(camera, mask)
    low, high = pads["pad_approach_interval_m"]
    assert 0 < thickness_m <= high - low, "thin means thinner than the pads are long; anything else is grasped"
    pinch_z = support_z + thickness_m / 2
    tip_z = pinch_z - (high - pads["contact_center_distance_m"])        # the fingertips, below the contact centre
    assert tip_z >= support_z - checks.SUPPORT_TOLERANCE_M, f"fingertips {support_z - tip_z:.4f} m too deep"
    return robot.world.edit(remove={camera: mask}), pinch_z


def held_spheres(size_m, arm=ARM):
    """A grasped block (size_m along the approach, closing and third axes) as tool-frame spheres [x, y, z, r]: hold()
    them once the jaw holds it, and give them as a check's held=; left out, nothing is."""
    axes = np.array([SPEC.local_axes["approach"], SPEC.local_axes["closing"]], float)
    axes, radius = np.vstack([axes, np.cross(axes[0], axes[1])]), min(size_m) / 2
    steps = [np.linspace(radius - s / 2, s / 2 - radius, max(1, round(s / (2 * radius)))) for s in size_m]
    return [[*(JAWS[f"{arm}_gripper"]["contact_center_distance_m"] * axes[0] + np.array([a, c, t]) @ axes), radius]
            for a in steps[0] for c in steps[1] for t in steps[2]]


def hold(arm, spheres):
    """What the jaw now holds, in every IK, plan and check of the planner after it, the jaw as measured. Let go:
    PLANNER.attachment_manager.detach(), then PLANNER.update_locked_joints() (the robot file's: the open jaw)."""
    PLANNER.attachment_manager.update(spheres)
    PLANNER.update_locked_joints(SPEC.finger_joints_at(robot.gripper_state(arm).opening))


def example(goal, camera=FIXED, arm=ARM):
    """Plan to goal (01's goal(arm, [pose])) in a world from the depth without the cup: plan (None: no IK), top,
    support, world."""
    cup = robot.vision.ground(camera, "cup").best or robot.handoff("no cup in view", camera=camera)
    mask = robot.current().target(cup.target_ref).mask
    cup_points = backproject(camera, mask)                                    # keep: the cup alone
    top_z, support_z = float(np.percentile(cup_points[:, 2], 98)), support_height(camera, mask)
    floor = [[*cup_points.mean(axis=0)[:2], support_z - 2 * VOXEL_M]]        # just under the support, base axes
    centre = PLANNER.arm_bases[arm].inverse().transform_points(floor)[0] + [0, 0, DIMS[2] / 2]
    world = planner_world(voxelize(without_robot(backproject(camera, ~mask)), arm, centre, camera), centre)
    PLANNER.update_world(world)                                               # carved: all but the cup
    return PLANNER.plan_pose(goal, robot.joint_state(arm)), top_z, support_z, world
