"""Tutorial 02, cuRobo's chapter: what the planner sees: a world from depth, the support height, a thin object, a held
object. On a cup and a coaster: back-project the depth, drop the robot's points, voxelise into the planner's layer,
carve the cup out (to reach into it) or keep only it (to measure it), each by its pixel mask (mask, ~mask), a region
by one array test: never a Python loop over points (seconds). cuRobo sees the grid you load, nothing else: no support,
no other arm, and space no camera has seen is free to it.

fork: from ORA's ora/policy/tutorials/primitives-v1/02_curobo_world.py (ORA 09cb6a24f); each change is marked
`fork:`. Run 01 first in the same kernel (PLANNER, ARM, CONTACT_M, joint_state, tcp_world and goal are its), then this
file. Depth comes from `r.cameras()`: a Frame's depth, K and T are one grab, so the functions take a frame where ORA's
take a camera name. WORLD keeps the last world you loaded, so later calls (and kernel.queue actions) reuse it.
"""
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage, spatial

import planner
from planner import curobo

VOXEL_M, DIMS = PLANNER.collision_cache["voxel"]["voxel_size"], np.asarray(PLANNER.collision_cache["voxel"]["dims"])
FIXED = "top"                        # fork: a camera on no arm (r.description["cameras"]); ORA reads spec.cameras
SUPPORT_TOLERANCE_M = 0.01           # fork: ORA's robot.checks.SUPPORT_TOLERANCE_M (ORA's checks are its host's)
PAD_INTERVAL_M = (-0.083, 0.002)     # fork: the pads along the approach from the TCP, up the finger to its tip (the
                                     # tip 2 mm past the TCP); ORA reads pad_approach_interval_m from its descriptor
WORLD = globals().get("WORLD")       # fork: the world loaded last, {"scene", "centre", "arm"}, kept in the kernel


def backproject(frame, mask=None):
    """World points (N x 3) of the frame's valid depth pixels; only those in mask where one is given.
    fork: the Frame's own back-projection (MANUAL, Cameras and point clouds) of one r.cameras() grab."""
    return frame.points(mask)


def without_robot(r, points, margin_m=0.03):
    """The points off every arm: beyond each collision sphere at the measured joints, plus margin_m. One KD-tree of
    the points, one ball query a sphere: a distance per sphere over the whole cloud takes thirty times as long."""
    tree, hit = spatial.cKDTree(points, balanced_tree=False, compact_nodes=False), []
    for arm in r.description["arms"]:                    # fork: the arms; ORA's spec.arms
        spheres = PLANNER.compute_kinematics(joint_state(r, arm)).robot_spheres.reshape(-1, 4)
        centres, reach = PLANNER.arm_bases[arm].transform_points(spheres[:, :3]), spheres[:, 3] + margin_m
        hit += list(tree.query_ball_point(centres[reach > 0], reach[reach > 0]))    # an empty held slot: radius < 0
    return np.delete(points, np.concatenate([[], *hit]).astype(int), axis=0)


def voxelize(points, arm, centre, frame=None, behind_m=0.02):
    """A bool grid of the planner's layer (DIMS on the arm's base axes, centred at centre in that frame) of the world
    points; with the frame each point fills behind_m behind itself too: what a camera cannot see is not free. Space no
    camera saw stays empty here: keep a path over what the depth shows, or look first with a camera on the arm.
    fork: the frame the points came from (its T) where ORA names the camera."""
    base, corner, shape = PLANNER.arm_bases[arm].inverse(), np.asarray(centre) - DIMS / 2, np.round(DIMS / VOXEL_M)
    cells, rays, grid = (base.transform_points(points) - corner) / VOXEL_M, 0.0, np.zeros(shape.astype(int), bool)
    if frame is not None:                                 # the cloud in voxels, once; then a voxel a step along a ray
        eye = (base.transform_points(np.asarray(frame.T)[None, :3, 3]) - corner) / VOXEL_M
        rays = (cells - eye) / np.linalg.norm(cells - eye, axis=1, keepdims=True)
    for step in range(1 if frame is None else int(behind_m / VOXEL_M + 1e-9) + 1):
        index = np.floor(cells + rays * step).astype(int)
        grid[tuple(index[((index >= 0) & (index < shape)).all(axis=1)].T)] = True
    return grid


def planner_world(grid, centre, name="depth", clamp_m=0.15):
    """A grid of at least one voxel as cuRobo's world: signed distance (m, negative inside, the surface half a voxel
    off each centre) up to clamp_m, past any sphere's reach, so only the box that far around the occupied voxels is
    transformed; for PLANNER.update_world (fork: and RobotCollisionChecker; ORA's checks.contact_path is its host's)."""
    reach, found = int(np.ceil(clamp_m / VOXEL_M)), np.argwhere(grid)
    box = tuple(slice(max(a - reach, 0), b + reach + 1) for a, b in zip(found.min(axis=0), found.max(axis=0)))
    near = ndimage.distance_transform_edt(~grid[box]) - ndimage.distance_transform_edt(grid[box]) - 0.5
    sdf = np.full(grid.shape, reach * VOXEL_M, np.float16)
    sdf[box] = np.minimum(near, reach) * VOXEL_M
    return curobo.Scene(voxel=[curobo.VoxelGrid(name, [*centre, 1, 0, 0, 0], DIMS, VOXEL_M, sdf)])


def for_arm(world, arm):
    """fork: the same world for the other arm. One planner serves both arms, its world one grid in one arm's base;
    the bases differ by a shift here (r.description["arms"][arm]["T_world_base"]), so the grid is moved, not rebuilt."""
    voxel = world["scene"].voxel[0]
    centre_world = PLANNER.arm_bases[world["arm"]].transform_points(np.asarray(world["centre"])[None])
    centre = PLANNER.arm_bases[arm].inverse().transform_points(centre_world)[0]
    scene = curobo.Scene(voxel=[curobo.VoxelGrid(voxel.name, [*centre, 1, 0, 0, 0], voxel.dims, voxel.voxel_size,
                                                 voxel.feature_tensor)])
    return {"scene": scene, "centre": centre, "arm": arm}


def support_height(frame, mask):
    """The surface an object stands on: the median height of the depth in a ring just outside its mask."""
    ring = ndimage.binary_dilation(mask, iterations=6) & ~ndimage.binary_dilation(mask, iterations=2)
    return float(np.median(backproject(frame, ring)[:, 2]))


def thin_object_claim(frame, mask, thickness_m, arm=ARM):
    """A thin object (the coaster) as a claim you state and check: its pixels stay out of your grid, the surface its
    support; a pinch at mid-thickness keeps the fingertips in tolerance.
    fork: ORA also removes them from ORA's own world (robot.world.edit), which this robot does not have: leave the
    mask out of the points you voxelise (backproject(frame, ~mask))."""
    support_z = support_height(frame, mask)
    low, high = PAD_INTERVAL_M
    assert 0 < thickness_m <= high - low, "thin means thinner than the pads are long; anything else is grasped"
    pinch_z = support_z + thickness_m / 2
    tip_z = pinch_z - (high - CONTACT_M)                                # the fingertips, below the contact centre
    assert tip_z >= support_z - SUPPORT_TOLERANCE_M, f"fingertips {support_z - tip_z:.4f} m too deep"
    return pinch_z


def _gripper_from_tcp(r, arm):
    """fork: the TCP in the held link's frame. The planner holds a load on `attached_object`, fixed to the gripper
    link (`PLANNER.identity()`'s robot_overrides), and curobo_client takes held spheres in that link's frame; the TCP's
    place on the gripper is the URDF's `<arm>_tcp_joint` (r.description["arms"][arm]["urdf"])."""
    joint = next(j for j in ET.parse(r.description["arms"][arm]["urdf"]).getroot().findall("joint")
                 if j.get("name") == f"{arm}_tcp_joint")
    from scipy.spatial.transform import Rotation
    origin = joint.find("origin")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
    T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return T


def held_spheres(r, size_m, arm=ARM):
    """A grasped block (size_m along the approach, closing and third axes) as spheres [x, y, z, r] of the held link:
    hold() them once the jaw holds it; left out, nothing is.
    fork: the TCP's axes are approach z and jaw line y (ORA: spec.local_axes), and the spheres are carried from the
    TCP into the held link's frame (_gripper_from_tcp)."""
    axes = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    axes, radius = np.vstack([axes, np.cross(axes[0], axes[1])]), min(size_m) / 2
    steps = [np.linspace(radius - s / 2, s / 2 - radius, max(1, round(s / (2 * radius)))) for s in size_m]
    tcp = [[*(CONTACT_M * axes[0] + np.array([a, c, t]) @ axes), radius]
           for a in steps[0] for c in steps[1] for t in steps[2]]
    G = _gripper_from_tcp(r, arm)
    return [[*(G[:3, :3] @ np.asarray(s[:3]) + G[:3, 3]), s[3]] for s in tcp]


def hold(r, arm, spheres):
    """What the jaw now holds, in every IK, plan and check of the planner after it, the jaw as measured. Let go:
    PLANNER.attachment_manager.detach(), then PLANNER.update_locked_joints() (the robot file's: the open jaw).
    fork: the planner's finger joints are left_joint7 and 8, each half the measured opening (ORA:
    spec.finger_joints_at(robot.gripper_state(arm).opening))."""
    PLANNER.attachment_manager.update(spheres)
    half = float(r.state().grippers[arm]["width"]) / 2
    PLANNER.update_locked_joints({name: half for name in PLANNER.kinematics.lock_jointstate.joint_names})


def world_from_depth(r, arm, centre, cameras=(FIXED, "front"), carve=None):
    """fork: the world of every fixed camera's depth, the robot's points out, fused in one grid (each camera's
    points thickened along its own rays), loaded and kept as WORLD. carve: {camera: mask} of what to leave out (the
    object to grasp). ORA's example() below builds it from one camera."""
    global WORLD
    frames = r.cameras(list(cameras))
    grid = np.zeros(np.round(DIMS / VOXEL_M).astype(int), bool)
    for name, frame in frames.items():
        keep = None if not carve or name not in carve else ~carve[name]
        grid |= voxelize(without_robot(r, backproject(frame, keep)), arm, centre, frame)
    WORLD = {"scene": planner_world(grid, centre), "centre": np.asarray(centre, float), "arm": arm}
    PLANNER.update_world(WORLD["scene"])
    return WORLD


def example(r, goal, mask, camera=FIXED, arm=ARM):
    """Plan to goal (01's goal(arm, [pose])) in a world from the depth without the cup: plan (None: no IK), top,
    support, world. fork: mask is the cup's pixels in that camera, from your own segmentation (ORA asks its vision
    service, robot.vision.ground)."""
    frame = r.cameras([camera])[camera]                                       # fork: one grab
    cup_points = backproject(frame, mask)                                     # keep: the cup alone
    top_z, support_z = float(np.percentile(cup_points[:, 2], 98)), support_height(frame, mask)
    floor = [[*cup_points.mean(axis=0)[:2], support_z - 2 * VOXEL_M]]        # just under the support, base axes
    centre = PLANNER.arm_bases[arm].inverse().transform_points(floor)[0] + [0, 0, DIMS[2] / 2]
    world = planner_world(voxelize(without_robot(r, backproject(frame, ~mask)), arm, centre, frame), centre)
    PLANNER.update_world(world)                                               # carved: all but the cup
    return PLANNER.plan_pose(goal, joint_state(r, arm)), top_z, support_z, world
