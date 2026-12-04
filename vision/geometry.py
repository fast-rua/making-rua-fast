"""Facts that relate the vision models' answers to frames and to the robot, as constants and short numpy functions (no
state, no I/O; docs/VISION.md). Read them, copy them, change them.

A Frame from r.cameras() has K (3 x 3, pinhole: u = fx x / z + cx, v = fy y / z + cy), depth (H x W, metres along the
optical axis; 0 or not finite where there is no reading) and T (4 x 4, world <- camera, None when the camera has no
calibrated pose). The camera's axes: x along the image's u, y along its v, z the viewing direction.
"""
from __future__ import annotations

import numpy as np

DEPTH_RANGE_M = (0.02, 5.0)        # depths taken as readings: the range robot.Frame.points keeps

# Contact-GraspNet's grasp pose is its (Panda) gripper's frame: z the approach, x the closing line (the jaws close along
# +-x), y = z cross x, the origin on the approach axis GRASPNET_DEPTH_M behind the jaws' contact line. Its builder:
# R = [b, a x b, a], t = contact + width / 2 * b - GRASPNET_DEPTH_M * a (a the approach, b the line from the scored
# contact point to the other jaw).
GRASPNET_DEPTH_M = 0.1034
# The robot's TCP (r.move(T, ee=arm)): the point between the fingertip facets, z the approach, the jaws closing along
# +-y. The TCP in Contact-GraspNet's gripper frame: GRASPNET_DEPTH_M along z, z kept, y = its x, x = -its y (a turn of
# -90 degrees about z). A gripper pose P is the TCP pose P @ GRASPNET_TO_TCP; the TCP pose's y may be either jaw's
# direction (T @ np.diag([-1, -1, 1, 1]) is the same grasp).
GRASPNET_TO_TCP = np.array([[0.0, 1.0, 0.0, 0.0],
                            [-1.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, GRASPNET_DEPTH_M],
                            [0.0, 0.0, 0.0, 1.0]])


def camera_points(frame, mask=None) -> np.ndarray:
    """N x 3 points in the camera's frame: every pixel of mask (H x W; None: every pixel) whose depth is in
    DEPTH_RANGE_M, in row-major order."""
    depth = np.asarray(frame.depth, np.float64)
    K = np.asarray(frame.K, np.float64)
    keep = np.isfinite(depth) & (depth > DEPTH_RANGE_M[0]) & (depth < DEPTH_RANGE_M[1])
    if mask is not None:
        keep &= np.asarray(mask, bool)
    v, u = np.nonzero(keep)
    z = depth[v, u]
    return np.column_stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


def to_world(frame, x) -> np.ndarray:
    """Camera-frame points (N x 3) or poses (4 x 4 or N x 4 x 4) in the world: frame.T applied."""
    T = np.asarray(frame.T, np.float64)
    x = np.asarray(x, np.float64)
    return T @ x if x.shape[-2:] == (4, 4) else x @ T[:3, :3].T + T[:3, 3]


def to_camera(frame, x) -> np.ndarray:
    """World points (N x 3) or poses (4 x 4 or N x 4 x 4) in the camera's frame: frame.T's inverse applied."""
    T = np.asarray(frame.T, np.float64)
    x = np.asarray(x, np.float64)
    R, p = T[:3, :3], T[:3, 3]
    if x.shape[-2:] == (4, 4):
        inv = np.eye(4)
        inv[:3, :3], inv[:3, 3] = R.T, -R.T @ p
        return inv @ x
    return (x - p) @ R


def world_points(frame, mask=None) -> np.ndarray:
    """camera_points in the world (the same points as frame.points(mask))."""
    return to_world(frame, camera_points(frame, mask))


def tcp_poses(frame, poses) -> np.ndarray:
    """Contact-GraspNet's poses (in frame's camera frame) as world poses of the TCP, as r.move(T, ee=arm) takes them:
    frame.T @ poses @ GRASPNET_TO_TCP."""
    return to_world(frame, poses) @ GRASPNET_TO_TCP
