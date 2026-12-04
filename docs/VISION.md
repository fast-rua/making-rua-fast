# Vision manual

`import vision`: SAM3 (masks in an image, from a description or from pixels) and Contact-GraspNet (grasps of a masked
target) on a `Frame` from `r.cameras()`. They run outside this sandbox, on GPUs on another machine. Each call returns
the model's answer as numpy, as the model gave it: nothing is filtered, reordered, moved to another frame or kept
between calls. `vision/geometry.py` relates the answers to the frame and the robot, as constants and short numpy
functions. Any thread may call, `kernel.queue(fn)` actions included; calls to one model run one at a time, to
different models at once.

## `vision.ground(frame, text, k=3)` → `Regions(masks, boxes, scores)`

SAM3's text grounding of `frame.rgb`: at most `k` regions, best score first.

- `masks`: n×H×W bool. `boxes`: n×4, `[u0, v0, u1, v1]` pixels, floats as the model gives them. `scores`: n.
- `text`: 1–120 characters. `k`: 1–3. Both are the service's limits. n can be 0; a mask can have several parts.
- Measured: 0.07 s on a 640×480 frame (0.13 s for the first call).

## `vision.segment(frame, points_uv, k=3)` → `[Masks(masks, scores, error)]`, one per point

SAM3 prompted with each `[u, v]` pixel on its own (one positive point, nothing else).

- `points_uv`: 1–8 integer pixels inside the image. Per point, the first `k` (1–3) of SAM3's three masks, in its
  order (not sorted by score).
- `masks`: m×H×W bool. `scores`: m, SAM3's estimate of each mask's IoU. `error`: None, or the service's record when
  it failed on that point (m is then 0). A mask need not contain its point and can have several parts.
- Measured: 0.05 s for one point, 0.18 s for eight, on a 640×480 frame.

## `vision.grasps(frame, mask, scene=None, k=32, seed=0)` → `Grasps(poses, scores, widths, contacts, info)`

Contact-GraspNet on points in `frame`'s camera frame.

- The target: `camera_points(frame, mask)`, `mask` H×W on `frame`, at least 16 of its pixels with depth. The scene:
  `camera_points(frame)` (every pixel of `frame` with depth), or `scene`, N×3 world points, sent in `frame`'s camera
  frame. The service crops the scene to a cube around the target (twice the target's largest extent, 0.3–0.6 m),
  feeds the model at most 20000 of its distinct points, and returns only grasps whose contact point is one of the
  target's points, so the scene must contain them (the default does). `k`: 1–32, the best `k` by score. `seed`: the
  sampling's seed; the same points and seed give the same answer.
- `poses`: m×4×4, Contact-GraspNet's gripper frame in `frame`'s camera frame: z the approach, x the closing line, the
  origin `GRASPNET_DEPTH_M` (0.1034 m) behind the jaws' contact line along z. `scores`: m, best first. `widths`: m, the
  predicted opening (m). `contacts`: m×3, the point each grasp was predicted at (camera frame; the −x jaw's side).
  `info`: the service's record of its input (`crop_points`, `unique_points`, `input_points`, `status`).
- `vision.tcp_poses(frame, poses)` is `frame.T @ poses @ GRASPNET_TO_TCP`: world poses of the TCP as
  `r.move(T, ee=arm)` takes them, z the approach, y the closing line, at the jaws' midpoint on the contact line.
  `T @ np.diag([-1, -1, 1, 1])` is the same grasp with the jaws swapped.
- Not checked: reach, collisions, which arm, this gripper's opening (0–0.094 m).
- Measured: 0.4 s with one 640×480 camera's points (307200), 0.53 s with two cameras' (614400).

## `vision/geometry.py`

- `camera_points(frame, mask=None)`: N×3 camera-frame points of the mask's pixels (all pixels without one) whose
  depth is in `DEPTH_RANGE_M` (0.02–5 m), row-major. `world_points(frame, mask=None)`: the same in the world, as
  `frame.points(mask)`.
- `to_world(frame, x)`, `to_camera(frame, x)`: points (N×3) or poses (4×4, N×4×4) from `frame`'s camera to the world
  (`frame.T`) and back.
- `tcp_poses(frame, poses)`, `GRASPNET_TO_TCP` (4×4: TCP pose = gripper pose @ it), `GRASPNET_DEPTH_M`.

## Errors

`vision.VisionError`; `e.code`: `service_request` (the service refused the request; `e.error["detail"]` says why),
`service_transient` (no answer, or HTTP 5xx), `service_response` (an answer out of the service's format),
`invalid_arguments` (refused before sending), `unavailable` (no vision process), `timeout` (120 s;
`vision.connect(timeout=...)` for another), `proxy_error`. `e.error` holds the record.
