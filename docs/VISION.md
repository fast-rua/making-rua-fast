# Vision manual

`import vision`: three functions on a `Frame` from `r.cameras()`, run outside this sandbox by ORA's SAM3 and
Contact-GraspNet clients (GPUs on another machine) and ORA's mask and grasp code. They return numpy and keep no state.
Any thread may call them, `kernel.queue(fn)` actions included; calls to one model run one at a time, to different
models at once. A frame needs `rgb` and `K`; `depth` and `T` for anything metric. Points and poses are in the world.

## `vision.ground(frame, text, k=3)` → `[Region]`, best score first

`text`: 1–120 characters. `k`: 1–3. Both are the service's limits. Measured: 0.12 s (the model 0.05 s).

## `vision.segment(frame, points_uv, k=3)` → `[Region]`

`points_uv`: 1–8 `[u, v]` integer pixels, each queried on its own. `k`: 1–3 masks per point (SAM3 gives at most 3).
Each mask is cut to its point's connected component; masks of different points with IoU ≥ 0.9 are merged. Order:
every point's best mask, then every point's second, and so on. Measured: 0.2 s for one point.

## `Region`

`mask` (H×W bool, the frame's pixels), `score` (comparable within one call only), `box` `[u0, v0, u1, v1]`, `points`
(N×3: the mask's pixels with depth), `center` (`info["localization"]["center_xyz_m"]`). `info["mask_summary"]`:
pixel count, bbox, depth statistics. `info["localization"]` (metres, from the mask's depth inliers, one view):
`center_xyz_m` (median of the visible surface, so near the top when seen from above), `aabb_min_xyz_m`,
`aabb_max_xyz_m`, `extent_xyz_m`, `principal_axis_world`, `support_z_m` (the surface under the object, fitted to the
depth just outside the mask), `height_above_support_m` (the visible top over it), `mid_height_z_m` (midway between),
`support_point_count`; the heights are null when no support is visible. Segment's regions add `point_uv`, `sources`
(every point whose mask was merged into it) and `normalization`.

## `vision.grasps(frame, mask, arm, scene=(), k=3, seed=None, hover_offset_m=0.04)` → `Grasps`, best score first

- `mask`: H×W bool on `frame`, at least 16 pixels with depth. `arm`: `"left"` or `"right"`. `scene`: up to 4 more
  frames whose depth joins the model's input around the target; one with fewer than 16 points in the box below is left
  out. `k`: 1–32 (the model's pool). `seed`: another sample (without one, the same points give the same answer).
  `hover_offset_m`: 0.005–0.10.
- `T`, `pre`: n×4×4 TCP poses at the contact and the pregrasp, as `r.move(T, ee=arm)` takes them: local z the
  approach, local y the closing line. `pre[i]` is `T[i]` moved `hover_offset_m` back along its z.
  `T @ np.diag([-1, -1, 1, 1])` is the same grasp with the jaws turned half a turn.
- `score`, `width` (predicted opening, m), `approach` (m), `candidates` (ORA's records; quaternions on ORA's TCP frame,
  local x the closing line), `rejected` (with reasons), `raw` (the model's answer, camera frame: gripper origins
  103.4 mm behind the contact, z the approach, x the jaw line), `meta` (request id, latency, the scene).
- Rejected, as physical limits: a predicted opening over 93.9 mm (the gripper's maximum), and a contact or pregrasp
  outside the arms' box x 0–0.65, y −0.65–0.65, z −0.007–0.60 m (also the crop of the input scene). Reachability is
  not checked.
- Measured: 0.85 s (the model 0.38 s).

## Errors

`vision.VisionError`; `e.code`: `invalid_arguments`, `service_transient` (no answer), `service_request` (refused),
`service_permanent`, `grasp_proposal_failed` (no usable target or scene), `unavailable` (no vision process),
`timeout` (120 s; `vision.connect(timeout=...)` for another). `e.error` holds the detail.
