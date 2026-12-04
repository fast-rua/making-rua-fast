# Vision manual

`vision` is ORA's perception as three plain functions on frames from `r.cameras()`: text grounding and point
segmentation by SAM3, grasps by Contact-GraspNet, both models on a GPU on another machine. Each call sends its frames
to a process outside this sandbox, which runs ORA's own clients of those models and ORA's own mask measurement, mask
selection and grasp compilation, and returns numpy. Nothing is kept between calls: call them when you want, from any
thread, inside `kernel.queue(fn)` actions too. Each section's guidance is ORA's tool description for the same
function, kept where it applies here.

```python
import vision
f = r.cameras(["top"])["top"]                     # any camera's Frame; depth and T for anything metric
bowls = vision.ground(f, "white bowl")            # [Region], best first: k=1..3 (default 3)
b = bowls[0]                                      # b.mask (H x W bool), b.score, b.box, b.points (N x 3 world), b.center
parts = vision.segment(f, [(u1, v1), (u2, v2)])   # [Region] from 1-8 pixel points: k=1..3 masks per point
g = vision.grasps(f, b.mask, "left")              # Grasps for one arm: k=1..32 (default 3)
r.gripper("left", 0.09)
r.move(g.pre[0], ee="left")                       # g.pre[i], g.T[i]: 4 x 4 TCP poses, as r.move takes them
r.move(g.T[0], ee="left", line=True)
r.gripper("left", 0.0, force=20)
```

- **Region.** `mask` is on the frame's image (a crop's own pixels if you asked for a `roi`). `points` are the world
  points of its pixels with depth; `center` is ORA's `center_xyz_m`, the median of its depth inliers; `info` holds the
  rest of ORA's measurement: `info["localization"]` (`center_xyz_m`, `aabb_min_xyz_m`, `aabb_max_xyz_m`,
  `extent_xyz_m`, `principal_axis_world`, `support_z_m`, `height_above_support_m`, `mid_height_z_m`, the counts),
  `info["mask_summary"]` (pixel count, bbox, depth statistics), and for `segment` the point it answers
  (`point_uv`) and every point whose mask it merged (`sources`).
- **Grasps.** `g.T[i]` and `g.pre[i]` are world poses of the TCP at the contact and at the pregrasp: local z the
  approach, local y the closing line, as `r.move(T, ee=arm)` takes them. `g.pre[i]` is `g.T[i]` backed off
  `g.approach[i]` (40 mm) along its z. `g.score`, `g.width` (the predicted opening, m), `g.candidates` (ORA's records;
  their quaternions are on ORA's TCP frame, whose local x is the closing line: command `g.T`, not them),
  `g.rejected` (what was turned away, and why), `g.raw` (the model's whole answer in the camera's frame), `g.meta`
  (the service's request id and latency, the scene the model saw). `T @ np.diag([-1, -1, 1, 1])` is the same grasp
  with the jaws turned half a turn (`free="yaw180"`).
- **Scene.** `vision.grasps(f, mask, arm, scene=[...])` adds other frames' depth to the scene the model sees around
  the target (ORA fuses the target's camera with the top camera and the arm's wrist camera); frames whose depth puts
  fewer than 16 points in the workspace are left out (`g.meta["scene"]`).
- **Errors.** A refusal or failure raises `vision.VisionError`; `e.code` is `invalid_arguments`, `service_transient`
  (the model did not answer), `service_request` (it refused the request), `service_permanent`,
  `grasp_proposal_failed`, `unavailable` (the vision process cannot be reached) or `timeout` (no answer within 120 s:
  `vision.connect(timeout=...)` gives a client with another).
- **Time.** The calls block; they are served one at a time. Through the network the models cost a few hundred
  milliseconds per call; the frames' transfer and ORA's measurement add some more.

## `vision.ground(frame, text, k=3)`

Retrieve up to three inspectable text-grounded target proposals from one RGB-D frame. Use when: task language names an
object or part and the scene-level search space should be reduced before the policy makes its own identity decision;
begin with the widest useful view, then choose top, front or a useful wrist to resolve a concrete ambiguity. Treat the
returned set as recall-oriented proposals: top rank and backend score are within-call ordering signals, not an oracle.
Returns: ranked candidates with bounding boxes, mask-area/depth summaries and localization; compare all plausible
candidates against visible colour, shape, scale, location and surrounding context before selecting one. Does not:
choose the correct candidate, guarantee that rank 0 is foreground, combine cameras, expose object ground truth,
calibrate scores across calls, or prove absence when current coverage misses the target. Refused: k outside 1 to 3,
before any request is sent; text that is empty after trimming or longer than 120 characters; a request the grounding
service rejects (with the service's detail). Reject a candidate whose mask is dominated by table, robot, background or
an implausibly large region even when its score is highest; inspect another returned proposal, rephrase a short
visible description, switch camera, or use `vision.segment` only after you can point safely inside the intended
instance. Selection check: compare the requested task referent with every candidate and the original view; rank 0 and
a high score do not authenticate identity. Separate an instance hypothesis from an observed property. Failed grasping
is not evidence that the intended object is static or that a different object is the target. Revise a mistaken
association when the visible evidence contradicts it. Boundary and mask/depth diagnostics describe observability, not
semantic truth. Localization also carries a single-view support estimate: support_z_m is the height of the surface the
target stands on, fitted to depth pixels just outside its mask and evaluated under it; height_above_support_m is the
visible top's height above that surface; mid_height_z_m is the midpoint between them; support_point_count counts the
pixels that support the fit, and the three heights are null when no support is visible. center_xyz_m is a
visible-surface median, so from an oblique or overhead camera it sits near the top; for a parallel-jaw side grasp, use
mid_height_z_m as the height reference instead. The estimate is not ground truth: a neighbouring object, a container
wall or a hidden base can bias it.

- `text`: Short visible object or part description, never a simulator identifier.
- `k`: Maximum ranked regions to return, 1 to 3, default 3. Three is what the grounding service answers per call.
  Fewer regions answer faster: three cost roughly 479 milliseconds against 244 for one.

## `vision.segment(frame, points_uv, k=3)`

Propose a small mask set from several independent points on one image. Use when: comparing plausible regions around
the intended object; give 1–8 source-pixel points, usually 3–5 separated interior points. Every point is queried
independently, not jointly as one mask prompt, and every point comes back with its own answer. k is a PER-POINT budget
(default 3, maximum 3): every point's leading mask is admitted before any point's second, so a point that produced a
usable mask always keeps one; at most 12 distinct masks come back. A mask several points share is returned once and
lists each of them (`info["sources"]`). A disconnected mask keeps the prompted component and reports what was removed
(`info["normalization"]`). Inspect the proposals and select the intended semantic region. Does not: require position 0
to be the intended object, prove identity or add sensor resolution. Score orders proposals within one point only;
scores from different points are not evidence of which point is right. A point on background, boundary or shadow can
return the table, robot or a neighbour. Pixels of an earlier frame never become current geometry after motion.
Refused: no point or more than eight; a point outside the image, which refuses the whole call; k outside 1 to 3; a
request the segmentation service rejects (with the service's detail). If no candidate matches the intended region,
choose better interior points or another view. Each region carries the same localization as `vision.ground`'s.

- `points_uv`: Independent positive point queries on one image, each [u, v] in integer pixels (OpenCV top-left
  coordinates). Prefer 3–5 separated interior points; these points are not a joint prompt for one mask.

## `vision.grasps(frame, mask, arm, scene=(), k=3, seed=None)`

Generate grasp candidates for one target. Use when: grounding or segmentation identifies the intended object and you
need parallel-jaw poses. Select the arm that will grasp. Queries Contact-GraspNet with the target's points (the mask's
pixels with depth on `frame`) inside the fused scene, and compiles each grasp to that arm's TCP (the centre of the two
fingertip facets). Returns: candidates with world-frame pregrasp and contact poses, the predicted opening and the
compiler's checks, best backend score first. Reachability is not checked here: check the poses with
`r.reachable([...], ee=arm)`, and `r.move` checks every motion itself. Choose target identity and geometry
independently of rank. Move to the selected `g.pre[i]`, open the gripper if it is not open, approach in a straight line
to `g.T[i]`, then close; look before the next step. Re-plan after any world action. Does not: plan trajectories,
certify reachability, move the robot, command a gripper, use object ground truth, certify retention or report task
success. Backend rank is not a success probability. Refused: a mask with fewer than 16 pixels with depth, or a frame
with no depth in the workspace (grasp_proposal_failed); k outside 1 to 32; an arm other than left or right; a request
the grasp-proposal service rejects (with the service's detail). Not refused but moved to `g.rejected`: a candidate
whose predicted opening exceeds the 93.9 mm nominal ceiling, or whose TCP or pregrasp lies outside the action
workspace; with none left the result is empty. Obtain a better view or select another target or candidate.
`seed`: another sample of the model for the same points (without one, the same points give the same answer).
