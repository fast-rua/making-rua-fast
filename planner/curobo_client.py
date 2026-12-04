"""cuRobo V2's motion planner on a GPU machine elsewhere: the same classes, calls and results, forwarded unchanged.

    from curobo_client import GoalToolPose, JointState, MotionPlanner, Pose, Scene, VoxelGrid

    planner = MotionPlanner.connect()                          # cuRobo: MotionPlanner(MotionPlannerCfg.create(...))
    base = planner.arm_bases["left"]                           # the arm's base in the world, as the service names it
    goal = base.inverse().multiply(Pose.from_xyzw(goal_in_world_xyzw))       # every pose here is in the base frame
    start = JointState.from_position([[0.0, 0.9, 0.9, 0.0, 0.0, 0.0]], joint_names=planner.joint_names)
    planner.update_world(Scene(voxel=[VoxelGrid(name="depth", pose=[0.38, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0],
                                                dims=[1.4, 1.8, 0.8], voxel_size=0.01, feature_tensor=esdf)]))
    planner.reset_seed()
    result = planner.plan_pose(GoalToolPose.from_poses({"link6": goal}, ordered_tool_frames=planner.tool_frames),
                               start, max_attempts=4, enable_graph_attempt=2)
    if result is not None and result.success.any():
        plan = result.get_interpolated_plan()                 # JointState: position (T, dof), velocity, dt

One file, the standard library and numpy, nothing of ORA: ORA's sandbox binds it beside the robot library (as
``robot.curobo``), and any other agent's environment copies it alone, with ``curobo_http.py`` to reach the service over
HTTP. Each call is one request to the planner service (``ora planner serve``), which hands it to one warm cuRobo V2
worker; the worker makes exactly the engine calls the request names, on the one object that calls cuRobo, and answers
what they returned. No world is built, no goal carved, no seed reset, nothing checked, retried or diagnosed unless the
caller makes exactly that call: what cuRobo does is what the caller gets. A caller's own logic (a world from depth, the
checks before a move) is the caller's code.

The transport. ``MotionPlanner(transport)`` takes any object with ``get(path)`` and ``post(path, payload)``;
``MotionPlanner.connect(url, **options)`` makes one with ``TRANSPORT(url, **options)`` where the environment installed
its own (ORA's sandbox: the episode's planner through ORA's host), else with ``curobo_http.connect`` (HTTP to the
service at ``url``, by default ``$CUROBO_BRIDGE_URL``; its options are that function's).

Frames and quaternion orders. Every pose here is in the planner's base frame (``planner.base_link``), as cuRobo plans
one arm; nothing converts from the world behind the caller's back. ``planner.arm_bases`` holds each arm's base pose in
the world as the service publishes it, so a caller converts world to base and back in its own code (``Pose.inverse``,
``Pose.multiply``). A quaternion is cuRobo's ``w, x, y, z`` everywhere: ``Pose(position, quaternion)`` takes only that
order, a constructor that reads another says so (``Pose.from_xyzw``, ``Pose.from_list(q_xyzw=True)``) and
``Pose.to_xyzw`` writes ORA's ``x, y, z, w``. Where a ``Pose`` is expected, anything else (ORA's ``robot.Pose`` among
them: ``Pose.from_xyzw(ora_pose.tolist())`` converts one) is refused, and so is a quaternion that is not of unit
length. The planner's settings (tolerances, seeds, interpolation dt) are ``planner.settings``, read from the service
and copied nowhere here: a two-arm planner's are its own.

The wire. ``POST /v1/engine`` takes ``{"schema": REQUEST_SCHEMA, "calls": [{"method", "arguments"}]}`` (``METHODS``:
each engine method and its arguments, ``?`` where one may be left out) and answers ``{"schema": SERVICE_SCHEMA,
"session", "answer": {"schema": ANSWER_SCHEMA, "results", "error", "timing_s"}}``: one result per call made, in order,
and ``error`` (``{index, method, type, message}``) for the call that raised, after which none runs. ``GET /v1/ready``
answers ``{schema, session, ready, revision, arm_bases_xyzw}``. Joint rows are lists in the planner's joint order; a
pose on the wire is the engine's ``[x, y, z, qx, qy, qz, qw]`` in the base frame, or ``{tool_frame: pose}`` for a
planner of two tool frames; an array is ``{"dtype", "shape", "zlib_base64"}`` (``encode_array``: little-endian bytes in
C order, ``bool`` packed eight to a byte, then zlib and base64), so a float16 signed-distance grid arrives bit for bit.
``session`` changes when the service restarts its worker. ORA reads the same wire from
``ora/contracts/planner_engine.py``; this file keeps its own copy of it (the names above and the array codec), held
equal by test, so that it needs nothing of ORA.

What differs from cuRobo V2, because a remote engine cannot do otherwise:

- Arrays are numpy, not torch: no device, no ``DeviceCfg``, no autograd. Values are float64 arrays holding cuRobo's
  float32 numbers exactly.
- The configuration is the service's: robot, spheres, seeds, tolerances, interpolation dt, the world cache, warmup.
  ``MotionPlanner.connect(url)`` (or ``MotionPlanner(transport)``) takes the place of ``MotionPlannerCfg``;
  ``planner.identity()`` names what it plans with.
- One engine per service: its world, held spheres and seeds are shared by every client of that service, one request
  at a time, and a request's calls run together. A restarted worker has an empty world and holds nothing: the next
  call raises ``ServiceRestarted`` and the caller loads them again.
- ``plan_pose`` and ``plan_cspace`` plan one start to one goal (batch 1, horizon 1, goalset 1, the implicit goal).
  ``ik_solver.solve_pose`` takes a batch of goals and solves them one after another in one engine call, each from
  ``current_state`` (one row, or one per goal), not as one optimizer batch (the planner's IK solver is built for one
  problem); it needs ``current_state`` and takes ``seed_config=None`` and ``run_optimizer=True`` only.
- Results hold what cuRobo returns, numpy for torch. A plan: cuRobo's result of its last attempt, a failed one too
  (``success``, the errors, ``solve_time`` summed over the attempts as cuRobo sums it, ``total_time``, the knots in
  ``solution``, and ``interpolated_trajectory``: position, velocity, dt; no acceleration or jerk), with the engine's
  record of every IK attempt in ``debug_info``; None when no attempt's IK solved, as cuRobo. cuRobo V2 names no
  status for a plan, and none is made up here. An IK: each goal's ``return_seeds`` best seeds, cuRobo's ``success``,
  ``feasible``, ``solution`` (failed seeds' too) and ``js_solution``, ``position_error`` and ``rotation_error``.
  Kinematics: the tool frames' poses and the spheres, both from cuRobo's one model at the same joints; every sphere
  slot it has (an empty one with a negative radius, as cuRobo), and a refusal, never an empty array, when the
  service answers none.
- The locked joints (the fingers) are the planner's state: ``planner.update_locked_joints({joint: position})``, cuRobo
  v0.7's ``MotionGen.update_locked_joints`` (V2 has none: the service builds the robot again with cuRobo's own loader
  and copies it into every model, ``Kinematics.update_kinematics_config``), read back as
  ``planner.kinematics.lock_jointstate``.
- The world is a ``Scene`` of one ``VoxelGrid`` (a signed distance, negative inside, the service's one voxel layer):
  other obstacles are refused, and so is an empty scene (load an all-free grid). A grid's feature count must be
  ``round(dims / voxel_size)`` voxels per axis, float16 or float32, C order x, y, z.
- ``attachment_manager.update`` writes spheres given in the held link's own frame (``world_objects_pose_offset=None``)
  into every robot model the service's solvers hold; ``attach`` (sphere fitting from obstacles) is not served.
- ``RobotCollisionChecker(planner)`` is the service's checker on the planner's scene and robot, at zero activation
  distance: ``validate`` and ``get_bound`` are cuRobo's own; ``check`` answers the engine's per-state parts (its own
  range check of the limits, the self and world collision costs).
- A JointState's ``joint_names`` are the planner's in its order, or None, as cuRobo's kinematics requires.
- A large batch is asked in parts, each part one request (in ORA, one query of the script's allowance), and the
  answers joined, so that no request's rows pass ``REQUEST_BYTES`` and no answer ``ANSWER_BYTES``: each method that
  takes a batch (``compute_kinematics``, ``ik_solver.solve_pose``, ``RobotCollisionChecker``'s) says how many rows a
  part takes.
- What is not here (other classes, methods and arguments) is not served.
"""

from __future__ import annotations

import base64
import binascii
import math
import zlib
from typing import Any, Callable, Mapping, Sequence

import numpy as np

#: The wire, a copy of ``ora/contracts/planner_engine.py``'s.
REQUEST_SCHEMA = "ora.planner-engine-request.v1"
ANSWER_SCHEMA = "ora.planner-engine-answer.v1"
SERVICE_SCHEMA = "ora.planner-service.v1"
#: Every engine call a request may make (``CuroboV2Engine``'s methods) and its arguments; ``?``: may be left out.
METHODS: dict[str, tuple[str, ...]] = {
    "identity": (), "layout": (), "joint_limits": (), "sphere_links": (),
    "tool_pose": ("joints", "frame?"), "tool_poses": ("rows", "frame?"), "kinematics": ("joints",),
    "path_spheres": ("rows",), "check": ("joints",),
    "plan_pose": ("start", "pose_xyzw", "max_attempts?", "enable_graph_attempt?"),
    "plan_joints": ("start", "goal", "max_attempts?", "enable_graph_attempt?"),
    "solve_ik": ("seed", "pose_xyzw"), "load_world": ("grid",), "attach": ("spheres_tool", "link?"),
    "reset_seeds": (),
    "solve_pose": ("seeds", "poses_xyzw", "return_seeds?"), "validate": ("rows",), "bound": ("rows",),
    "locked_joints": (), "update_locked_joints": ("lock_joints?",),
}
MAXIMUM_CALLS = 1024
#: Array element types on the wire and their little-endian layout.
ARRAY_DTYPES = {"bool": "|b1", "uint8": "|u1", "float16": "<f2", "float32": "<f4", "float64": "<f8"}
MAXIMUM_ARRAY_BYTES = 64 * 1024 * 1024
#: zlib level 1: a 141 x 181 x 81 float16 X5 grid (4.1 MB) encodes in about 40 ms (level 6: 70 ms) for a few 100 kB.
ZLIB_LEVEL = 1
#: The bytes a request's rows and an answer may take, counted at their largest (``_numbers``, ``_packed``): in ORA a
#: script's message to its host is at most 8 MiB, an engine answer on the episode's planner bridge at most 14 MiB. A
#: batch past them is asked in parts (``_part``); ``compute_kinematics`` asks ``FIRST_ROWS`` rows first, whose answer
#: says how many spheres a row has.
REQUEST_BYTES, ANSWER_BYTES, FIRST_ROWS = 4 * 1024 * 1024, 8 * 1024 * 1024, 512
#: What ``MotionPlanner.connect(url, **options)`` makes its transport with, where the environment installs its own
#: (ORA's sandbox does); None: ``curobo_http.connect`` (HTTP).
TRANSPORT: Callable[..., Any] | None = None


class BridgeError(RuntimeError):
    """The service refused a request, or could not be reached."""


class ServiceRestarted(BridgeError):
    """The service restarted its worker since this planner's last call: its world and held spheres are gone."""


class EngineError(RuntimeError):
    """An engine call raised on the service; ``method``, ``type`` and ``message`` are its own."""

    def __init__(self, method: str | None, kind: str, message: str) -> None:
        super().__init__(f"{method or 'request'}: {kind}: {message}")
        self.method, self.type, self.message = method, kind, message


# ---- arrays on the wire ----------------------------------------------------------------------------------------

def encode_array(value: Any) -> dict[str, Any]:
    """``value`` as ``{dtype, shape, zlib_base64}``, bit for bit."""
    array = np.asarray(value)
    name = array.dtype.name
    if name not in ARRAY_DTYPES:
        raise ValueError(f"an array on the wire is one of {sorted(ARRAY_DTYPES)}, not {name}")
    array = np.ascontiguousarray(array, dtype=np.dtype(ARRAY_DTYPES[name]))
    raw = np.packbits(array.reshape(-1)).tobytes() if name == "bool" else array.tobytes()
    return {"dtype": name, "shape": [int(size) for size in array.shape],
            "zlib_base64": base64.b64encode(zlib.compress(raw, ZLIB_LEVEL)).decode("ascii")}


def decode_array(value: Any) -> np.ndarray:
    """A wire array back as numpy; ``ValueError`` when it is malformed or larger than ``MAXIMUM_ARRAY_BYTES``."""
    if not isinstance(value, Mapping) or set(value) != {"dtype", "shape", "zlib_base64"} \
            or value["dtype"] not in ARRAY_DTYPES or not isinstance(value["zlib_base64"], str):
        raise ValueError(f"an array is {{dtype, shape, zlib_base64}} with dtype one of {sorted(ARRAY_DTYPES)}")
    shape = value["shape"]
    if not isinstance(shape, list) or len(shape) > 4 or not all(type(size) is int and size >= 0 for size in shape):
        raise ValueError("an array's shape is at most four sizes")
    dtype = np.dtype(ARRAY_DTYPES[value["dtype"]])
    count = math.prod(shape)
    expected = (count + 7) // 8 if value["dtype"] == "bool" else count * dtype.itemsize
    if expected > MAXIMUM_ARRAY_BYTES:
        raise ValueError(f"an array holds at most {MAXIMUM_ARRAY_BYTES} bytes")
    try:
        stream = zlib.decompressobj()
        raw = stream.decompress(base64.b64decode(value["zlib_base64"].encode("ascii"), validate=True), expected + 1)
    except (binascii.Error, ValueError, zlib.error) as error:
        raise ValueError(f"an array does not decode: {error}") from error
    if len(raw) != expected or stream.unconsumed_tail or not stream.eof:
        raise ValueError("an array holds another number of bytes than its shape")
    if value["dtype"] == "bool":
        return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), count=count).astype(bool).reshape(shape)
    return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(dtype.newbyteorder("="))


# ---- the service -----------------------------------------------------------------------------------------------

class _Engine:
    """The service's engine: a list of calls in, their results out, and the worker session they ran in."""

    def __init__(self, transport: Any) -> None:
        self.transport, self.session, self.timing_s = transport, None, None

    def _seen(self, session: Any) -> None:
        known, self.session = self.session, session
        if known is not None and session != known:
            raise ServiceRestarted("the planner service restarted its worker: its world, held spheres and seeds "
                                   "are the defaults again; load them again")

    def ready(self) -> dict[str, Any]:
        reply = self.transport.get("/v1/ready")
        self._seen(reply.get("session"))
        return reply

    def calls(self, calls: Sequence[tuple[str, Mapping[str, Any]]]) -> list[Any]:
        """The results of ``calls`` (``(method, arguments)``), made in order in one request; an optional argument
        that is None is left out."""
        def sent(method: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
            optional = {name[:-1] for name in METHODS.get(method, ()) if name.endswith("?")}
            return {name: value for name, value in arguments.items() if value is not None or name not in optional}

        request = {"schema": REQUEST_SCHEMA,
                   "calls": [{"method": method, "arguments": sent(method, arguments)} for method, arguments in calls]}
        reply = self.transport.post("/v1/engine", request)
        answer = reply.get("answer") if isinstance(reply, Mapping) else None
        if not isinstance(answer, Mapping) or answer.get("schema") != ANSWER_SCHEMA:
            raise BridgeError("the planner service answered something other than an engine answer")
        self._seen(reply.get("session"))
        self.timing_s = answer.get("timing_s")
        error = answer.get("error")
        if error is not None:
            raise EngineError(error.get("method"), str(error.get("type")), str(error.get("message")))
        if len(answer["results"]) != len(calls):
            raise BridgeError("the planner service answered another number of results than calls")
        return list(answer["results"])

    def call(self, method: str, **arguments: Any) -> Any:
        return self.calls([(method, arguments)])[0]


def _numbers(count: int) -> int:
    """The most bytes a list of ``count`` numbers takes as JSON, each like ``-1.2345678901234567e-123, ``."""
    return 26 * count + 4


def _packed(count: int, itemsize: int = 8) -> int:
    """The most bytes a wire array of ``count`` items takes: zlib saving nothing, then base64."""
    return math.ceil(count * itemsize * 1.34)


def _part(row: int, answer: int) -> int:
    """How many rows one request of a batch takes when a row takes ``row`` bytes of it and ``answer`` of its answer."""
    return max(1, min(REQUEST_BYTES // row, ANSWER_BYTES // answer))


# ---- poses and joint states ------------------------------------------------------------------------------------

def _floats(value: Any) -> Any:
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("joint positions and poses sent to the planner are finite")
    return array.tolist()


def quaternion_to_matrix(quaternion: Any) -> np.ndarray:
    """Rotation matrices ``(..., 3, 3)`` of unit quaternions ``(..., 4)``, ``w, x, y, z``."""
    w, x, y, z = np.moveaxis(np.asarray(quaternion, dtype=np.float64), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def quaternion_multiply(a: Any, b: Any) -> np.ndarray:
    """The rotation ``a`` then ``b`` in ``a``'s frame (``a * b``), quaternions ``(..., 4)``, ``w, x, y, z``."""
    w1, x1, y1, z1 = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    w2, x2, y2, z2 = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def matrix_to_quaternion(matrix: Any) -> np.ndarray:
    """Unit quaternions ``(..., 4)``, ``w, x, y, z`` with ``w >= 0``, of rotation matrices ``(..., 3, 3)``."""
    m = np.asarray(matrix, dtype=np.float64)
    xx, yy, zz = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    xy, yx, xz, zx, yz, zy = m[..., 0, 1], m[..., 1, 0], m[..., 0, 2], m[..., 2, 0], m[..., 1, 2], m[..., 2, 1]
    # The eigenvector of K's largest eigenvalue is the quaternion (Bar-Itzhack): robust for any rotation.
    k = np.stack([np.stack([xx + yy + zz, zy - yz, xz - zx, yx - xy], -1),
                  np.stack([zy - yz, xx - yy - zz, xy + yx, xz + zx], -1),
                  np.stack([xz - zx, xy + yx, yy - xx - zz, yz + zy], -1),
                  np.stack([yx - xy, xz + zx, yz + zy, zz - xx - yy], -1)], -2) / 3.0
    quaternion = np.linalg.eigh(k)[1][..., :, -1]
    return quaternion * np.where(quaternion[..., :1] < 0, -1.0, 1.0)


def _rows_of(value: Any, width: int, what: str) -> np.ndarray:
    if hasattr(value, "xyzw") or hasattr(value, "frame") or isinstance(value, (Pose, str, bytes, Mapping)):
        raise TypeError(f"a cuRobo Pose's {what} is numbers, not a {type(value).__name__}: an ORA pose is x, y, z, "
                        "qx, qy, qz, qw, so convert it with Pose.from_xyzw(...)")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(f"a cuRobo Pose's {what} is numbers, not {type(value).__name__}") from error
    if array.ndim == 1:
        array = array[None]
    if array.ndim != 2 or array.shape[-1] != width:
        raise ValueError(f"{what} is ({width},) or (batch, {width}), not {array.shape}")
    return array


class Pose:
    """Positions ``(batch, 3)`` in metres and quaternions ``(batch, 4)``, ``w, x, y, z``, as cuRobo's ``Pose``."""

    def __init__(self, position: Any = None, quaternion: Any = None, rotation: Any = None, batch_size: int = 1,
                 name: str = "ee_link", normalize_rotation: bool = False) -> None:
        if rotation is not None and quaternion is None:
            quaternion = matrix_to_quaternion(rotation)
        self.position = None if position is None else _rows_of(position, 3, "position")
        if self.position is not None and quaternion is None:
            quaternion = np.tile([1.0, 0.0, 0.0, 0.0], (len(self.position), 1))
        self.quaternion = None if quaternion is None else _rows_of(quaternion, 4, "quaternion")
        if self.quaternion is not None:
            norm = np.linalg.norm(self.quaternion, axis=-1, keepdims=True)
            if not np.isfinite(norm).all() or (norm < 1e-6).any() or (
                    not normalize_rotation and (np.abs(norm - 1.0) > 1e-3).any()):
                raise ValueError("a Pose's quaternion is w, x, y, z of unit length (normalize_rotation=True "
                                 f"normalizes one that is near it), not one of norm {norm.reshape(-1).tolist()}")
            if normalize_rotation:
                self.quaternion = self.quaternion / norm
        if self.position is not None and len(self.quaternion) != len(self.position):
            raise ValueError(f"a Pose's position and quaternion are one batch: {len(self.position)} and "
                             f"{len(self.quaternion)} rows")
        self.batch_size = len(self.position) if self.position is not None else batch_size
        self.name = name

    @classmethod
    def from_list(cls, pose: Sequence[float], q_xyzw: bool = False) -> "Pose":
        """``[x, y, z, qw, qx, qy, qz]``, or with ``q_xyzw`` ``[x, y, z, qx, qy, qz, qw]``."""
        values = [float(item) for item in pose]
        return cls(values[:3], [values[6], *values[3:6]] if q_xyzw else values[3:7])

    @classmethod
    def from_batch_list(cls, pose: Sequence[Sequence[float]], q_xyzw: bool = False) -> "Pose":
        rows = np.asarray(pose, dtype=np.float64).reshape(-1, 7)
        return cls(rows[:, :3], rows[:, [6, 3, 4, 5]] if q_xyzw else rows[:, 3:])

    @classmethod
    def from_numpy(cls, position: Any, quaternion: Any) -> "Pose":
        return cls(position, quaternion)

    @classmethod
    def from_xyzw(cls, pose: Any) -> "Pose":
        """Poses from rows ``[x, y, z, qx, qy, qz, qw]``, ORA's order (``(7,)`` or ``(batch, 7)``)."""
        rows = _rows_of(pose, 7, "pose")
        return cls(rows[:, :3], rows[:, [6, 3, 4, 5]])

    @classmethod
    def from_wxyz(cls, pose: Any) -> "Pose":
        """Poses from rows ``[x, y, z, qw, qx, qy, qz]``, cuRobo's order (``(7,)`` or ``(batch, 7)``)."""
        rows = _rows_of(pose, 7, "pose")
        return cls(rows[:, :3], rows[:, 3:])

    def to_xyzw(self) -> np.ndarray:
        """Every pose as a row ``[x, y, z, qx, qy, qz, qw]``, ORA's order: ``(batch, 7)``."""
        return np.hstack([self.position, self.quaternion[:, [1, 2, 3, 0]]])

    def to_wxyz(self) -> np.ndarray:
        """Every pose as a row ``[x, y, z, qw, qx, qy, qz]``, cuRobo's order: ``(batch, 7)``."""
        return np.hstack([self.position, self.quaternion])

    @staticmethod
    def from_matrix(matrix: Any) -> "Pose":
        """Poses of homogeneous transforms ``(4, 4)`` or ``(batch, 4, 4)``."""
        matrix = np.asarray(matrix, dtype=np.float64).reshape(-1, 4, 4)
        return Pose(matrix[:, :3, 3], rotation=matrix[:, :3, :3], normalize_rotation=True)

    def __len__(self) -> int:
        return self.batch_size

    def __getitem__(self, index: Any) -> "Pose":
        return Pose(self.position[index], self.quaternion[index], name=self.name)

    def get_index(self, b: int, n: int | None = None) -> "Pose":
        return self[b]

    def clone(self) -> "Pose":
        return Pose(self.position.copy(), self.quaternion.copy(), name=self.name)

    def tolist(self, q_xyzw: bool = False) -> list[float]:
        """The first pose as ``[x, y, z, qw, qx, qy, qz]`` (``q_xyzw``: ``qx, qy, qz, qw``)."""
        w, x, y, z = self.quaternion[0].tolist()
        return [*self.position[0].tolist(), *((x, y, z, w) if q_xyzw else (w, x, y, z))]

    to_list = tolist

    def get_rotation(self) -> np.ndarray:
        return quaternion_to_matrix(self.quaternion)

    get_rotation_matrix = get_rotation

    def get_matrix(self) -> np.ndarray:
        """Homogeneous transforms ``(batch, 4, 4)``."""
        matrix = np.tile(np.eye(4), (self.batch_size, 1, 1))
        matrix[:, :3, :3], matrix[:, :3, 3] = self.get_rotation(), self.position
        return matrix

    get_affine_matrix = get_numpy_matrix = get_matrix

    def inverse(self) -> "Pose":
        rotation = np.swapaxes(self.get_rotation(), -1, -2)
        return Pose(-np.einsum("bij,bj->bi", rotation, self.position), self.quaternion * [1.0, -1.0, -1.0, -1.0])

    def multiply(self, other: "Pose") -> "Pose":
        """``other`` expressed through this pose (``self * other``); a batch of one broadcasts."""
        _is_pose(other, "Pose.multiply's other")
        position = self.position + np.einsum("bij,bj->bi", self.get_rotation(),
                                             np.broadcast_to(other.position, self.position.shape
                                                             if len(other) == 1 else other.position.shape))
        return Pose(position, quaternion_multiply(self.quaternion, other.quaternion))

    def transform_points(self, points: Any) -> np.ndarray:
        """``points`` (``(n, 3)``, or ``(batch, n, 3)``) carried by this pose: ``(n, 3)`` for one pose and ``(n, 3)``
        points, else ``(batch, n, 3)``."""
        array = np.asarray(points, dtype=np.float64)
        rotation = self.get_rotation()
        moved = (np.einsum("bij,nj->bni", rotation, array) if array.ndim == 2
                 else np.einsum("bij,bnj->bni", rotation, array)) + self.position[:, None, :]
        return moved[0] if array.ndim == 2 and self.batch_size == 1 else moved

    def _wire(self) -> list[list[float]]:
        """Each pose as the engine's ``[x, y, z, qx, qy, qz, qw]``."""
        return _floats(self.to_xyzw())

    def __repr__(self) -> str:
        return f"Pose(position={self.position.tolist()}, quaternion={self.quaternion.tolist()})"


def _is_pose(value: Any, what: str) -> None:
    if not isinstance(value, Pose):
        raise TypeError(f"{what} is a cuRobo Pose (w, x, y, z), not a {type(value).__name__}: an ORA pose (x, y, z, "
                        "qx, qy, qz, qw) converts with Pose.from_xyzw(...)")


class JointState:
    """Joint positions ``(..., dof)`` in radians with their derivatives and ``joint_names``, as cuRobo's
    ``JointState``; ``dt`` is a trajectory's time step."""

    def __init__(self, position: Any, velocity: Any = None, acceleration: Any = None,
                 joint_names: Sequence[str] | None = None, jerk: Any = None, dt: Any = None) -> None:
        self.position = np.asarray(position, dtype=np.float64)
        self.velocity, self.acceleration, self.jerk = (
            None if value is None else np.asarray(value, dtype=np.float64) for value in (velocity, acceleration, jerk))
        self.joint_names = None if joint_names is None else list(joint_names)
        self.dt = dt

    @staticmethod
    def from_position(position: Any, joint_names: Sequence[str] | None = None) -> "JointState":
        position = np.asarray(position, dtype=np.float64)
        return JointState(position, position * 0.0, position * 0.0, joint_names, position * 0.0)

    @staticmethod
    def from_numpy(joint_names: Sequence[str], position: Any, velocity: Any = None, acceleration: Any = None,
                   jerk: Any = None) -> "JointState":
        return JointState(position, velocity, acceleration, joint_names, jerk)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.position.shape)

    @property
    def ndim(self) -> int:
        return self.position.ndim

    def __len__(self) -> int:
        return len(self.position)

    def __getitem__(self, index: Any) -> "JointState":
        def at(value: Any) -> Any:
            return None if value is None else value[index]
        return JointState(at(self.position), at(self.velocity), at(self.acceleration), self.joint_names,
                          at(self.jerk), self.dt)

    def clone(self) -> "JointState":
        def copy(value: Any) -> Any:
            return None if value is None else value.copy()
        return JointState(copy(self.position), copy(self.velocity), copy(self.acceleration), self.joint_names,
                          copy(self.jerk), self.dt)

    def __repr__(self) -> str:
        return f"JointState(position={np.round(self.position, 4).tolist()}, joint_names={self.joint_names})"


class _FramePoses:
    """Poses of named tool frames, ``position`` ``(batch, horizon, links, ..., 3)`` and ``quaternion`` ``(..., 4)``
    wxyz."""

    def __init__(self, tool_frames: Sequence[str], position: Any, quaternion: Any, ndim: int, what: str) -> None:
        self.tool_frames = list(tool_frames)
        self.position, self.quaternion = np.asarray(position, np.float64), np.asarray(quaternion, np.float64)
        if self.position.ndim != ndim or self.position.shape[2] != len(self.tool_frames):
            raise ValueError(f"{what} position must be {ndim}D over {len(self.tool_frames)} links, "
                             f"got {self.position.shape}")

    batch_size = property(lambda self: self.position.shape[0])
    horizon = property(lambda self: self.position.shape[1])
    num_links = property(lambda self: self.position.shape[2])

    def get_link_pose(self, link_name: str) -> Pose:
        """One frame's poses, every batch, horizon (and goalset) row: ``(rows, 3/4)``."""
        if link_name not in self.tool_frames:
            raise ValueError(f"Link {link_name} not found in {self.tool_frames}")
        index = self.tool_frames.index(link_name)
        return Pose(self.position[:, :, index].reshape(-1, 3), self.quaternion[:, :, index].reshape(-1, 4),
                    name=link_name)

    def to_dict(self) -> dict[str, Pose]:
        return {name: self.get_link_pose(name) for name in self.tool_frames}


class ToolPose(_FramePoses):
    """The poses of tool frames, ``(batch, horizon, links, 3/4)``, as cuRobo's kinematics answers them."""

    def __init__(self, tool_frames: Sequence[str], position: Any, quaternion: Any) -> None:
        super().__init__(tool_frames, position, quaternion, 4, "ToolPose")

    def as_goal(self, ordered_tool_frames: Sequence[str] | None = None) -> "GoalToolPose":
        frames = list(ordered_tool_frames or self.tool_frames)
        order = [self.tool_frames.index(name) for name in frames]
        return GoalToolPose(frames, self.position[:, :, order, None], self.quaternion[:, :, order, None])


class GoalToolPose(_FramePoses):
    """Goal poses of tool frames, ``(batch, horizon, links, goalset, 3/4)``, as cuRobo's;
    ``GoalToolPose.from_poses({frame: Pose})`` builds one."""

    def __init__(self, tool_frames: Sequence[str], position: Any, quaternion: Any) -> None:
        super().__init__(tool_frames, position, quaternion, 5, "GoalToolPose")

    num_goalset = property(lambda self: self.position.shape[3])

    @classmethod
    def from_poses(cls, pose_dict: Mapping[str, Pose], ordered_tool_frames: Sequence[str] | None = None,
                   num_goalset: int = 1) -> "GoalToolPose":
        """One goal per frame; each ``Pose`` holds ``batch * num_goalset`` rows."""
        if not pose_dict:
            raise ValueError("pose_dict cannot be empty")
        frames = list(ordered_tool_frames) if ordered_tool_frames else list(pose_dict)
        missing = set(frames) - set(pose_dict)
        if missing:
            raise ValueError(f"Missing poses for links: {missing}")
        for name in frames:
            _is_pose(pose_dict[name], f"the goal of {name}")
        batch = len(pose_dict[frames[0]]) // num_goalset
        position = np.stack([pose_dict[name].position.reshape(batch, num_goalset, 3) for name in frames], axis=1)
        quaternion = np.stack([pose_dict[name].quaternion.reshape(batch, num_goalset, 4) for name in frames], axis=1)
        return cls(frames, position[:, None], quaternion[:, None])

    def _wire(self, planner: "MotionPlanner") -> list[Any]:
        """Each goal of the batch as the engine's ``{frame: [x, y, z, qx, qy, qz, qw]}``, or that pose alone for a
        planner of one tool frame."""
        if self.horizon != 1 or self.num_goalset != 1:
            raise ValueError("the planner service plans to one goal pose per frame: horizon 1 and goalset 1, "
                             f"not {self.horizon} and {self.num_goalset}")
        if set(self.tool_frames) != set(planner.tool_frames):
            raise ValueError(f"a goal names every tool frame of the planner: {planner.tool_frames}, "
                             f"not {self.tool_frames}")
        poses = {name: self.get_link_pose(name)._wire() for name in self.tool_frames}
        if len(self.tool_frames) == 1:  # as the planner's own pipeline asks for one frame
            return list(poses[self.tool_frames[0]])
        return [{name: poses[name][row] for name in self.tool_frames} for row in range(self.batch_size)]


# ---- results ---------------------------------------------------------------------------------------------------

class KinematicsState:
    """The robot at joint states, from cuRobo's one model: ``tool_poses`` (a ``ToolPose``: a frame's poses are
    ``state.tool_poses.get_link_pose(frame)``) and ``robot_spheres`` ``(batch, horizon, spheres, 4)``: ``x, y, z,
    radius`` in the base frame, with what the planner holds (an empty slot's radius is negative)."""

    def __init__(self, tool_poses: ToolPose, robot_spheres: np.ndarray) -> None:
        self.tool_poses, self.robot_spheres = tool_poses, robot_spheres

    @property
    def tool_frames(self) -> list[str]:
        return self.tool_poses.tool_frames

    def get_link_spheres(self) -> np.ndarray:
        return self.robot_spheres


def _array(value: Any, dtype: Any = np.float64) -> np.ndarray | None:
    """A result's array as numpy: a wire array decoded, a list read; None stays None."""
    if value is None:
        return None
    return (decode_array(value) if isinstance(value, Mapping) else np.asarray(value)).astype(dtype)


def _trajectory(found: Mapping[str, Any] | None) -> JointState | None:
    if not found:
        return None
    return JointState(_array(found["positions"]), _array(found.get("velocities")), joint_names=found["joint_names"],
                      dt=float(found["dt_s"]))


class TrajOptSolverResult:
    """A plan (``plan_pose``, ``plan_cspace``): cuRobo's result of the last attempt, a failed one too: ``success``
    ``(1,)``, ``position_error`` and ``rotation_error`` (``(1, 1)``; ``cspace_error`` of a joint goal), ``solve_time``
    (cuRobo's, summed over the attempts) and ``total_time``, the optimized knots (``solution``, ``js_solution``) and
    ``interpolated_trajectory`` (``get_interpolated_plan()``: position, velocity, dt; a failed plan's best one, which
    cuRobo keeps), with the engine's record of every IK attempt in ``debug_info``."""

    def __init__(self, outcome: Mapping[str, Any]) -> None:
        trajectory, detail, found = outcome.get("trajectory"), outcome.get("detail") or {}, outcome.get("result") or {}
        self.success = _array(found["success"], bool) if found else np.array([trajectory is not None])
        self.position_error, self.rotation_error, self.cspace_error = (
            _array(found.get(name)) for name in ("position_error", "rotation_error", "cspace_error"))
        self.solve_time = float(found.get("solve_time_s") or detail.get("solve_time_s") or 0.0)
        self.total_time = float(found.get("total_time_s") or self.solve_time)
        self.solution = _array(found.get("solution"))
        self.js_solution = None if self.solution is None else JointState(self.solution)
        self.interpolated_trajectory = _trajectory(found.get("interpolated_trajectory") or trajectory)
        self.debug_info = {"ik_solved": outcome.get("ik_solved"), "ik_attempts": outcome.get("ik_attempts"),
                           "ik_successes_per_attempt": detail.get("ik_successes_per_attempt")}

    def get_interpolated_plan(self) -> JointState | None:
        return self.interpolated_trajectory


class IKSolverResult:
    """IK of a batch of goals, as cuRobo's, ``return_seeds`` ranked seeds each: ``success`` and ``feasible`` (every
    constraint met, whatever the pose) ``(batch, seeds)``, ``solution`` ``(batch, seeds, dof)`` (failed seeds' joints
    too) and ``js_solution``, ``position_error`` and ``rotation_error`` ``(batch, seeds)``, ``solve_time``."""

    def __init__(self, found: Mapping[str, Any], joint_names: Sequence[str]) -> None:
        self.success, self.feasible = _array(found["success"], bool), _array(found["feasible"], bool)
        self.solution = _array(found["solution"])
        self.js_solution = JointState(self.solution, joint_names=joint_names)
        self.position_error, self.rotation_error = _array(found["position_error"]), _array(found["rotation_error"])
        self.solve_time = self.total_time = float(np.sum(_array(found["solve_time_s"])))
        self.goalset_index, self.debug_info = None, {}


class CollisionCheck:
    """The engine's check of each joint state, ``(batch, horizon)``: ``within_limits``, ``self_collision`` and
    ``world_collision`` (cost, zero is clear; NaN without a world)."""

    def __init__(self, checks: Sequence[Mapping[str, Any]], shape: tuple[int, int]) -> None:
        self.within_limits = np.array([bool(item["within_limits"]) for item in checks]).reshape(shape)
        self.self_collision = np.array([float(item["self_collision"]) for item in checks]).reshape(shape)
        self.world_collision = np.array([math.nan if item["world_collision"] is None else float(item["world_collision"])
                                         for item in checks]).reshape(shape)


class JointLimits:
    """The planner's joint limits: ``position`` ``(2, dof)``, rows lower and upper (velocity and the rest are not
    served)."""

    def __init__(self, joint_names: Sequence[str], position: Any) -> None:
        self.joint_names, self.position = list(joint_names), np.asarray(position, dtype=np.float64)
        self.velocity = self.acceleration = self.jerk = self.effort = None


# ---- the world -------------------------------------------------------------------------------------------------

class VoxelGrid:
    """A signed-distance grid (negative inside), as cuRobo's: ``dims`` in metres centred at ``pose`` in the base
    frame (cuRobo's ``[x, y, z, qw, qx, qy, qz]``, an axis-aligned grid ``[x, y, z, 1, 0, 0, 0]``, or a ``Pose``),
    ``voxel_size``, and ``feature_tensor`` of ``round(dims / voxel_size)`` voxels."""

    def __init__(self, name: str, pose: Any = None, dims: Sequence[float] = (0.0, 0.0, 0.0),
                 voxel_size: float = 0.02, feature_tensor: Any = None, xyzr_tensor: Any = None,
                 feature_dtype: Any = None) -> None:
        self.name, self.dims, self.voxel_size = name, [float(item) for item in dims], float(voxel_size)
        pose = pose if isinstance(pose, Pose) else Pose.from_wxyz((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0) if pose is None
                                                                  else pose)
        if len(pose) != 1:
            raise ValueError(f"a voxel grid has one pose, not {len(pose)}")
        self.pose = pose.to_wxyz()[0].tolist()
        self.feature_tensor, self.xyzr_tensor = feature_tensor, xyzr_tensor
        self.feature_dtype = feature_dtype if feature_tensor is None else np.asarray(feature_tensor).dtype

    def get_grid_shape(self) -> tuple[list[int], list[float], list[float]]:
        """Voxels per axis, and the grid's low and high corners about its centre."""
        return ([round(dim / self.voxel_size) for dim in self.dims], [-dim / 2 for dim in self.dims],
                [dim / 2 for dim in self.dims])

    def _wire(self) -> dict[str, Any]:
        features = np.asarray(self.feature_tensor)
        if features.dtype.name not in ("float16", "float32"):
            raise ValueError(f"a voxel grid's features are float16 or float32, not {features.dtype}")
        shape = self.get_grid_shape()[0]
        if features.size != math.prod(shape) or len(self.pose) != 7:
            raise ValueError(f"a voxel grid of dims {self.dims} at {self.voxel_size} m holds {shape} voxels "
                             f"({math.prod(shape)}), not {features.size}; its pose is seven numbers")
        return {"name": self.name, "pose": _floats(self.pose), "dims_m": _floats(self.dims),
                "voxel_size_m": self.voxel_size, "features": encode_array(features.reshape(shape))}


class Scene:
    """The planner's world, as cuRobo's ``Scene``: here ``voxel`` holds exactly one ``VoxelGrid``."""

    def __init__(self, sphere: Any = None, cuboid: Any = None, capsule: Any = None, cylinder: Any = None,
                 mesh: Any = None, voxel: Sequence[VoxelGrid] | None = None, objects: Any = None) -> None:
        self.sphere, self.cuboid, self.capsule, self.cylinder, self.mesh = (
            list(value or ()) for value in (sphere, cuboid, capsule, cylinder, mesh))
        self.voxel = list(voxel or ())
        self.objects = list(objects or ()) or [*self.sphere, *self.cuboid, *self.capsule, *self.mesh, *self.cylinder,
                                                *self.voxel]


# ---- the planner -----------------------------------------------------------------------------------------------

class Kinematics:
    """The planner's robot model (``planner.kinematics``)."""

    def __init__(self, planner: "MotionPlanner") -> None:
        self._planner = planner
        self.kinematics_config = KinematicsParams(planner)

    joint_names = property(lambda self: self._planner.joint_names)
    tool_frames = property(lambda self: self._planner.tool_frames)
    dof = property(lambda self: len(self._planner.joint_names))

    def get_dof(self) -> int:
        return self.dof

    def get_joint_limits(self) -> JointLimits:
        return JointLimits(self.joint_names, self._planner._engine.call("joint_limits"))

    @property
    def lock_jointstate(self) -> JointState:
        """The locked joints (the fingers) where the planner holds them now (``update_locked_joints``)."""
        locked = self._planner._engine.call("locked_joints")
        return JointState(np.asarray(list(locked.values()), dtype=np.float64), joint_names=list(locked))

    def compute_kinematics(self, joint_state: JointState) -> KinematicsState:
        return self._planner.compute_kinematics(joint_state)


class KinematicsParams:
    """What the planner's spheres belong to (``planner.kinematics.kinematics_config``)."""

    def __init__(self, planner: "MotionPlanner") -> None:
        self._planner, self._links = planner, None

    def get_sphere_index_from_link_name(self, link_name: str) -> np.ndarray:
        """The rows of ``robot_spheres`` that belong to ``link_name``."""
        if self._links is None:
            self._links = list(self._planner._engine.call("sphere_links"))
        return np.array([index for index, link in enumerate(self._links) if link == link_name], dtype=np.int64)


class IKSolver:
    """The planner's IK solver (``planner.ik_solver``)."""

    def __init__(self, planner: "MotionPlanner") -> None:
        self._planner = planner

    def solve_pose(self, goal_tool_poses: GoalToolPose, current_state: JointState | None = None,
                   seed_config: Any = None, return_seeds: int = 1, run_optimizer: bool = True) -> IKSolverResult:
        """Joints for each goal of the batch, seeded from ``current_state`` (one row, or one per goal), each with its
        ``return_seeds`` best seeds, the failed ones too. The goals are asked in parts of as many as fit (one arm, a
        seed per goal: 11096 goals; 3008 with ``return_seeds=32``), each part one request and one query."""
        if not isinstance(goal_tool_poses, GoalToolPose):
            raise TypeError("solve_pose takes a GoalToolPose (GoalToolPose.from_poses({frame: Pose}))")
        if current_state is None or seed_config is not None or run_optimizer is not True:
            raise ValueError("the planner service solves IK from current_state, with seed_config=None and "
                             "run_optimizer=True")
        planner = self._planner
        goals = goal_tool_poses._wire(planner)
        seeds = planner._rows(current_state)
        if len(seeds) not in (1, len(goals)):
            raise ValueError(f"current_state is one row or one per goal ({len(goals)}), not {len(seeds)}")
        dof, count = len(planner.joint_names), int(return_seeds)
        size = _part(len(planner.tool_frames) * (_numbers(7) + 32) + _numbers(dof) * (len(seeds) > 1),
                     _packed(count * (dof + 2) + 1) + count)
        parts = [planner._engine.call("solve_pose", seeds=seeds if len(seeds) == 1 else seeds[start:start + size],
                                      poses_xyzw=goals[start:start + size], return_seeds=count)
                 for start in range(0, len(goals) or 1, size)]
        found = parts[0] if len(parts) == 1 else {name: np.concatenate([
            _array(part[name], bool if name in ("success", "feasible") else np.float64) for part in parts])
            for name in parts[0]}
        return IKSolverResult(found, planner.joint_names)


class AttachmentManager:
    """Spheres held by a link (``planner.attachment_manager``)."""

    def __init__(self, planner: "MotionPlanner") -> None:
        self._planner, self._attached_link_name = planner, None

    def update(self, sphere_tensor: Any, joint_states: JointState | None = None, link_name: str = "attached_object",
               world_objects_pose_offset: Pose | None = None) -> None:
        """Hold ``sphere_tensor`` (``(n, 4)``: ``x, y, z, radius`` in ``link_name``'s frame) on ``link_name``."""
        if world_objects_pose_offset is not None:
            raise ValueError("the planner service takes spheres in the held link's frame: world_objects_pose_offset "
                             "is None")
        spheres = np.asarray(sphere_tensor, dtype=np.float64).reshape(-1, 4)
        self._planner._engine.call("attach", spheres_tool=_floats(spheres), link=link_name)
        self._attached_link_name = link_name

    def detach(self, link_name: str | None = None) -> None:
        """Clear ``link_name``'s spheres (None: the link last attached to; nothing when none was)."""
        link_name = link_name or self._attached_link_name
        if link_name is None:
            return
        self._planner._engine.call("attach", spheres_tool=None, link=link_name)
        self._attached_link_name = None

    def attach(self, *_: Any, **__: Any) -> None:
        raise NotImplementedError("the planner service fits no spheres to obstacles: fit them and call update()")


class MotionPlanner:
    """cuRobo V2's ``MotionPlanner`` on the planner service: ``plan_pose``, ``plan_cspace``, ``compute_kinematics``,
    ``update_world``, ``reset_seed``, ``ik_solver``, ``kinematics`` and ``attachment_manager``."""

    def __init__(self, transport: Any) -> None:
        """``transport``: any object with ``get(path)`` and ``post(path, payload)`` (``curobo_http.HttpTransport``)."""
        self._engine = _Engine(transport)
        #: The service's ``GET /v1/ready``: its worker session, the worker's identity and the cuRobo revision.
        self.service = self._engine.ready()
        layout = self._engine.call("layout")
        self._joint_names, self._tool_frames = list(layout["joint_names"]), list(layout["tool_frames"])
        #: The links that may hold spheres and their slots, and the voxel layer the world loads into (None: none).
        self.held_links, self.held_slots = list(layout["held_links"]), int(layout["held_slots"])
        self.collision_cache = layout["collision_cache"]
        #: The frame every pose here is in, and the planner's own settings (tolerances, seeds, dt), as the service's.
        self.base_link, self.settings = str(layout["base_link"]), dict(layout["settings"])
        #: Each arm's base in the world, ``{arm: Pose}``, as the service publishes it (empty when it names none).
        self.arm_bases = {arm: Pose.from_xyzw(pose) for arm, pose in (self.service.get("arm_bases_xyzw") or {}).items()}
        self.kinematics = Kinematics(self)
        self.ik_solver = IKSolver(self)
        self.attachment_manager = AttachmentManager(self)

    @classmethod
    def connect(cls, url: str | None = None, **options: Any) -> "MotionPlanner":
        """The planner of the service at ``url``, over ``TRANSPORT(url, **options)`` where the environment installed
        one, else over HTTP (``curobo_http.connect(url, **options)``: ``$CUROBO_BRIDGE_URL`` by default)."""
        if TRANSPORT is not None:
            return cls(TRANSPORT(url, **options))
        try:
            if __package__:
                from .curobo_http import connect
            else:
                from curobo_http import connect
        except ImportError as error:
            raise BridgeError("no transport: copy curobo_http.py beside this file, or give MotionPlanner one") from error
        return cls(connect(url, **options))

    joint_names = property(lambda self: list(self._joint_names))
    tool_frames = property(lambda self: list(self._tool_frames))
    action_dim = property(lambda self: len(self._joint_names))

    def identity(self) -> dict[str, Any]:
        """What the service plans with: cuRobo's version and device, the robot file and ORA's changes, the settings."""
        return self._engine.call("identity")

    def _rows(self, state: JointState, horizon: bool = False) -> list[list[float]]:
        if not isinstance(state, JointState):
            raise TypeError(f"a joint state is a JointState (JointState.from_position), not {type(state).__name__}")
        if state.joint_names is not None and list(state.joint_names) != self._joint_names:
            raise ValueError("Joint names do not match, reorder joints before forward kinematics: the planner's are "
                             f"{self._joint_names}")
        if state.position.shape[-1] != len(self._joint_names) or state.position.ndim > (3 if horizon else 2):
            raise ValueError(f"a joint state is ({len(self._joint_names)},) or (batch, {len(self._joint_names)}), "
                             f"not {state.position.shape}")
        return _floats(state.position.reshape(-1, len(self._joint_names)))

    def _start(self, state: JointState) -> list[float]:
        rows = self._rows(state)
        if len(rows) != 1:
            raise ValueError(f"the planner service plans from one joint state, not a batch of {len(rows)}")
        return rows[0]

    @staticmethod
    def _plan(outcome: Mapping[str, Any]) -> TrajOptSolverResult | None:
        return TrajOptSolverResult(outcome) if (outcome.get("detail") or {}).get("trajopt_result", True) else None

    def plan_pose(self, goal_tool_poses: GoalToolPose, current_state: JointState, use_implicit_goal: bool = True,
                  max_attempts: int = 5, enable_graph_attempt: int = 1) -> TrajOptSolverResult | None:
        """A trajectory from ``current_state`` to the tool poses ``goal_tool_poses`` (base frame); None when no
        attempt's IK solved."""
        if not isinstance(goal_tool_poses, GoalToolPose):
            raise TypeError("plan_pose takes a GoalToolPose (GoalToolPose.from_poses({frame: Pose}))")
        goals = goal_tool_poses._wire(self)
        if len(goals) != 1 or use_implicit_goal is not True:
            raise ValueError("the planner service plans to one goal (batch 1) with the implicit goal")
        return self._plan(self._engine.call("plan_pose", start=self._start(current_state), pose_xyzw=goals[0],
                                            max_attempts=int(max_attempts),
                                            enable_graph_attempt=int(enable_graph_attempt)))

    def plan_cspace(self, goal_state: JointState, current_state: JointState, max_attempts: int = 5,
                    enable_graph_attempt: int = 1) -> TrajOptSolverResult | None:
        """A trajectory from ``current_state`` to the joints ``goal_state``."""
        return self._plan(self._engine.call("plan_joints", start=self._start(current_state),
                                            goal=self._start(goal_state), max_attempts=int(max_attempts),
                                            enable_graph_attempt=int(enable_graph_attempt)))

    def compute_kinematics(self, state: JointState) -> KinematicsState:
        """Every tool frame's pose and the robot's spheres at ``state`` (``(dof,)``, ``(batch, dof)`` or
        ``(batch, horizon, dof)``), base frame. Up to 512 rows (``FIRST_ROWS``) are one request; a larger batch is
        512 rows, then parts of as many as fit (the ARX X5, 104 spheres: 1805 rows, so 20000 rows are 12 requests),
        each part one request and one query."""
        rows = self._rows(state, horizon=True)
        lead = {1: (1, 1), 2: (len(rows), 1)}.get(state.position.ndim, state.position.shape[:2])
        frames = self._tool_frames

        def ask(part: list[list[float]]) -> tuple[Any, np.ndarray]:
            *poses, spheres = self._engine.calls([*(("tool_poses", {"rows": part, "frame": frame}) for frame in frames),
                                                  ("path_spheres", {"rows": part})])
            spheres = decode_array(spheres)
            if spheres.ndim != 3 or not spheres.shape[1]:
                raise BridgeError(f"the planner service answered no collision spheres ({spheres.shape})")
            return np.asarray(poses, dtype=np.float64), spheres                # (frames, rows, 7), (rows, spheres, 4)

        parts = [ask(rows[:FIRST_ROWS])]
        size = _part((len(frames) + 1) * _numbers(len(self._joint_names)),
                     len(frames) * _numbers(7) + _packed(parts[0][1].shape[1] * 4))
        parts += [ask(rows[start:start + size]) for start in range(FIRST_ROWS, len(rows), size)]
        xyzw, spheres = np.concatenate([part[0] for part in parts], 1), np.concatenate([part[1] for part in parts])
        position = np.moveaxis(xyzw[..., :3], 0, 1).reshape(*lead, len(frames), 3)
        quaternion = np.moveaxis(xyzw[..., [6, 3, 4, 5]], 0, 1).reshape(*lead, len(frames), 4)
        return KinematicsState(ToolPose(frames, position, quaternion), spheres.reshape(*lead, *spheres.shape[1:]))

    def update_world(self, scene_cfg: Scene) -> None:
        """Load ``scene_cfg``'s one voxel grid as the planner's world (every solver and the checker see it)."""
        if not isinstance(scene_cfg, Scene):
            raise TypeError("update_world takes a Scene(voxel=[VoxelGrid(...)])")
        if len(scene_cfg.voxel) != 1 or len(scene_cfg.objects) != 1:
            raise ValueError("the planner service's world is one voxel grid: Scene(voxel=[VoxelGrid(...)]), with no "
                             "other obstacle; to empty it, load a grid that is free everywhere")
        self._engine.call("load_world", grid=scene_cfg.voxel[0]._wire())

    def reset_seed(self) -> None:
        """Reset the IK, trajectory and graph seeds, as cuRobo's."""
        self._engine.call("reset_seeds")

    def update_locked_joints(self, lock_joints: Mapping[str, float] | None = None) -> dict[str, float]:
        """Lock the joints at ``lock_joints`` (``{joint: position}`` of the planner's locked joints, the fingers; the
        others at the robot file's value; None: all at it) in every solver and the checker, as cuRobo v0.7's
        ``MotionGen.update_locked_joints``: plan, solve and check with the jaws as they are. Answers the locked
        joints now (``kinematics.lock_jointstate``)."""
        given = None if lock_joints is None else {str(name): float(value) for name, value in lock_joints.items()}
        return dict(self._engine.call("update_locked_joints", lock_joints=given))


class RobotCollisionChecker:
    """The service's collision checker on ``planner``'s scene and robot (zero activation distance)."""

    def __init__(self, planner: MotionPlanner) -> None:
        self._planner = planner

    def check(self, q: Any) -> CollisionCheck:
        """The engine's check of joint positions ``q`` (``(batch, horizon, dof)``), 1024 states (``MAXIMUM_CALLS``)
        a request (one query)."""
        array = np.asarray(q, dtype=np.float64)
        if array.ndim != 3:
            raise ValueError(f"q must have shape [batch, horizon, dof], got {tuple(array.shape)}")
        rows = self._planner._rows(JointState(array), horizon=True)
        return CollisionCheck([found for start in range(0, len(rows) or 1, MAXIMUM_CALLS) for found in
                               self._planner._engine.calls([("check", {"joints": row})
                                                            for row in rows[start:start + MAXIMUM_CALLS]])],
                              tuple(array.shape[:2]))

    def _states(self, q: Any) -> tuple[list[list[float]], tuple[int, ...]]:
        array = np.asarray(q, dtype=np.float64)
        if array.ndim != 3:
            raise ValueError(f"q must have shape [batch, horizon, dof], got {tuple(array.shape)}")
        return self._planner._rows(JointState(array), horizon=True), tuple(array.shape)

    def _ask(self, method: str, rows: list[list[float]], answer: int, dtype: Any) -> np.ndarray:
        """``method``'s array of ``rows``, asked in parts of as many as fit (each one request and one query), joined."""
        size = _part(_numbers(len(self._planner.joint_names)), answer)
        return np.concatenate([_array(self._planner._engine.call(method, rows=rows[start:start + size]), dtype)
                               for start in range(0, len(rows) or 1, size)])

    def validate(self, q: Any) -> np.ndarray:
        """cuRobo's ``validate``, ``(batch, horizon)``: True where its bound cost, its self-collision and its world
        collision are all zero. One arm: 26214 states a request (one query)."""
        rows, shape = self._states(q)
        return self._ask("validate", rows, 1, bool).reshape(shape[:2])

    def get_bound(self, q: Any) -> np.ndarray:
        """cuRobo's ``get_bound``, ``(batch, horizon, dof)``: each joint's limit cost, zero within its limits. One
        arm: 26214 states a request (one query)."""
        rows, shape = self._states(q)
        return self._ask("bound", rows, _packed(shape[-1]), np.float64).reshape(shape)


__all__ = [
    "ANSWER_SCHEMA", "ARRAY_DTYPES", "AttachmentManager", "BridgeError", "CollisionCheck", "EngineError",
    "GoalToolPose", "IKSolver", "IKSolverResult", "JointLimits", "JointState", "Kinematics",
    "KinematicsParams", "KinematicsState", "METHODS", "MAXIMUM_CALLS", "MotionPlanner", "Pose", "REQUEST_SCHEMA",
    "RobotCollisionChecker", "SERVICE_SCHEMA", "Scene", "ServiceRestarted", "TRANSPORT", "ToolPose",
    "TrajOptSolverResult", "VoxelGrid", "decode_array", "encode_array", "matrix_to_quaternion", "quaternion_multiply",
    "quaternion_to_matrix",
]
