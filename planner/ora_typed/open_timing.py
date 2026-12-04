"""``robot.timing.retime`` computed in the sandbox with numpy alone: the same arguments and the same ``Trajectory``.

    from robot import open_timing, timing
    trajectory = open_timing.retime({"left": rows}, timing.NORMAL, timing.CAREFUL, budget=200)

The method is the environment's timing worker's (``ora/environment/planners/timing/retime.py``) without its libraries:

1. the path's rows without repeats, then nodes at most ``JOINT_GRID_SPACING_RAD`` apart (largest joint) along the
   straight joint lines between them, its corners kept (the move stops there), each node's link6 pose by ``fk``;
2. each corner-to-corner piece on the worker's gridpoints (even, denser where it leaves and reaches rest), parameterized
   by its joint arc length; every cap at once at each gridpoint, ``MARGIN`` below it: each joint's speed and
   acceleration, link6's speed, turn rate and ramps (their slopes along the path from the nodes' poses), the slow caps
   from the gridpoint at or before the last ``SLOW_APPROACH_M``, and near rest the speed a constant jerk reaches;
3. the fastest profile under them by a forward-backward pass over the gridpoints (constant path acceleration per grid
   segment, the bound TOPP-RA's ``ParametrizeConstAccel`` meets for these constraints), sampled at whole native
   actions and stretched uniformly so the last one ends on the goal;
4. the jerk check of every tick (``certify``): the least peak jerk that carries each joint from one row's state to
   the next's (position, velocity and acceleration as the rows give them), a closed form (``tick_jerk``: 5.20 times
   the rows' third difference over the tick cubed); a timing with ticks past the jerk is timed again with every
   acceleration lower, the worker's backoff;
5. the wrist check (``paced_path_wrist_unwind``), the budget (``paced_motion_budget``, or the longest first part that
   fits, never inside a large wrist turn) and the reports, as today's.

Every step is array arithmetic: a whole path of 40 to 150 rows is timed in 2 ms (4 ms at worst, one thread; a cut to a
budget, which times the path's first parts, 12 ms). Until 2026-11-30 step 4 asked a linear programme
(``scipy.optimize.linprog``, 32 pieces a tick) for that least peak, with the joint's acceleration and speed bounded
inside the tick, about 2 ms a tick and joint: seconds wherever the rows' accelerations stood at a low cap (the ALOHA's
1.1 rad/s2, the YAM's 2.4), where it mostly found no profile at any backoff and answered the first timing uncertified,
and on the X5's ``FAST``. The closed form is that programme's answer without those two bounds. Measured on the four
robots' facts (432 timings of curved paths, one and two arms, the three paces): 409 the same tick count as the
programme's, their knots the same bit for bit where compared; the others, the X5's short ``FAST`` moves and two of the
YAM's, 0.75 to 1.4 times as long, 7 ticks at most.

What it leaves out: the worker's Ruckig run of every tick (``tick_jerk`` stands in for it) and its cubic spline
through the nodes (the path's curvature in the ramps: on a curved path the rows' own accelerations stand up to 1.4
times a low joint cap, as they did). Robot facts come from ``robot.spec()`` (the native action, the largest step per
point, the joint limits, the wrist joint, the jerk of a pace that names none where the spec states one); link6 poses
from ``fk`` or, by default, the episode's cuRobo planner (``robot.curobo``: one ``MotionPlanner`` per process, one FK
query per call). A path's link6 lengths and turns do not depend on the frame, so one planner's FK serves either arm.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import errors, motion

try:  # the sandbox with the open driver: the package's own timing stays beside robot.timing (library.typed_binds)
    from ._closed_timing import CAPS, RETIME, SLOW_APPROACH_M, UNBOUNDED, Pace, Trajectory
except ImportError:
    from .timing import CAPS, RETIME, SLOW_APPROACH_M, UNBOUNDED, Pace, Trajectory

#: The worker's settings [environment/planners/timing/retime.py]: every cap held this far below it; gridpoints at most
#: GRID_STEP_RAD apart and at least MIN_GRIDPOINTS per piece, REST_GRIDPOINTS more within REST_GRID_RAD of each end;
#: the share of the jerk limit a joint may use leaving or reaching rest.
MARGIN = 0.97
GRID_STEP_RAD, MIN_GRIDPOINTS = 0.01, 100
REST_GRIDPOINTS, REST_GRID_RAD, REST_JERK_SHARE = 12, 0.05, 0.5
#: The path's grid [environment/controllers/motion_pace.py]: nodes at most this far apart (largest joint), rows this
#: close to the row before repeat it, a turn of the joint-space direction past CORNER_DEG is a corner (a stop).
JOINT_GRID_SPACING_RAD, DUPLICATE_ROW_RAD, CORNER_DEG = 0.02, 1e-6, 20.0
#: The wrist checks [motion_pace.py]: a monotonic wrist turn this large is never cut part way; link6 may turn at most
#: this much more than from its start to its end orientation.
LARGE_WRIST_TURN_RAD, MAX_UNREQUESTED_TURN_DEG = math.pi / 2, 45.0
#: The worker's certification [retime.py]: a timing whose rows a jerk-limited servo cannot follow is timed again with
#: every acceleration BACKOFF lower, at most MAX_ATTEMPTS times; a tick it cannot run in one tick adds its overrun times
#: link6's speed there, at most DEVIATION_TOLERANCE_M in all, none past MAX_TICK_OVERRUN of a tick. Here the servo's
#: jerk over a tick is the least peak jerk between the rows' states (``tick_jerk``).
BACKOFF, MAX_ATTEMPTS, DEVIATION_TOLERANCE_M, MAX_TICK_OVERRUN = 0.8, 8, 0.001, 0.25
#: Where the least peak jerk of a tick switches sign, as a share of the tick from each end: between consecutive rows'
#: states (central differences) the conditions are the rows' third difference d times (1/T^2, 1/2T, 0), whose least
#: peak is the profile -J, +J, -J switching at 1/2 -+ m with 4 m^3 + 3 m = 1 and J = |d| / T^3 / (4 m - 1), 5.20 times
#: the third difference over the tick cubed (the programme's 32 pieces gave 5.23).
JERK_SWITCH = 0.5 - math.sinh(math.asinh(1.0) / 3.0)
#: The jerk a pace naming none is held to where the spec states none [environment/controllers/motion_timing.py
#: DEFAULT_JERK_RAD_S3, "unverified": the X5 publishes no joint jerk].
UNSTATED_JERK_RAD_S3 = 1000.0
WRIST_UNWIND, BUDGET = "paced_path_wrist_unwind", "paced_motion_budget"
TINY = 1e-9
IMPLEMENTATION = "open_timing"


class Refusal(Exception):
    """A move refused before anything moved: ``code``, the message and its ``constraints`` (today's words)."""

    def __init__(self, code: str, message: str, constraints: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.code, self.constraints = code, dict(constraints)


@dataclass(frozen=True)
class Facts:
    """What the timing reads of the robot: the native action, the largest step per point, the joint limits (the last
    joint the wrist), the jerk of a pace that names none and the joint acceleration no pace exceeds (``robot.spec()``'s;
    none stated: none)."""

    tick_s: float
    max_step_rad: float
    joint_limits_rad: np.ndarray
    jerk_rad_s3: float
    joint_accel_ceiling: float = math.inf

    @classmethod
    def of(cls, spec: Any) -> "Facts":
        stated, accel = (spec.get(name) if hasattr(spec, "get") else None
                         for name in ("joint_jerk_rad_s3", "joint_accel_rad_s2"))
        return cls(float(spec.native_action_s), float(spec.max_joint_step_rad),
                   np.asarray(spec.joint_limits_rad, dtype=float),
                   float(stated) if stated else UNSTATED_JERK_RAD_S3, float(accel) if accel else math.inf)

    @property
    def joint_speed_ceiling(self) -> float:
        return self.max_step_rad / self.tick_s


@dataclass(frozen=True)
class Caps:
    """One region's caps in SI units (``inf``: none): link6's speed, turn rate and ramps; every joint's speed and
    acceleration."""

    linear: float
    angular: float
    linear_accel: float
    angular_accel: float
    joint_speed: float
    joint_accel: float

    @classmethod
    def of(cls, caps: Mapping[str, Any], ceiling: float, accel_ceiling: float = math.inf) -> "Caps":
        def value(name: str, convert: Callable[[float], float] = float) -> float:
            return math.inf if caps.get(name) is None else float(convert(caps[name]))

        return cls(value("linear_m_s"), value("angular_deg_s", math.radians), value("linear_accel_m_s2"),
                   value("angular_accel_deg_s2", math.radians), min(value("joint_speed_rad_s"), ceiling),
                   min(value("joint_accel_rad_s2"), accel_ceiling))

    def tighter(self, other: "Caps") -> "Caps":
        return Caps(*(min(a, b) for a, b in zip(self.__dict__.values(), other.__dict__.values())))

    def scaled(self, factor: float) -> "Caps":
        """These caps with every acceleration times ``factor``."""
        return Caps(self.linear, self.angular, self.linear_accel * factor, self.angular_accel * factor,
                    self.joint_speed, self.joint_accel * factor)


# -- 1. the path on nodes ---------------------------------------------------------------------------------------------

def distinct_rows(points: np.ndarray) -> np.ndarray:
    """The rows without those that repeat the row before them; the first and the last exactly."""
    keep = [0]
    for index in range(1, len(points)):
        if float(np.max(np.abs(points[index] - points[keep[-1]]))) > DUPLICATE_ROW_RAD:
            keep.append(index)
    found = points[keep].copy()
    if len(found) > 1:
        found[-1] = points[-1]
    return found


def corners(points: np.ndarray) -> list[int]:
    """The rows that split the path: its ends and every row where its direction turns past ``CORNER_DEG``."""
    split = [0]
    for index in range(1, len(points) - 1):
        before, after = points[index] - points[index - 1], points[index + 1] - points[index]
        norms = float(np.linalg.norm(before)) * float(np.linalg.norm(after))
        if norms > 0.0 and float(before @ after) / norms < math.cos(math.radians(CORNER_DEG)):
            split.append(index)
    return [*split, len(points) - 1]


def _spread(points: np.ndarray, cost: np.ndarray, count: int) -> list[np.ndarray]:
    total, reach = float(np.sum(cost)), np.concatenate([[0.0], np.cumsum(cost)])
    nodes = []
    for index in range(count + 1):
        at = total * index / count
        piece = min(int(np.searchsorted(reach, at, side="right")) - 1, len(cost) - 1)
        while cost[piece] <= 0.0 and piece < len(cost) - 1:
            piece += 1
        weight = 0.0 if cost[piece] <= 0.0 else (at - reach[piece]) / cost[piece]
        nodes.append(points[piece] + min(max(weight, 0.0), 1.0) * (points[piece + 1] - points[piece]))
    nodes[0], nodes[-1] = points[0].copy(), points[-1].copy()
    return nodes


def nodes_of(rows: np.ndarray) -> np.ndarray:
    """Nodes evenly spaced along the straight joint lines through ``rows``, at most ``JOINT_GRID_SPACING_RAD`` apart,
    through every corner, the first and last rows exact."""
    points = distinct_rows(rows)
    steps = np.max(np.abs(np.diff(points, axis=0)), axis=1) if len(points) > 1 else np.zeros(0)
    if float(np.sum(steps)) <= 0.0:
        return np.asarray([points[0], points[0]])
    nodes = [points[0].copy()]
    splits = corners(points)
    for first, last in zip(splits, splits[1:]):
        piece = steps[first:last]
        count = max(1, math.ceil(float(np.sum(piece)) / JOINT_GRID_SPACING_RAD - 1e-9))
        nodes.extend(_spread(points[first:last + 1], piece, count)[1:])
    return np.asarray(nodes)


def angle_between(first: Any, second: Any) -> float:
    """The rotation (rad) between two xyzw orientations."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))))))


def lengths(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """link6's length and turn over each segment between consecutive xyz + xyzw poses."""
    linear = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
    angular = np.asarray([angle_between(a[3:7], b[3:7]) for a, b in zip(poses, poses[1:])])
    return linear, angular


# -- 2. and 3. one piece timed rest to rest ---------------------------------------------------------------------------

def gridpoints(length: float) -> np.ndarray:
    """A piece's gridpoints: even along it, and cubically spaced at each end, where it leaves and reaches rest."""
    even = np.linspace(0.0, length, max(MIN_GRIDPOINTS, int(math.ceil(length / GRID_STEP_RAD)) + 1))
    reach = min(REST_GRID_RAD, length / 4.0)
    ends = reach * (np.arange(1, REST_GRIDPOINTS + 1) / REST_GRIDPOINTS) ** 3
    return np.unique(np.concatenate([even, ends, length - ends]))


@dataclass
class Piece:
    """One corner-to-corner piece: its nodes, their joint arc length ``s``, each point's link6 arc length and turn at
    the nodes, and once timed its gridpoints, path speeds ``sd``, times and accelerations ``us``."""

    nodes: np.ndarray
    s: np.ndarray
    sigma: np.ndarray
    theta: np.ndarray
    offset: float
    grid: np.ndarray | None = None
    sd: np.ndarray | None = None
    times: np.ndarray | None = None
    us: np.ndarray | None = None
    zone_from: int | None = None

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def at(self, t: np.ndarray) -> np.ndarray:
        """The path positions the times ``t`` into the piece."""
        t = np.minimum(np.maximum(t, 0.0), self.times[-1])
        index = np.minimum(np.searchsorted(self.times, t, side="right") - 1, len(self.us) - 1)
        tau = t - self.times[index]
        s = self.grid[index] + self.sd[index] * tau + 0.5 * self.us[index] * tau * tau
        return np.minimum(np.maximum(s, self.grid[index]), self.grid[index + 1])

    def joints(self, s: Any) -> np.ndarray:
        return np.stack([np.interp(s, self.s, self.nodes[:, j]) for j in range(self.nodes.shape[1])], axis=-1)


def _slopes(piece: Piece, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At each gridpoint the largest of the two segments it touches: |q'| per joint, each point's sigma' and theta'."""
    ds = np.maximum(np.diff(piece.s), TINY)
    q1 = np.abs(np.diff(piece.nodes, axis=0)) / ds[:, None]
    s1, t1 = np.diff(piece.sigma, axis=1) / ds, np.diff(piece.theta, axis=1) / ds
    right = np.clip(np.searchsorted(piece.s, grid, side="right") - 1, 0, len(ds) - 1)
    left = np.clip(np.searchsorted(piece.s, grid, side="left") - 1, 0, len(ds) - 1)
    return (np.maximum(q1[right], q1[left]), np.maximum(s1[:, right], s1[:, left]),
            np.maximum(t1[:, right], t1[:, left]))


def solve(piece: Piece, move: Caps, zone: Caps | None, zone_from_sigma: list[float], jerk: float) -> Piece:
    """``piece`` with its fastest rest-to-rest profile under every cap at once (module docstring, step 2 and 3)."""
    grid = gridpoints(piece.length)
    q1, s1, t1 = _slopes(piece, grid)
    sigma = np.stack([np.interp(grid, piece.s, values) for values in piece.sigma])
    zone_from = None
    if zone is not None:
        starts = [int(np.nonzero(values <= start + 1e-12)[0][-1]) if np.any(values <= start + 1e-12) else 0
                  for values, start in zip(sigma, zone_from_sigma) if values[-1] > start + 1e-12]
        zone_from = min(starts) if starts else None
    slow = np.arange(len(grid)) >= (len(grid) if zone_from is None else zone_from)

    def cap(name: str) -> np.ndarray:                    # each gridpoint's cap: the slow region's from zone_from on
        return np.where(slow, getattr(zone or move, name), getattr(move, name))

    upper, accel = np.full(len(grid), np.inf), np.full(len(grid), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):  # a slope of zero is no cap (the where)
        for slopes, speed, ramp in ((q1.max(axis=1)[None], "joint_speed", "joint_accel"),
                                    (s1, "linear", "linear_accel"), (t1, "angular", "angular_accel")):
            for slope in slopes:                         # the joints' largest, then each arm's link6
                upper = np.where(slope > TINY, np.minimum(upper, (MARGIN * cap(speed) / slope) ** 2), upper)
                accel = np.where(slope > TINY, np.minimum(accel, MARGIN * cap(ramp) / slope), accel)
    # The speed a constant jerk reaches from rest in the distance to the nearer end (worker rest_speed_squared).
    path_jerk = REST_JERK_SHARE * jerk / np.maximum(q1.max(axis=1), TINY)
    distance = np.minimum(grid, grid[-1] - grid)
    upper = np.minimum(upper, 6.0 ** (4.0 / 3.0) / 4.0 * path_jerk ** (2.0 / 3.0) * distance ** (4.0 / 3.0))
    steps = np.diff(grid)
    bound = np.minimum(accel[:-1], accel[1:])            # a segment's acceleration holds at both its gridpoints
    x, gain = np.minimum(upper, 1e12).tolist(), (2.0 * bound * steps).tolist()
    x[0] = x[-1] = 0.0
    for i in range(len(steps)):                          # forward: no faster than accelerating from the node before
        x[i + 1] = min(x[i + 1], x[i] + gain[i])
    for i in range(len(steps) - 1, -1, -1):              # backward: no faster than braking to the node after
        x[i] = min(x[i], x[i + 1] + gain[i])
    x = np.asarray(x)
    sd = np.sqrt(np.maximum(x, 0.0))
    times = np.concatenate([[0.0], np.cumsum(2.0 * steps / np.maximum(sd[:-1] + sd[1:], TINY))])
    us = (x[1:] - x[:-1]) / (2.0 * steps)
    piece.grid, piece.sd, piece.times, piece.us, piece.zone_from = grid, sd, times, us, zone_from
    return piece


@dataclass
class Timed:
    """A timed path: one row per native action from the start, where each row is along it (``arc``), each point's
    link6 arc length and turn at each row, and the pieces."""

    positions: np.ndarray
    arc: np.ndarray
    sigma: np.ndarray
    theta: np.ndarray
    pieces: list[Piece]
    zone_arc: float | None
    stretch: float
    attempts: int = 1
    scale: float = 1.0
    extended: int = 0
    deviation_m: float = 0.0

    @property
    def ticks(self) -> int:
        return len(self.positions) - 1


def _sampled(nodes: np.ndarray, sigma: np.ndarray, theta: np.ndarray, move: Caps, zone: Caps | None,
             zone_from_sigma: list[float], tick_s: float, jerk: float) -> Timed:
    pieces, offset = [], 0.0
    splits = corners(nodes)
    for first, last in zip(splits, splits[1:]):
        part = nodes[first:last + 1]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(part, axis=0), axis=1))])
        pieces.append(solve(Piece(part, s, sigma[:, first:last + 1], theta[:, first:last + 1], offset), move, zone,
                            zone_from_sigma, jerk))
        offset += pieces[-1].length
    durations = [float(piece.times[-1]) for piece in pieces]
    total = sum(durations)
    count = max(1, math.ceil(total / tick_s - 1e-9))
    starts = np.concatenate([[0.0], np.cumsum(durations)])
    positions, arc = np.zeros((count + 1, nodes.shape[1])), np.zeros(count + 1)
    rows_sigma, rows_theta = np.zeros((sigma.shape[0], count + 1)), np.zeros((sigma.shape[0], count + 1))
    times = total * np.arange(count + 1) / count
    which = np.minimum(np.searchsorted(starts, times, side="right") - 1, len(pieces) - 1)
    for index, piece in enumerate(pieces):               # each piece's rows at once
        rows = np.nonzero(which == index)[0]
        s = piece.at(times[rows] - starts[index])
        positions[rows], arc[rows] = piece.joints(s), piece.offset + s
        rows_sigma[:, rows] = [np.interp(s, piece.s, values) for values in piece.sigma]
        rows_theta[:, rows] = [np.interp(s, piece.s, values) for values in piece.theta]
    positions[0], positions[-1] = nodes[0], nodes[-1]
    zone_arc = next((piece.offset + float(piece.grid[piece.zone_from]) for piece in pieces
                     if piece.zone_from is not None), None)
    return Timed(positions, arc, rows_sigma, rows_theta, pieces, zone_arc, total / (count * tick_s))


def tick_states(positions: np.ndarray, tick_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Each row's velocity and acceleration as the rows give them (central differences), at rest at both ends."""
    velocities, accelerations = np.zeros_like(positions), np.zeros_like(positions)
    velocities[1:-1] = (positions[2:] - positions[:-2]) / (2.0 * tick_s)
    accelerations[1:-1] = (positions[2:] - 2.0 * positions[1:-1] + positions[:-2]) / (tick_s * tick_s)
    return velocities, accelerations


def tick_jerk(start: np.ndarray, end: np.ndarray, duration: float) -> np.ndarray:
    """Per tick and joint, the least peak jerk that carries the joint from its state ``start`` to ``end`` (``(ticks,
    joints, 3)``: position, velocity, acceleration) in exactly ``duration``, in closed form: three constant-jerk
    pieces, three conditions, the pieces ``JERK_SWITCH`` of the tick from each end. Between the states consecutive rows
    give (``tick_states``) no jerk profile has a lower peak (``JERK_SWITCH``); between any two states (the first and
    last ticks, from and to rest) it is one that carries the joint, and between states one constant jerk joins it is
    that jerk."""
    p0, v0, a0 = (start[..., k] for k in range(3))
    p1, v1, a1 = (end[..., k] for k in range(3))
    wanted = np.stack([a1 - a0, v1 - v0 - a0 * duration, p1 - p0 - v0 * duration - a0 * duration ** 2 / 2], axis=-1)
    t = np.array([0.0, JERK_SWITCH, 1.0 - JERK_SWITCH]) * duration
    h = np.array([JERK_SWITCH, 1.0 - 2.0 * JERK_SWITCH, JERK_SWITCH]) * duration
    # what each piece's jerk adds to the end's acceleration, velocity and position
    reach = np.stack([h, h * (duration - t - h / 2), ((duration - t) ** 3 - (duration - t - h) ** 3) / 6])
    return np.abs(np.linalg.solve(reach, wanted[..., None])[..., 0]).max(axis=-1)


def certify(timed: Timed, tick_s: float, jerk: float) -> tuple[int, float]:
    """How many ticks a servo within ``jerk`` cannot run in one tick (``tick_jerk`` between the rows' states), and the
    deviation they add (their overrun times link6's speed there)."""
    states = np.stack([timed.positions, *tick_states(timed.positions, tick_s)], axis=-1)
    limit = jerk * (1.0 + 1e-6)
    over = np.nonzero(tick_jerk(states[:-1], states[1:], tick_s).max(axis=1) > limit)[0]
    # The shortest duration each of those ticks can take (in 1% steps of a tick): the servo runs behind the rows by it.
    longer = np.zeros(len(over), dtype=int)
    for step in range(1, int(MAX_TICK_OVERRUN * 100) + 1):
        waiting = np.nonzero(longer == 0)[0]
        if not len(waiting):
            break
        ticks = over[waiting]
        fits = tick_jerk(states[ticks], states[ticks + 1], tick_s * (1 + step / 100)).max(axis=1) <= limit
        longer[waiting[fits]] = step
    if np.any(longer == 0):
        return len(over), math.inf
    speeds = np.max(np.diff(timed.sigma, axis=1), axis=0) / tick_s
    return len(over), sum((tick_s * int(step) / 100 * float(speeds[tick]) for tick, step in zip(over, longer)), 0.0)


def time_nodes(nodes: np.ndarray, sigma: np.ndarray, theta: np.ndarray, move: Caps, zone: Caps | None,
               zone_from_sigma: list[float], tick_s: float, jerk: float) -> Timed:
    """The path through ``nodes`` (each point's link6 arc length and turn at them) timed at ``tick_s``, its
    accelerations lowered until a jerk-limited servo can follow its rows (``certify``)."""
    scale, first = 1.0, None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        timed = _sampled(nodes, sigma, theta, move.scaled(scale), zone.scaled(scale) if zone else None,
                         zone_from_sigma, tick_s, jerk)
        extended, deviation = certify(timed, tick_s, jerk)
        timed.attempts, timed.scale, timed.extended, timed.deviation_m = attempt, scale, extended, deviation
        if deviation <= DEVIATION_TOLERANCE_M:
            return timed
        first = first or timed
        scale *= BACKOFF
    return first  # none certified (today's falls back to its uncertified pass too): the first, its deviation said


# -- 4. the checks and the answer -------------------------------------------------------------------------------------

def wrist_turn_spans(values: np.ndarray) -> list[tuple[int, int]]:
    """Node spans over which one joint turns monotonically by at least ``LARGE_WRIST_TURN_RAD``."""
    deltas = np.diff(np.asarray(values, dtype=float))
    spans, first, last, sign, turned = [], 0, 0, 0, 0.0
    for index, delta in enumerate(deltas):
        step = 0 if abs(delta) <= 1e-12 else (1 if delta > 0 else -1)
        if step == 0:
            continue
        if step != sign:
            if sign != 0 and turned >= LARGE_WRIST_TURN_RAD - 1e-12:
                spans.append((first, last + 1))
            first, sign, turned = index, step, 0.0
        turned += abs(float(delta))
        last = index
    if sign != 0 and turned >= LARGE_WRIST_TURN_RAD - 1e-12:
        spans.append((first, last + 1))
    return spans


def wrist_report(start: np.ndarray, rows: np.ndarray, joint: int, limits: np.ndarray) -> dict[str, float]:
    """The wrist joint from the start through every row, in degrees (today's ``wrist`` report)."""
    values = np.concatenate([[float(start[joint])], np.asarray(rows, dtype=float)[:, joint]])
    margin = float(min(np.min(values - limits[0]), np.min(limits[1] - values)))
    return {"start_deg": round(math.degrees(values[0]), 2), "end_deg": round(math.degrees(values[-1]), 2),
            "min_deg": round(math.degrees(values.min()), 2), "max_deg": round(math.degrees(values.max()), 2),
            "travel_deg": round(math.degrees(float(np.sum(np.abs(np.diff(values))))), 2),
            "min_limit_margin_deg": round(math.degrees(margin), 2)}


def path_turns(poses: np.ndarray) -> dict[str, float]:
    _, angular = lengths(poses)
    return {"path_turn_deg": round(math.degrees(float(np.sum(angular))), 2),
            "requested_turn_deg": round(math.degrees(angle_between(poses[0][3:7], poses[-1][3:7])), 2)}


def _caps_report(caps: Mapping[str, Any]) -> dict[str, Any]:
    return {"linear_m_s": caps.get("linear_m_s"), "angular_deg_s": caps.get("angular_deg_s"),
            "joint_speed_deg_s": round(math.degrees(float(caps["joint_speed_rad_s"])), 3),
            **({} if caps.get("joint_jerk_rad_s3") is None else {"joint_jerk_rad_s3": caps["joint_jerk_rad_s3"]})}


def _fit_budget(timed: Callable[[int], Timed], segments: int, budget: int, needed: int,
                spans: list[tuple[int, int]], fractions: np.ndarray) -> tuple[Timed, int]:
    """The longest first part whose ticks fit ``budget``, never ending inside a large wrist turn."""
    low, high, best = 1, segments, None
    while low <= high:
        middle = (low + high) // 2
        candidate = timed(middle)
        if candidate.ticks <= budget:
            best, low = (middle, candidate), middle + 1
        else:
            high = middle - 1
    if best is None:
        raise Refusal(BUDGET, f"a budget of {budget} ticks does not cover even the first part of the move",
                      {"tick_budget": budget})
    nodes, span = best[0], None
    while (inside := next((item for item in spans if item[0] < nodes < item[1]), None)) is not None:
        nodes, span = inside[0], inside
    if nodes == 0:
        raise Refusal(BUDGET, f"a budget of {budget} ticks cannot finish the large wrist turn the move starts with, "
                              "and that is never cut part way; nothing was executed. Use a faster speed or split the "
                              "move", {"tick_budget": budget, "needed_ticks": needed, "unsplit_span": {
                                  "from_fraction": round(float(fractions[span[0]]), 4),
                                  "to_fraction": round(float(fractions[span[1]]), 4)}})
    return (best[1], best[0]) if nodes == best[0] else (timed(nodes), nodes)


def time_path(rows: Mapping[str, Any], caps: Mapping[str, Any], slow_caps: Mapping[str, Any] | None = None, *,
              budget: int = UNBOUNDED, cut: bool = True, unwind_check: bool = True,
              fk: Callable[[str, np.ndarray], Any] | None = None, facts: Facts | None = None) -> dict[str, Any]:
    """The timing's answer for ``rows`` (``{arm: rows}``, checked) as the host's ``retime`` answers it: ``status``
    ``timed`` (``path_joints`` per arm, ``fractions``, ``ticks``, ``needed_ticks``, ``fraction_of_move``,
    ``slow_from_tick``, ``duration_s``, ``speed``, ``wrist``) or ``refused`` (``reason``, ``message``,
    ``constraints``). ``caps`` and ``slow_caps`` are ``Pace.caps()`` dicts."""
    facts = facts or Facts.of(_spec())
    fk = fk or curobo_fk
    arms = sorted(rows)
    paths = {arm: np.asarray(rows[arm], dtype=float) for arm in arms}
    width = paths[arms[0]].shape[1]
    nodes = nodes_of(np.hstack([paths[arm] for arm in arms]))
    joints = {arm: nodes[:, index * width:(index + 1) * width] for index, arm in enumerate(arms)}
    need_fk = (unwind_check or slow_caps is not None
               or any(caps.get(name) is not None for name in CAPS[:4]))
    poses = {arm: np.asarray(fk(arm, joints[arm]), dtype=float).reshape(len(nodes), 7) if need_fk
             else np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (len(nodes), 1)) for arm in arms}
    sigma = np.stack([np.concatenate([[0.0], np.cumsum(lengths(poses[arm])[0])]) for arm in arms])
    theta = np.stack([np.concatenate([[0.0], np.cumsum(lengths(poses[arm])[1])]) for arm in arms])
    move = Caps.of(caps, facts.joint_speed_ceiling, facts.joint_accel_ceiling)
    zone = None if slow_caps is None else move.tighter(Caps.of(slow_caps, facts.joint_speed_ceiling))
    jerk = float(caps.get("joint_jerk_rad_s3") or facts.jerk_rad_s3)
    zone_from_sigma = [float(values[-1]) - SLOW_APPROACH_M for values in sigma]
    steps = np.max(np.abs(np.diff(nodes, axis=0)), axis=1)
    fractions = (np.concatenate([[0.0], np.cumsum(steps) / steps.sum()]) if steps.sum() > 0
                 else np.linspace(0.0, 1.0, len(nodes)))
    fractions[-1] = 1.0
    wrist = width - 1                                    # the wrist is the last joint (spec.joint_names)
    limits = facts.joint_limits_rad[wrist]

    def timed(count: int) -> Timed:
        return time_nodes(nodes[:count + 1], sigma[:, :count + 1], theta[:, :count + 1], move, zone,
                          zone_from_sigma, facts.tick_s, jerk)

    def refused(refusal: Refusal) -> dict[str, Any]:
        return {"status": "refused", "reason": refusal.code, "message": str(refusal),
                "constraints": dict(refusal.constraints), "timing": {"implementation": IMPLEMENTATION}}

    segments = len(nodes) - 1
    if not np.any(steps > 0):
        report = {arm: {**wrist_report(paths[arm][0], paths[arm][:1], wrist, limits), **path_turns(poses[arm][:1])}
                  for arm in arms}
        return {"status": "timed", "reason": None, "path_joints": {arm: [paths[arm][0].tolist()] for arm in arms},
                "fractions": [1.0], "ticks": 1, "needed_ticks": 1, "fraction_of_move": 1.0, "slow_from_tick": None,
                "duration_s": round(facts.tick_s, 6), "speed": {"speed": "explicit", **_caps_report(caps)},
                "wrist": report[arms[0]] if len(arms) == 1 else report,
                "timing": {"implementation": IMPLEMENTATION, "moving": False}}
    whole = timed(segments)
    starts = {arm: paths[arm][0] for arm in arms}
    turns = {}
    for index, arm in enumerate(arms):
        turns[arm] = path_turns(poses[arm])
        extra = turns[arm]["path_turn_deg"] - turns[arm]["requested_turn_deg"]
        if unwind_check and extra > MAX_UNREQUESTED_TURN_DEG:
            evidence = {"wrist": wrist_report(starts[arm], whole.positions[1:, index * width:(index + 1) * width],
                                              wrist, limits)}
            return refused(Refusal(WRIST_UNWIND, "the planned path turns the hand far more than the move asks for "
                                   "(the wrist would unwind the long way round, typically at its joint limit); nothing "
                                   "was executed. Ask for a target orientation nearer the current one", {
                                       **turns[arm], "unrequested_turn_deg": round(extra, 2),
                                       "max_unrequested_turn_deg": MAX_UNREQUESTED_TURN_DEG, **evidence,
                                       **({"arm": arm} if len(arms) > 1 else {})}))
    part, part_segments = whole, segments
    try:
        if whole.ticks > budget and not cut:
            raise Refusal(BUDGET, f"this move needs {whole.ticks} control ticks at the requested speed, more than "
                                  f"the {int(budget)} one action may spend; nothing was executed. Use a faster speed "
                                  "or split the move", {"tick_budget": int(budget), "needed_ticks": whole.ticks})
        if whole.ticks > budget:
            spans = sorted({span for arm in arms for span in wrist_turn_spans(joints[arm][:, wrist])})
            part, part_segments = _fit_budget(timed, segments, budget, whole.ticks, spans, fractions)
    except Refusal as refusal:
        return refused(refusal)
    node_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))])
    row_fractions = np.interp(part.arc, node_arc, fractions)
    row_fractions[0], row_fractions[-1] = 0.0, float(fractions[part_segments])
    slow_from = None
    if part.zone_arc is not None:
        slow_from = next((row for row in range(1, part.ticks + 1) if part.arc[row] > part.zone_arc + 1e-12), None)
    knots = {arm: part.positions[1:, index * width:(index + 1) * width] for index, arm in enumerate(arms)}
    linear = max(float(np.max(np.diff(values), initial=0.0)) for values in part.sigma) / facts.tick_s
    angular = max(float(np.max(np.diff(values), initial=0.0)) for values in part.theta) / facts.tick_s
    speed = {"speed": "explicit", "slow_approaching": slow_caps is not None, **_caps_report(caps),
             **({"slow_approach_m": SLOW_APPROACH_M, "slow": _caps_report(slow_caps)} if slow_caps else {}),
             "planned_peak_linear_m_s": round(linear, 4), "planned_peak_angular_deg_s": round(math.degrees(angular), 2)}
    reports = {arm: {**wrist_report(starts[arm], knots[arm], wrist, limits), **turns[arm]} for arm in arms}
    return {"status": "timed", "reason": None, "path_joints": {arm: knots[arm].tolist() for arm in arms},
            "fractions": [float(value) for value in row_fractions[1:]], "ticks": part.ticks,
            "needed_ticks": whole.ticks, "fraction_of_move": float(fractions[part_segments]),
            "slow_from_tick": slow_from, "duration_s": round(part.ticks * facts.tick_s, 6), "speed": speed,
            "wrist": reports[arms[0]] if len(arms) == 1 else reports,
            "timing": {"implementation": IMPLEMENTATION, "stretch": round(part.stretch, 6),
                       "attempts": part.attempts, "acceleration_scale": round(part.scale, 6),
                       "extended_segments": part.extended, "max_deviation_m": round(part.deviation_m, 7),
                       "raw_duration_s": round(float(sum(p.times[-1] for p in part.pieces)), 6),
                       "pieces": len(part.pieces), "nodes": len(nodes)}}


# -- the call a script makes ------------------------------------------------------------------------------------------

_PLANNER: dict[str, Any] = {}


def _spec() -> Any:
    from .interface import spec

    return spec()


def curobo_fk(arm: str, rows: np.ndarray) -> np.ndarray:
    """link6 at each joint row (x, y, z, qx, qy, qz, qw) by the episode's cuRobo planner, in its base frame: one
    ``MotionPlanner`` per process (two queries, once), one query per call."""
    from .curobo import JointState, MotionPlanner

    if "planner" not in _PLANNER:
        _PLANNER["planner"] = MotionPlanner.connect()
    planner = _PLANNER["planner"]
    state = planner.compute_kinematics(JointState.from_position(np.asarray(rows, dtype=float),
                                                                joint_names=list(planner.joint_names)))
    return np.asarray(state.tool_poses.get_link_pose(planner.tool_frames[0]).to_xyzw(), dtype=float)


def retime(rows: "dict[str, Any]", caps: "Pace | dict[str, float]", slow_caps: "Pace | dict[str, float] | None" = None,
           slow_m: float | None = None, *, budget: int | None = None, cut: bool = True, unwind_check: bool = True,
           fk: Callable[[str, np.ndarray], Any] | None = None) -> Trajectory:
    """The path ``rows`` timed in the script's own process, one point per native action, as the host's retime times it;
    link6 from ``fk`` or the episode's planner (two queries once a program, one a call). ``rows`` ``{arm: rows}`` from
    the measured joints, ``caps`` a ``Pace``, ``slow_caps`` the last ``SLOW_APPROACH_M``'s, ``budget`` native actions
    (None: the whole path), ``cut`` past it the longest first part that fits (else ``paced_motion_budget``),
    ``unwind_check`` refuse a wrist that turns the long way round (``paced_path_wrist_unwind``). ``fk(arm, rows)``:
    link6 poses in any one frame (None: the episode's cuRobo planner). A refusal is the answer (``ok`` False), not an
    error; the method is the module docstring's."""
    found = {}
    if not isinstance(rows, Mapping) or not rows or set(rows) - set(motion.ARMS):
        raise errors.invalid(RETIME, "rows is {arm: rows} for left and/or right", field="rows",
                             received=type(rows).__name__)
    for arm in motion.ARMS:
        if arm in rows:
            item = rows[arm]
            given = item.position if hasattr(item, "position") and hasattr(item, "joint_names") else item
            found[arm] = motion.rows(given, motion.JOINTS, f"rows.{arm}", tool=RETIME)
    if len({len(item) for item in found.values()}) != 1 or len(next(iter(found.values()))) < 2:
        raise errors.invalid(RETIME, "a path is two rows or more, both arms one count", field="rows",
                             received={arm: len(item) for arm, item in found.items()})
    if slow_m is not None and not math.isclose(motion.number(slow_m, "slow_m", tool=RETIME), SLOW_APPROACH_M):
        raise errors.invalid(RETIME, f"the timing's slow final segment is {SLOW_APPROACH_M} m (slow_m None or that); "
                                     "it takes no other length", field="slow_m", received=slow_m)
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 1):
        raise errors.invalid(RETIME, "budget is a whole number of native actions, at least 1, or None",
                             field="budget", received=repr(budget)[:40])
    for name, value in (("cut", cut), ("unwind_check", unwind_check)):
        if not isinstance(value, bool):
            raise errors.invalid(RETIME, f"{name} is True or False", field=name)
    answer = time_path(found, Pace.of(caps).caps(), None if slow_caps is None else Pace.of(slow_caps).caps(),
                       budget=UNBOUNDED if budget is None else budget, cut=cut, unwind_check=unwind_check, fk=fk)
    return Trajectory(answer, {arm: item[0].tolist() for arm, item in found.items()},
                      {arm: item[-1].tolist() for arm, item in found.items()})


__all__ = ["retime", "time_path", "Facts", "Refusal", "IMPLEMENTATION", "MARGIN", "UNSTATED_JERK_RAD_S3"]
