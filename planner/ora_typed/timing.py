"""``robot.timing``: a joint path timed for the robot under speed caps, one joint row per native action (40 ms).

``retime(rows, caps)`` asks the environment's shared timing (the bridge's ``pace_path``; two arms ``pace_path_pair``,
one path parameter for both, so the slower arm sets the pace): every cap of ``caps`` at once at link6 and at each joint,
the jerk it certifies, the wrist check, the slow final segment and the cut to a budget. A ``Pace`` is the caps; ``FAST``,
``NORMAL`` and ``CAREFUL`` are this robot's reference speeds. The answer, a ``Trajectory``, is what
``robot.follow_joint_trajectory`` runs: its ``knots`` start one native action after the path's first row. One call times one
stretch; a path with a stop in it (a staged approach) is two calls joined with ``then``.
``joint_trajectory()`` gives each arm's knots as a trajectory_msgs ``JointTrajectory``.

The timing implementation is the environment's: TOPP-RA with Ruckig where its timing worker passed preflight, else a
forward-backward pass (``ora/environment/controllers/motion_pace.py``); both answer in one form.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import errors, motion
from .results import Record

#: The X5 joint speed limit [toolkit/lib/motion_plan/timing.py]; ``NATIVE_ACTION_S`` and ``MAX_KNOT_STEP_RAD`` are the
#: robot's (``__getattr__``).
JOINT_SPEED_LIMIT_RAD_S = 5.0


def __getattr__(name: str) -> float:
    """``NATIVE_ACTION_S`` and ``MAX_KNOT_STEP_RAD``: the robot's native action and the step it admits per native action
    (``robot.spec()``'s ``native_action_s``, ``max_joint_step_rad``) [ora/contracts/joint_trajectory.py]."""
    if name in ("NATIVE_ACTION_S", "MAX_KNOT_STEP_RAD"):
        return float(motion.fact("native_action_s" if name == "NATIVE_ACTION_S" else "max_joint_step_rad"))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
#: The slow final segment's length; the timing fixes it [toolkit/lib/motion_plan/timing.py SLOW_APPROACH_M].
SLOW_APPROACH_M = 0.02
#: No budget: the whole path [toolkit/lib/motion_plan/timing.py UNBOUNDED_NATIVE_ACTIONS].
UNBOUNDED = 1_000_000
CAPS = ("linear_m_s", "angular_deg_s", "linear_accel_m_s2", "angular_accel_deg_s2", "joint_speed_rad_s",
        "joint_accel_rad_s2", "joint_jerk_rad_s3")
RETIME = "robot.timing.retime"


class Pace:
    """A move's caps: link6's speed and acceleration (``linear_m_s``, ``angular_deg_s``, ``linear_accel_m_s2``,
    ``angular_accel_deg_s2``; None leaves one off), every joint's (``joint_speed_rad_s`` in (0, 5),
    ``joint_accel_rad_s2``) and the jerk the timing certifies (``joint_jerk_rad_s3``; None: the robot's)."""

    __slots__ = CAPS

    def __init__(self, linear_m_s: float | None, angular_deg_s: float | None, linear_accel_m_s2: float | None,
                 angular_accel_deg_s2: float | None, joint_speed_rad_s: float, joint_accel_rad_s2: float,
                 joint_jerk_rad_s3: float | None = None) -> None:
        given = dict(zip(CAPS, (linear_m_s, angular_deg_s, linear_accel_m_s2, angular_accel_deg_s2, joint_speed_rad_s,
                                joint_accel_rad_s2, joint_jerk_rad_s3)))
        for name, value in given.items():
            optional = name not in ("joint_speed_rad_s", "joint_accel_rad_s2")
            if value is None and optional:
                object.__setattr__(self, name, None)
                continue
            number = motion.number(value, name, positive=True, tool="robot.timing.Pace")
            if name == "joint_speed_rad_s" and number >= JOINT_SPEED_LIMIT_RAD_S:
                raise errors.invalid("robot.timing.Pace", f"joint_speed_rad_s is below the X5's "
                                                          f"{JOINT_SPEED_LIMIT_RAD_S} rad/s limit", field=name,
                                     received=number)
            object.__setattr__(self, name, number)

    @classmethod
    def of(cls, value: Any) -> "Pace":
        """A Pace, or the caps as a dict (``{"joint_speed_rad_s": 2.0, ...}``, the ones left out None)."""
        if isinstance(value, Pace):
            return value
        if isinstance(value, Mapping) and set(value) <= set(CAPS):
            return cls(**{name: value.get(name) for name in CAPS})
        raise errors.invalid(RETIME, f"caps are a robot.timing.Pace or a dict of {', '.join(CAPS)}", field="caps",
                             received=type(value).__name__)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a Pace is read-only: make another")

    def caps(self) -> dict[str, float | None]:
        """The caps as the timing request names them (the jerk only where it names one)."""
        found = {name: getattr(self, name) for name in CAPS[:-1]}
        if self.joint_jerk_rad_s3 is not None:
            found["joint_jerk_rad_s3"] = self.joint_jerk_rad_s3
        return found

    def __repr__(self) -> str:
        return "Pace(" + ", ".join(f"{name}={getattr(self, name)}" for name in CAPS if getattr(self, name) is not None) + ")"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Pace) and all(getattr(self, name) == getattr(other, name) for name in CAPS)

    __hash__ = None  # type: ignore[assignment]


#: This robot's reference speeds, each with its source: fast, the motion profile RoboDojo's plans bind
#: [ora/policy/embodiments/arx-x5/motion-profile-v2.json], and its settle; normal and careful with the paced settle
#: [toolkit/lib/motion_run/smooth.py NORMAL, CAREFUL, PACED_SETTLE]. A plan's own profile is ``robot.spec()``'s.
FAST = Pace(None, None, None, None, 4.5, 60.0, 5000.0)
NORMAL = Pace(0.3, 60.0, 1.0, 200.0, 2.5, 15.0)
CAREFUL = Pace(0.1, 20.0, 0.5, 100.0, 1.2, 8.0)
FAST_SETTLE = {"native_actions": 5, "joint_tolerance_rad": 0.003, "joint_speed_rad_s": 0.05}
PACED_SETTLE = {"native_actions": 3, "joint_tolerance_rad": 0.002, "joint_speed_rad_s": 0.05}
#: How far the next stretch of ``Trajectory.then`` may start from where the first ends, per joint (the timing keeps a
#: path's end: the two are one row but for rounding).
THEN_GAP_RAD = 1e-4


class Trajectory(Record):
    """A timed path (``retime``), still the timing's answer as a dict: ``ok`` (timed), ``status`` (``timed`` or
    ``refused``), ``reason``, ``message`` and ``constraints`` (a refusal's: ``paced_path_wrist_unwind``,
    ``paced_motion_budget``), ``knots`` (``{arm: (ticks, 6)}``, one row per native action after ``start``), ``start``
    (``{arm: row}``, the path's first row), ``end`` (its last), ``ticks``, ``needed_ticks`` (the whole path's),
    ``fraction_of_move`` and ``cut_short`` (the budget cut it), ``slow_from_tick`` (where the slow final segment
    begins), ``fractions``, ``duration_s``, ``speed`` (the planned peaks) and ``wrist``. ``then(other)`` joins a
    second stretch after a stop."""

    FIELDS = ("ok", "status", "ticks", "needed_ticks", "fraction_of_move", "slow_from_tick")
    OPTIONAL = {"reason": "it was timed", "message": "it was timed", "slow_from_tick": "no slow final segment",
                "knots": "it was refused", "ticks": "it was refused", "needed_ticks": "it was refused",
                "fraction_of_move": "it was refused", "duration_s": "it was refused"}
    ok: bool
    status: str
    reason: str | None
    message: str | None
    constraints: dict[str, Any]
    knots: dict[str, np.ndarray] | None
    start: dict[str, list[float]]
    end: dict[str, list[float]]
    ticks: int | None
    needed_ticks: int | None
    fraction_of_move: float | None
    cut_short: bool
    slow_from_tick: int | None
    fractions: tuple[float, ...]
    duration_s: float | None
    speed: dict[str, Any]
    wrist: dict[str, Any]
    stops: tuple[int, ...]

    def __init__(self, answer: Mapping[str, Any], start: Mapping[str, list[float]], end: Mapping[str, list[float]],
                 *, stops: tuple[int, ...] = ()) -> None:
        timed = answer.get("status") == "timed"
        arms = list(start)
        joints = answer.get("path_joints")
        knots = None
        if timed:
            knots = {arm: np.asarray(joints[arm] if isinstance(joints, Mapping) else joints, dtype=float).reshape(-1, motion.JOINTS)
                     for arm in arms}
            for array in knots.values():
                array.setflags(write=False)
        fraction = answer.get("fraction_of_move")
        super().__init__(answer, ok=timed, status=str(answer.get("status")), reason=answer.get("reason"),
                         message=answer.get("message"), constraints=dict(answer.get("constraints") or {}),
                         knots=knots, start={arm: list(start[arm]) for arm in arms},
                         end={arm: list(end[arm]) for arm in arms}, ticks=answer.get("ticks"),
                         needed_ticks=answer.get("needed_ticks"),
                         fraction_of_move=None if fraction is None else float(fraction),
                         cut_short=timed and fraction is not None and float(fraction) < 1.0,
                         slow_from_tick=answer.get("slow_from_tick"),
                         fractions=tuple(float(item) for item in answer.get("fractions") or ()),
                         duration_s=answer.get("duration_s"), speed=dict(answer.get("speed") or {}),
                         wrist=dict(answer.get("wrist") or {}), stops=tuple(stops))

    def joint_trajectory(self) -> "dict[str, JointTrajectory]":
        """Each arm's knots as a ``JointTrajectory`` (trajectory_msgs/JointTrajectory, ``time_from_start`` k x 0.04
        s), what ``robot.follow_joint_trajectory`` takes; following this ``Trajectory`` itself also sends what it says
        of itself (cut short, its slow segment)."""
        from .ros_control import JointTrajectory

        if not self.ok:
            raise errors.invalid("robot.timing.Trajectory.joint_trajectory", f"the path was not timed ({self.reason})",
                                 field="trajectory")
        return {arm: JointTrajectory.from_positions(rows) for arm, rows in self.knots.items()}

    def then(self, other: "Trajectory") -> "Trajectory":
        """This stretch, a stop, then ``other`` (timed from where this one ends, within ``THEN_GAP_RAD`` of its last
        knot): one trajectory for ``robot.follow_joint_trajectory``."""
        if not (self.ok and other.ok) or set(self.start) != set(other.start):
            raise errors.invalid("robot.timing.Trajectory.then", "then joins two timed trajectories of the same arms",
                                 field="other")
        if self.cut_short:
            raise errors.invalid("robot.timing.Trajectory.then", "this stretch was cut short of its end: nothing "
                                 "follows it", field="other")
        gap = max(float(np.max(np.abs(np.asarray(other.start[arm], dtype=float) - self.knots[arm][-1])))
                  for arm in self.start)
        if gap > THEN_GAP_RAD:  # the robot would jump there: the next stretch starts where this one ends
            raise errors.invalid("robot.timing.Trajectory.then", f"the next stretch starts {gap:.4f} rad from where this "
                                 "one ends: retime it from this one's end (its last knot, .end)", field="other",
                                 received=round(gap, 6), constraints={"joint_jump_limit_rad": THEN_GAP_RAD})
        knots = {arm: np.vstack([self.knots[arm], other.knots[arm]]) for arm in self.start}
        slow = None if other.slow_from_tick is None else int(self.ticks) + int(other.slow_from_tick)
        answer = {"status": "timed", "path_joints": {arm: rows.tolist() for arm, rows in knots.items()},
                  "ticks": int(self.ticks) + int(other.ticks),
                  "needed_ticks": int(self.ticks) + int(other.needed_ticks),
                  "fraction_of_move": other.fraction_of_move, "slow_from_tick": slow,
                  "duration_s": round((int(self.ticks) + int(other.ticks)) * __getattr__("NATIVE_ACTION_S"), 6),
                  "fractions": [*self.fractions, *other.fractions], "speed": other.speed, "wrist": other.wrist}
        return Trajectory(answer, self.start, other.end, stops=(*self.stops, int(self.ticks)))


def retime(rows: "dict[str, JointState | np.ndarray]", caps: "Pace | dict[str, float]",
           slow_caps: "Pace | dict[str, float] | None" = None, slow_m: float | None = None, *,
           budget: int | None = None, cut: bool = True, unwind_check: bool = True) -> Trajectory:
    """``rows`` (``{arm: rows}``, the joint path from its first row; two arms one count, timed together) as one joint
    row per native action under ``caps`` (a ``Pace``: ``FAST``, ``NORMAL``, ``CAREFUL`` or your own). ``slow_caps``
    also caps the path's last ``SLOW_APPROACH_M`` (0.02 m, which the timing fixes: ``slow_m`` is None or that).
    ``budget``: the native actions the trajectory may use (None: the whole path; what a trajectory may spend now is
    ``robot.budget().native_actions``, less the settle it asks), ``cut``: past the budget keep the longest first part that fits
    (``cut_short``; else the timing refuses ``paced_motion_budget``), ``unwind_check``: refuse a wrist that turns the
    long way round (``paced_path_wrist_unwind``; a recovery's own unwind turns it off). A refusal is the answer
    (``ok`` False), not an error."""

    found = {}
    if not isinstance(rows, Mapping) or not rows or set(rows) - set(motion.ARMS):
        raise errors.invalid(RETIME, "rows is {arm: rows} for left and/or right", field="rows",
                             received=type(rows).__name__)
    for arm in motion.ARMS:
        if arm in rows:
            item = rows[arm]
            given = item.position if hasattr(item, "position") and hasattr(item, "joint_names") else item
            found[arm] = motion.listed(motion.rows(given, motion.JOINTS, f"rows.{arm}", tool=RETIME))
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
    answer = motion.ask("retime", {
        "rows": found, "caps": Pace.of(caps).caps(), "slow_caps": None if slow_caps is None else Pace.of(slow_caps).caps(),
        "budget": UNBOUNDED if budget is None else budget, "cut": cut, "unwind_check": unwind_check}, function=RETIME)
    return Trajectory(answer, {arm: item[0] for arm, item in found.items()},
                      {arm: item[-1] for arm, item in found.items()})


#: In the order the reference lists them (``reference_primitives.py``).
__all__ = ["retime", "Pace", "Trajectory", "FAST", "NORMAL", "CAREFUL", "FAST_SETTLE", "PACED_SETTLE",
           "SLOW_APPROACH_M", "NATIVE_ACTION_S", "MAX_KNOT_STEP_RAD", "UNBOUNDED"]
