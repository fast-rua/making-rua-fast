"""A planner's path timed for `r.move(qs, joints=names, times=t)`, by ORA's own method.

    from planner import timing
    t = timing.retime({arm: rows}, timing.NORMAL, r=r, planner=P)      # rows: the path from its first row
    if t.ok:
        r.move(t.knots[arm], joints=planner.joints(r, arm), times=t.times)

The timing is `open_timing.time_path` of ORA's typed robot package, bound unchanged in `planner/ora_typed/` (its
docstring is the method: the path on nodes, every cap at once, a forward-backward pass, the jerk check, the wrist
check, the budget). `FAST`, `NORMAL`, `CAREFUL`, `Pace`, `SLOW_APPROACH_M` and `UNBOUNDED` are ORA's too. This
module adds only what ORA reads from its own host, from this station instead:

- the facts (`facts`), as ORA's spec states them for its YAM (ora/agent/code_mode/robot_spec.py,
  ora/contracts/yam_station.py): one row every `planner.settings["interpolation_dt_s"]` (0.02 s, the planner's own
  spacing, ORA's YAM control period); one joint speed ceiling for every joint, here the slowest arm joint's
  `r.description["velocity_limit"]` (ORA's facts hold one number; a path faster than a joint's limit is refused by
  `r.move`); the acceleration ceiling ORA derives for its YAM, that speed over `RAMP_S` (0.25 s); the joint limits,
  the planner's (this station's URDF); no jerk, as neither spec states one (ORA's `UNSTATED_JERK_RAD_S3`);
- the FK of the tool frame, from the planner (`planner.compute_kinematics`, one request a call), where ORA asks the
  episode's planner the same way;
- the answer as `Retimed`: `knots` per arm, one row per tick after the path's first row, and `times`, when each is
  reached (s from the start), which is what `r.move` takes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .curobo_client import JointState
from .ora_typed import open_timing
from .ora_typed.timing import CAREFUL, CAPS, FAST, NORMAL, SLOW_APPROACH_M, UNBOUNDED, Pace


#: ORA's YAM reaches its joint speed ceiling in this long (ora/contracts/yam_station.py TIMING_RAMP_S: its spec's
#: joint_accel_rad_s2 is MAX_JOINT_SPEED_RAD_S / TIMING_RAMP_S); this driver's own joint moves ramp alike (4 x vmax).
RAMP_S = 0.25


def facts(r: Any, planner: Any) -> open_timing.Facts:
    """What the timing reads of the robot, from this station (module docstring)."""
    desc = r.description
    tick = float(planner.settings["interpolation_dt_s"])
    arm_joints = [name for arm in desc["arms"].values() for name in arm["joints"]]
    ceiling = min(float(desc["velocity_limit"][name]) for name in arm_joints)
    limits = np.asarray(planner.kinematics.get_joint_limits().position, dtype=float).T     # (joints, 2)
    return open_timing.Facts(tick, ceiling * tick, limits, open_timing.UNSTATED_JERK_RAD_S3, ceiling / RAMP_S)


def planner_fk(planner: Any):
    """`fk(arm, rows)` for the timing: the tool frame at each row, x, y, z, qx, qy, qz, qw in the base frame (a
    path's lengths and turns are the same in any frame, so either arm's rows go through the one model)."""
    def fk(arm: str, rows: Any) -> np.ndarray:
        state = planner.compute_kinematics(JointState.from_position(np.asarray(rows, dtype=float),
                                                                    joint_names=planner.joint_names))
        return np.asarray(state.tool_poses.get_link_pose(planner.tool_frames[0]).to_xyzw(), dtype=float)
    return fk


@dataclass
class Retimed:
    """The timing's answer: `ok` (timed), `status` (`timed` or `refused`), `reason`, `message` and `constraints` of
    a refusal (`paced_path_wrist_unwind`, `paced_motion_budget`), `knots` ({arm: (ticks, 6)}, one row per tick after
    the path's first row), `times` (each knot's time from the start, s), `ticks`, `needed_ticks` (the whole path's),
    `fraction_of_move` (< 1: cut to the budget), `slow_from_tick`, `duration_s`; `answer` is ORA's answer whole."""

    ok: bool
    status: str
    reason: str | None
    message: str | None
    constraints: dict
    knots: dict | None
    times: np.ndarray | None
    ticks: int | None
    needed_ticks: int | None
    fraction_of_move: float | None
    slow_from_tick: int | None
    duration_s: float | None
    answer: dict = field(repr=False, default_factory=dict)


def retime(rows: Mapping[str, Any], caps: Any = NORMAL, slow_caps: Any = None, *, r: Any, planner: Any,
           budget: int | None = None, cut: bool = True, unwind_check: bool = True, fk: Any = None) -> Retimed:
    """`rows` ({arm: rows}: one arm, or both with one row count, timed together) as one row per tick under `caps` (a
    `Pace`, or its caps as a dict); `slow_caps` also caps the path's last `SLOW_APPROACH_M`; `budget` ticks (None:
    the whole path), past it `cut` keeps the longest first part that fits; `unwind_check` refuses a wrist that turns
    the long way round. Rows are in the planner's joint order (either arm). A refusal is the answer (`ok` False)."""
    paths = {arm: np.atleast_2d(np.asarray(getattr(item, "position", item), dtype=float)) for arm, item in rows.items()}
    answer = open_timing.time_path(paths, Pace.of(caps).caps(), None if slow_caps is None else Pace.of(slow_caps).caps(),
                                   budget=UNBOUNDED if budget is None else int(budget), cut=cut,
                                   unwind_check=unwind_check, fk=fk or planner_fk(planner), facts=facts(r, planner))
    timed = answer["status"] == "timed"
    tick = float(planner.settings["interpolation_dt_s"])
    knots = {arm: np.asarray(values, dtype=float) for arm, values in answer["path_joints"].items()} if timed else None
    return Retimed(timed, answer["status"], answer.get("reason"), answer.get("message"),
                   dict(answer.get("constraints") or {}), knots,
                   tick * np.arange(1, int(answer["ticks"]) + 1) if timed else None, answer.get("ticks"),
                   answer.get("needed_ticks"), answer.get("fraction_of_move"), answer.get("slow_from_tick"),
                   answer.get("duration_s"), answer)


__all__ = ["CAPS", "CAREFUL", "FAST", "NORMAL", "Pace", "RAMP_S", "Retimed", "SLOW_APPROACH_M", "UNBOUNDED", "facts",
           "planner_fk", "retime"]
