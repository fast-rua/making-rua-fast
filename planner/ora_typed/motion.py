"""The wire of the motion primitives (``policy.code_mode.primitives``): one ``motion`` op per primitive call.

A primitive (``curobo``'s transport, ``checks``, ``timing``, ``world``, the control actions) sends ``{"op": "motion",
"name", "arguments"}`` and the policy session answers it (``agent/pi/code_mode_primitives.py``): ``curobo``'s
``engine`` and ``engine_ready`` with the episode's planner worker's own answer, every other with one call of the toolkit
lib a motion tool checks or times with, over the episode's data interface (``code_mode/primitives.py``). On the wire
every value but the planner's is in the lib's terms: radians, metres, the episode's world frame, quaternions ``x, y,
z, w`` and joint rows of the robot's joints (``fact``). A refused primitive raises its typed ``ToolRefused``; where the contract serves no
primitives the session refuses every one (``op_unavailable``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import errors, wire

OP = "motion"
def fact(name: str) -> Any:
    """The robot's fact ``name`` as ``robot.spec()`` states it (``/ora/robot/spec.json``; refused where no spec is
    mounted: the motion primitives are not served), refused by the fact's name where the spec states none. The
    planner robots alone have a rule where unstated, so a spec that predates them (the X5's, which keeps its bytes)
    needs neither: ``planner_robot`` is the planner named after the embodiment, ``dual_planner_robot`` its ``_dual``
    where the robot has two arms, else none [environment/planners/curobo_v2/robots.py DUAL_ROBOTS]."""

    from . import interface  # it imports this module

    stated = interface.spec()
    if name in stated:
        return stated[name]
    if name == "planner_robot":
        return stated.embodiment
    if name == "dual_planner_robot":
        return f"{fact('planner_robot')}_dual" if len(stated.arms) == 2 else None
    raise errors.invalid("robot.spec", f"the robot's spec ({stated.embodiment}) states no {name}", field=name)


def __getattr__(name: str) -> Any:
    """``ARMS``, ``JOINT_NAMES`` (one arm's joints, a joint row's order) and ``JOINTS`` (their count): the robot's."""

    if name in ("ARMS", "JOINT_NAMES", "JOINTS"):
        found = tuple(fact("arms" if name == "ARMS" else "joint_names"))
        return len(found) if name == "JOINTS" else found
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: Where a refusal says a primitive's arguments are checked (``errors``' fix names the function in full).
TOOL = "robot.curobo"


def ask(name: str, arguments: Mapping[str, Any], *, function: str | None = None) -> dict[str, Any]:
    """The host's answer to one primitive (its ``result``); raises the typed refusal of a refused one, named by the
    ``function`` the script called (``robot.curobo.MotionPlanner.plan_pose``)."""

    answer = wire.exchange({"op": OP, "name": str(name), "arguments": dict(arguments)})
    if not answer.get("ok"):
        raise errors.refused(function or f"robot.{name}", answer)
    result = answer.get("result")
    return dict(result) if isinstance(result, Mapping) else {}


def arms(value: Any, what: str = "arm", *, tool: str = TOOL) -> tuple[str, ...]:
    """One arm (``"left"``) or both (``("left", "right")``, any order, or ``"both"``), in ``ARMS`` order."""

    known = __getattr__("ARMS")
    listed = list(known) if value == "both" else [value] if isinstance(value, str) else list(value or ())
    if not listed or any(item not in known for item in listed) or len(set(listed)) != len(listed):
        both = f", or both as {known!r}" if len(known) == 2 else ""
        raise errors.invalid(tool, f"{what} is one of {', '.join(known)}{both}, not {value!r}",
                             field=what, received=repr(value)[:80], constraints={"allowed": list(known)})
    return tuple(arm for arm in known if arm in listed)


def per_arm(value: Any, names: tuple[str, ...], what: str, *, tool: str = TOOL) -> dict[str, Any]:
    """``value`` per arm of ``names``: a ``{arm: ...}`` dict naming exactly those arms, or, for one arm, the value."""

    if isinstance(value, Mapping) and set(value) <= set(__getattr__("ARMS")) and value:
        if set(value) != set(names):
            raise errors.invalid(tool, f"{what} names {', '.join(sorted(value))}, and this call is for "
                                     f"{', '.join(names)}: give one entry per arm", field=what,
                                 received=sorted(value), constraints={"allowed": list(names)})
        return {arm: value[arm] for arm in names}
    if len(names) != 1:
        raise errors.invalid(tool, f"{what} of two arms is a dict {{'left': ..., 'right': ...}}", field=what,
                             received=type(value).__name__)
    return {names[0]: value}


def rows(value: Any, width: int, what: str, *, maximum: int | None = None, tool: str = TOOL) -> np.ndarray:
    """``value`` as a 2-D float array of ``width`` columns (one row alone is one row), every number finite."""

    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise errors.invalid(tool, f"{what} is rows of {width} numbers", field=what,
                             received=type(value).__name__) from None
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != width or not len(array):
        raise errors.invalid(tool, f"{what} is rows of {width} numbers, not shape {tuple(array.shape)}", field=what,
                             received=list(array.shape))
    if not np.isfinite(array).all():
        raise errors.invalid(tool, f"{what} holds a number that is not finite", field=what)
    if maximum is not None and len(array) > maximum:
        raise errors.invalid(tool, f"{what} holds {len(array)} rows, at most {maximum}", field=what,
                             received=len(array), constraints={"maximum": maximum})
    return array


def number(value: Any, what: str, *, positive: bool = False, tool: str = TOOL) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)) or not math.isfinite(
            float(value)) or (positive and float(value) <= 0):
        raise errors.invalid(tool, f"{what} is a {'positive ' if positive else ''}finite number, not {value!r}",
                             field=what, received=repr(value)[:60])
    return float(value)


def listed(array: Any) -> list[Any]:
    """A NumPy array (or rows) as JSON lists of floats."""

    return np.asarray(array, dtype=float).tolist()


def world_arguments(world: Any, held: Any, names: tuple[str, ...], *, tool: str = TOOL) -> dict[str, Any]:
    """The ``world`` a primitive's request carries: the edit (``robot.world.WorldEdit``, ``world.edit(...)``) and the
    held object per arm (``held``: None, the planner's own rule; ``"none"``; ``"world"``; or spheres ``[x, y, z,
    radius]`` in the arm's tool frame), each only where given; None for the default world."""

    if world is not None and not callable(getattr(world, "wire", None)):
        raise errors.invalid(tool, "world is a robot.world edit (robot.world.edit(...), robot.world.without_objects(arm)) "
                                 f"or None, not {type(world).__name__}", field="world",
                             received=type(world).__name__)
    sent = dict(world.wire()) if world is not None else {"world_edit": None, "held_object": {}}
    if held is not None:
        given = per_arm(held, names, "held", tool=tool) if isinstance(held, Mapping) else {arm: held for arm in names}
        sent["held_object"] = {**sent.get("held_object", {}), **{arm: held_object(item, f"held.{arm}", tool=tool)
                                                                   for arm, item in given.items()}}
    if sent.get("world_edit") is None and not sent.get("held_object"):
        return {}
    return {"world": sent}


def held_object(value: Any, what: str, *, tool: str = TOOL) -> dict[str, Any]:
    if value in ("none", "world"):
        return {"source": value}
    spheres = rows(value, 4, what, maximum=64, tool=tool)
    if (spheres[:, 3] <= 0).any():
        raise errors.invalid(tool, f"{what}: a held sphere's radius is positive", field=what)
    return {"source": "spheres", "spheres_tool_frame": listed(spheres)}


__all__ = ["ARMS", "JOINTS", "JOINT_NAMES", "OP", "TOOL", "arms", "fact", "ask", "held_object", "listed", "number", "per_arm", "rows",
           "world_arguments"]
