"""ORA's `stack_bowls`, copied: the bowls, their seeded start places, the instruction, the end-state check behind ORA's
"6/6" and RoboCurve's level, as ORA has them at `ORA_COMMIT` (ad39f728e). No ORA at run time, no MuJoCo: poses in,
parts out, in ORA's own arithmetic (stdlib `math` and `random`, line for line), so a run here is scored exactly as ORA
scores it. tests/test_stack_bowls.py holds this copy to fixtures ORA itself wrote at that commit
(tests/data/stack_bowls/, scripts/dev/stack_bowls_fixtures.py): the layouts of seeds 0-19 exactly, and ORA's verdict
on every recorded stack_bowls run and on cases at each tolerance's edge.

Copied, cut to what `stack_bowls` uses (ORA paths under ora/environment/):

- backends/yam/scenes/stack_bowls.py: `BOWL`, the three bowls, the region and spacing, the instruction, the task facts;
- backends/yam/scenes/__init__.py: `LENS`, `ARMS_BACK`, `OPEN_GRIPPER_RADIUS_M`, `DROP_M`, `PLACE_DRAWS`,
  `LAYOUT_TRIES`, `PLACING_KEYS`, `in_region`, `_draw`, `_placed` and `build` (no marks and no fixed places:
  `stack_bowls` has neither);
- controllers/yam_station.py: `BASE_IN_WORLD_XYZ_M`;
- backends/yam/scene_look.py: `MATERIALS`' rgba of ceramic white, blue and orange;
- backends/yam/scene_objects.py: `_turned`, `_points`, `outline_points_m`, `bounding_size_m`, `start_quat_xyzw`,
  `half_height_m` and `footprint_radius_m` for an entry without `quat_xyzw` (a vessel's parts are ORA's `_vessel`,
  ported in robotd/robots/yam_station/vessel.py, as is `nesting_step_m`);
- backends/yam/scenes/checks.py: the tolerances, `Thing` (what a round shape uses), `_axes`, `things`, `_part`,
  `_count`, `_mm`, `_named`, `_off`, `_down`, `_stack_bowls`, `_arms` and `check`;
- backends/yam/scenes/rubrics.py: `STACK_BOWLS`, `_stacked`, `_overlapping` and `stack_bowls` (here `rubric`).
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from robotd.robots.yam_station.vessel import nesting_step_m, vessel_parts

ORA_COMMIT = "ad39f728e9a115f4816f291d2416a262864e770a"
FILES = ("ora/environment/backends/yam/scenes/stack_bowls.py", "ora/environment/backends/yam/scenes/__init__.py",
         "ora/environment/backends/yam/scenes/checks.py", "ora/environment/backends/yam/scenes/rubrics.py",
         "ora/environment/backends/yam/scene_objects.py", "ora/environment/backends/yam/scene_look.py",
         "ora/environment/controllers/yam_station.py")
NAME = "stack_bowls"

# ------------------------------------------------------------------------------- scenes/__init__.py, stack_bowls.py
ARMS_BACK = " When it is done, bring both arms back to where they started."
OPEN_GRIPPER_RADIUS_M = 0.07
LENS = {"x_m": [0.18, 0.40], "y_m": [-0.16, 0.16], "reach_m": 0.48}
PLACING_KEYS = ("on", "region", "offset_m", "at_m")
PLACE_DRAWS = 200
LAYOUT_TRIES = 200
DROP_M = 0.002
# 8 cm across the rim, so the jaws (9.4 cm open) hold a bowl across it; 3.6 cm high on a 1 cm floor, which is how
# much higher a bowl stands in the bowl below (``nesting_step_m``).
BOWL = {"shape": "bowl", "rim_radius_m": 0.040, "base_radius_m": 0.022, "height_m": 0.036, "wall_m": 0.0025,
        "floor_m": 0.010, "mass_kg": 0.06}
OBJECTS = [{"name": f"{colour}_bowl", **BOWL, "material": f"ceramic_{colour}"}
           for colour in ("white", "blue", "orange")]
REGION, GAP_M, CLEAR_M, YAW_DEG = LENS, 0.02, OPEN_GRIPPER_RADIUS_M, [0.0, 0.0]
INSTRUCTION = ("Stack the three bowls into one pile: each bowl upright inside the one below and centred on it, the "
               "lowest flat on the table." + ARMS_BACK)
TASK = {"contract": "stack_bowls", "bowls": ["white_bowl", "blue_bowl", "orange_bowl"], "arms_back": True}
# controllers/yam_station.py
BASE_IN_WORLD_XYZ_M = {"left": (0.0, 0.305, 0.0), "right": (0.0, -0.305, 0.0)}
# scene_look.py: MATERIALS[f"ceramic_{colour}"]["rgba"], [*COLOURS[colour], 1.0]
RGBA = {"ceramic_white": [0.92, 0.92, 0.90, 1.0], "ceramic_blue": [0.12, 0.33, 0.78, 1.0],
        "ceramic_orange": [0.93, 0.47, 0.08, 1.0]}


def in_region(region: Mapping[str, Any], x: float, y: float) -> bool:
    """Whether ``(x, y)`` is inside the region's rectangle and within its ``reach_m`` of both arms' bases, or of either
    with ``arms: "either"``."""
    (x0, x1), (y0, y1) = region["x_m"], region["y_m"]
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return False
    near = [math.hypot(x - base[0], y - base[1]) <= float(region["reach_m"]) for base in BASE_IN_WORLD_XYZ_M.values()]
    return any(near) if region.get("arms") == "either" else all(near)


def _draw(region: Mapping[str, Any], rng: random.Random) -> tuple[float, float]:
    (x0, x1), (y0, y1) = region["x_m"], region["y_m"]
    return x0 + (x1 - x0) * rng.random(), y0 + (y1 - y0) * rng.random()


def _placed(item: Mapping[str, Any], x: float, y: float, z: float, yaw: float | None = None) -> dict[str, Any]:
    out = {key: value for key, value in item.items() if key not in PLACING_KEYS}
    out["position_m"] = [round(x, 4), round(y, 4), round(z, 4)]
    if yaw is not None:
        out["yaw_deg"] = round(yaw, 1)
    return out


def build(seed: int = 0, top_z_m: float = 0.0) -> list[dict[str, Any]]:
    """The bowls laid out with ``seed`` on a table whose top is at ``top_z_m`` (ORA's ``build("stack_bowls", seed=,
    world=)["objects"]``). The same seed gives the same places on every machine: only ``random.Random(seed).random()``,
    whose sequence Python fixes."""
    gap, clear = float(GAP_M), float(CLEAR_M)
    yaw0, yaw1 = YAW_DEG
    top = float(top_z_m)
    rng = random.Random(int(seed))
    for _ in range(LAYOUT_TRIES):
        placed: list[tuple[float, float, float]] = []            # x, y, the outline's radius
        objects = []
        for item in OBJECTS:
            radius = footprint_radius_m(item)
            low, high = item.get("yaw_deg", (yaw0, yaw1))
            for _ in range(PLACE_DRAWS):
                x, y = _draw(REGION, rng)
                if in_region(REGION, x, y) and all(
                        math.hypot(x - px, y - py) >= max(radius + pr + gap, max(radius, pr) + clear)
                        for px, py, pr in placed):
                    break
            else:
                break                                             # no free place: the whole layout again
            placed.append((x, y, radius))
            objects.append(_placed(item, x, y, top + half_height_m(item) + DROP_M, low + (high - low) * rng.random()))
        else:
            return objects
    raise ValueError(f"scene '{NAME}' found no layout for seed {seed}: its region is too small for its objects")


# ------------------------------------------------------------------------------------------------ scene_objects.py
def _turned(quat: Sequence[float], point: Sequence[float]) -> tuple[float, float, float]:
    w, x, y, z = quat
    px, py, pz = point
    return ((1 - 2 * (y * y + z * z)) * px + 2 * (x * y - w * z) * py + 2 * (x * z + w * y) * pz,
            2 * (x * y + w * z) * px + (1 - 2 * (x * x + z * z)) * py + 2 * (y * z - w * x) * pz,
            2 * (x * z - w * y) * px + 2 * (y * z + w * x) * py + (1 - 2 * (x * x + y * y)) * pz)


def _points(part: Any) -> list[tuple[float, float, float]]:
    """Points whose upright box is the part's, in the object's frame: a mesh's own, an upright cylinder's corners, a
    capsule's two ends each with its radius along every axis."""

    def placed(point: Sequence[float]) -> tuple[float, float, float]:
        x, y, z = _turned(part.quat, point)
        return (x + part.pos[0], y + part.pos[1], z + part.pos[2])

    if part.mesh is not None:
        return [placed(point) for point in part.mesh.vertices]
    if part.kind == "capsule":
        radius, ends = part.size[0], [placed((0.0, 0.0, sign * part.size[1])) for sign in (-1, 1)]
        return [tuple(v + sign * radius * (axis == i) for i, v in enumerate(end))
                for end in ends for axis in range(3) for sign in (-1, 1)]
    if part.kind in ("box", "ellipsoid"):
        half = part.size
    else:                                       # a sphere's or an upright cylinder's
        half = (part.size[0], part.size[0], part.size[1] if part.kind == "cylinder" else part.size[0])
    return [placed((sx * half[0], sy * half[1], sz * half[2])) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]


def _parts(item: Mapping[str, Any]) -> list:
    if item.get("shape") not in ("bowl", "cup", "plate") or item.get("quat_xyzw") is not None:
        raise ValueError(f"object '{item.get('name')}': this copy knows only an upright vessel (stack_bowls' bowls)")
    return vessel_parts(item)


def outline_points_m(item: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    return [point for part in _parts(item) for point in _points(part)]


def bounding_size_m(item: Mapping[str, Any]) -> list[float]:
    """The edge lengths of the box around the object in its own frame."""
    points = outline_points_m(item)
    return [max(point[axis] for point in points) - min(point[axis] for point in points) for axis in range(3)]


def start_quat_xyzw(item: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """The turn the entry starts in, ``(x, y, z, w)``: its ``quat_xyzw`` (none: as built), then its ``yaw_deg`` about
    the vertical."""
    given = item.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0))
    if (not isinstance(given, Sequence) or isinstance(given, str) or len(given) != 4
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in given)
            or math.hypot(*given) < 1e-6):
        raise ValueError(f"object '{item.get('name')}': quat_xyzw must be four numbers (x, y, z, w) of a turn, "
                         f"not {given!r}")
    norm = math.hypot(*given)
    x, y, z, w = (float(v) / norm for v in given)
    half = math.radians(float(item.get("yaw_deg", 0.0))) / 2
    s, c = math.sin(half), math.cos(half)
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


def half_height_m(item: Mapping[str, Any]) -> float:
    """How far the object's middle is above what it stands on."""
    return bounding_size_m(item)[2] / 2


def footprint_radius_m(item: Mapping[str, Any]) -> float:
    """The radius of the circle about the object's middle that holds its outline on the table, whatever its turn
    about the vertical."""
    out = 0.0
    for part in _parts(item):
        if part.kind in ("cylinder", "sphere"):
            out = max(out, math.hypot(part.pos[0], part.pos[1]) + part.size[0])
        elif part.kind == "capsule":
            ends = (_turned(part.quat, (0.0, 0.0, sign * part.size[1])) for sign in (-1, 1))
            out = max(out, max(math.hypot(x + part.pos[0], y + part.pos[1]) for x, y, _ in ends) + part.size[0])
        else:
            out = max(out, max(math.hypot(x, y) for x, y, _ in _points(part)))
    return out


# --------------------------------------------------------------------------------------------------- scenes/checks.py
UPRIGHT = math.cos(math.radians(10.0))       # upright, or upside down as built: within 10 degrees
LEVEL = math.cos(math.radians(3.0))          # flat and level: within 3 degrees
CENTRED_M = 0.010                            # centred on, or where it started
RESTS_M = 0.005                              # one's bottom at another's top, at a floor or at the table
ARMS_BACK_RAD = 0.1                          # an arm back: every joint within this (the start-up check's "at rest")
ROUND = ("cylinder", "bowl", "cup", "plate", "ring", "peg", "bottle")


@dataclass(frozen=True)
class Thing:
    """A bowl as the truth has it now (ORA's ``Thing``, what a round shape uses)."""

    name: str
    item: Mapping[str, Any]                           # its entry
    at: tuple[float, float, float]                    # its middle, the station's world
    axes: tuple[tuple[float, float, float], ...]      # its own x, y and z axes in the world
    size: tuple[float, float, float]                  # the box around it, in its own frame

    @property
    def up(self) -> float:
        """How upright it stands as it was built (1: exactly, 0: on its side, -1: turned over)."""
        return self.axes[2][2]

    @property
    def _reach(self) -> float:
        """How far below and above its middle it reaches as it lies: the cylinder around a round shape."""
        if self.item.get("shape", "box") not in ROUND:
            raise ValueError(f"'{self.name}': this copy reads only round shapes")
        return abs(self.up) * self.size[2] / 2 + math.sqrt(max(0.0, 1.0 - self.up ** 2)) * self.size[0] / 2

    @property
    def lowest(self) -> float:
        """The height of its lowest point, however it lies."""
        return self.at[2] - self._reach

    @property
    def highest(self) -> float:
        return self.at[2] + self._reach

    @property
    def lean_deg(self) -> float:
        return math.degrees(math.acos(max(-1.0, min(1.0, self.up))))


def _axes(quat: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return ((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
            (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
            (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))


def things(poses: Mapping[str, Sequence[float]]) -> dict[str, Thing]:
    """Every bowl by name where ``poses`` has it (``[x, y, z, qx, qy, qz, qw]``). ``ValueError`` when one is missing."""
    out = {}
    for item in OBJECTS:
        if item["name"] not in poses:
            raise ValueError(f"no pose for '{item['name']}': it is not this scene's state")
        pose = poses[item["name"]]
        out[item["name"]] = Thing(item["name"], item, tuple(float(v) for v in pose[:3]), _axes(pose[3:]),
                                  tuple(bounding_size_m(item)))
    return out


def _part(key: str, part: str, held: bool | None, detail: str = "", value: float | None = None,
          unit: str | None = None, values: Mapping[str, float] | None = None) -> dict[str, Any]:
    """One part of the task: its ``id``, whether it ``held`` (None: not measured), the number it was judged by
    (``value`` in ``unit``), for a part judged by more than one measure each of them by name (``values``), and the
    ``detail`` in words."""
    return {"id": key, "part": part, "held": held, "value": None if value is None else round(float(value), 4),
            "unit": unit, "values": None if values is None else {k: round(float(v), 4) for k, v in values.items()},
            "detail": detail}


def _count(key: str, part: str, failing: Sequence[Thing], label: str,
           values: Mapping[str, float] | None = None) -> dict[str, Any]:
    """A part that holds when none of its things fails it."""
    return _part(key, part, not failing, _named(label, failing), len(failing), "count", values)


def _mm(metres: float) -> str:
    return f"{1000 * metres:.0f} mm"


def _named(label: str, some: Sequence[Thing]) -> str:
    return f"{label}: {', '.join(thing.name for thing in some)}" if some else ""


def _off(a: Thing, b: Thing) -> float:
    """How far apart two middles are, measured level."""
    return math.dist(a.at[:2], b.at[:2])


def _down(thing: Thing, table: float) -> bool:
    return abs(thing.lowest - table) <= RESTS_M


def _stack_bowls(task: Mapping[str, Any], th: Mapping[str, Thing], table: float) -> list[dict[str, Any]]:
    bowls = sorted((th[name] for name in task["bowls"]), key=lambda bowl: bowl.at[2])
    pairs = list(zip(bowls, bowls[1:]))                              # a bowl and the next higher
    step = nesting_step_m(bowls[0].item)                             # how much higher a bowl sits in one of its size
    off, rise = max(pairs, key=lambda p: _off(*p)), max(pairs, key=lambda p: abs(p[1].at[2] - p[0].at[2] - step))
    tipped = [bowl for bowl in bowls if bowl.up < UPRIGHT]
    apart = [b for a, b in pairs if not (_off(a, b) < a.item["rim_radius_m"] and b.at[2] > a.at[2] + 0.002)]
    return [_part("one_stack", "one stack of all the bowls", not apart, _named("lowest first", bowls), len(apart),
                  "count"),
            _part("centred", f"each centred over the one below (within {_mm(CENTRED_M)})", _off(*off) <= CENTRED_M,
                  f"{off[1].name} is {_mm(_off(*off))} off {off[0].name}", 1000 * _off(*off), "mm"),
            _part("rise", f"each sitting in the one below, {_mm(step)} higher (within {_mm(RESTS_M)})",
                  abs(rise[1].at[2] - rise[0].at[2] - step) <= RESTS_M,
                  f"{rise[1].name} is {_mm(rise[1].at[2] - rise[0].at[2])} above {rise[0].name}",
                  1000 * abs(rise[1].at[2] - rise[0].at[2] - step), "mm"),
            _count("upright", "every bowl upright (within 10 degrees)", tipped, "not upright"),
            _part("base_flat", "the lowest bowl flat on the table (level within 3 degrees)",
                  bowls[0].up >= LEVEL and _down(bowls[0], table),
                  f"{bowls[0].name} leans {bowls[0].lean_deg:.0f} degrees, its base {_mm(bowls[0].lowest - table)} "
                  "over the table", bowls[0].lean_deg, "deg",
                  {"lean_deg": bowls[0].lean_deg, "base_mm": 1000 * (bowls[0].lowest - table)})]


def _arms(arms: Mapping[str, Mapping[str, Sequence[float]]] | None,
          rest_q: Mapping[str, Sequence[float]] | None = None) -> dict[str, Any]:
    """Both arms back where they started, from the run's readings (``{arm: {"start": q, "end": q}}``; ``{}`` when no
    action ran, None: not measured). An arm is back when every joint is within ``ARMS_BACK_RAD`` of where it started
    or of the station's rest (``rest_q``; this station's rest is each arm's start, read with no zero error)."""
    part = "both arms back where they started"
    if arms is None:
        return _part("arms_back", part, None, "not measured without the run's readings (--run): physics.json has the "
                     "arms where the worker's close left them, driven home and let go")
    if not arms:
        return _part("arms_back", part, True, "no action ran: the arms never moved", 0.0, "rad",
                     {"from_start": 0.0, "from_rest": 0.0})
    rest_q = {arm: q["start"] for arm, q in arms.items()} if rest_q is None else rest_q
    away = {}
    for arm, q in arms.items():
        rest = [angle - error for angle, error in zip(rest_q[arm], [0.0] * 6)]
        away[arm] = (max(abs(a - b) for a, b in zip(q["end"], q["start"])),
                     max(abs(a - b) for a, b in zip(q["end"], rest)))
    said = [f"the {arm} arm ends {start:.2f} rad from where it started and {rest:.2f} from rest"
            for arm, (start, rest) in away.items()]
    return _part("arms_back", part, all(min(pair) <= ARMS_BACK_RAD for pair in away.values()), "; ".join(said),
                 max(min(pair) for pair in away.values()), "rad",
                 {"from_start": max(pair[0] for pair in away.values()),
                  "from_rest": max(pair[1] for pair in away.values())})


def check(poses: Mapping[str, Sequence[float]], table_top_z: float,
          arms: Mapping[str, Mapping[str, Sequence[float]]] | None) -> dict[str, Any]:
    """ORA's report of the bowls at ``poses`` on a table whose top is at ``table_top_z``, with the arms' part from
    ``arms`` (``_arms``): the ``parts`` in the contract's order (``one_stack``, ``centred``, ``rise``, ``upright``,
    ``base_flat``, ``arms_back``), ``all_held`` (every measured part held), ``held`` and ``measured``, and the
    ``rubric`` (RoboCurve's level, ``rubric``)."""
    th, table = things(poses), float(table_top_z)
    parts = _stack_bowls(TASK, th, table)
    if TASK.get("arms_back"):
        parts.append(_arms(arms))
    measured = [part["held"] for part in parts if part["held"] is not None]
    return {"parts": parts, "all_held": all(measured), "held": sum(measured), "measured": len(measured),
            "rubric": rubric(TASK, th, table)}


# -------------------------------------------------------------------------------------------------- scenes/rubrics.py
STACK_BOWLS = {1.0: "Three bowls stacked at trial end.",
               0.75: "Three bowls overlapping in one connected arrangement at trial end.",
               0.5: "Two bowls stacked at trial end.", 0.25: "Two bowls overlapping at trial end.",
               0.0: "No qualifying overlap or stack at trial end."}


def _stacked(lower: Thing, upper: Thing, step: float) -> bool:
    return (upper.up >= UPRIGHT and lower.up >= UPRIGHT and _off(upper, lower) <= CENTRED_M
            and abs(upper.at[2] - lower.at[2] - step) <= RESTS_M)


def _overlapping(a: Thing, b: Thing, table: float) -> bool:
    lower, upper = sorted((a, b), key=lambda bowl: bowl.at[2])
    crossing = _off(a, b) < float(a.item["rim_radius_m"]) + float(b.item["rim_radius_m"]) - RESTS_M
    alone = upper.up >= UPRIGHT and _down(upper, table)
    return crossing and not alone and upper.lowest <= lower.highest + RESTS_M


def rubric(task: Mapping[str, Any], th: Mapping[str, Thing], table: float) -> dict[str, Any]:
    """RoboCurve's Stack Bowls level (robodojo-rc ``stack_bowls``, e37caa41aa28) read off the poses: ``level``, its
    ``condition`` in the rubric's words, ``detail`` and ``values``."""
    bowls = sorted((th[name] for name in task["bowls"]), key=lambda bowl: bowl.at[2])
    step = nesting_step_m(bowls[0].item)
    stacked = [(a, b) for a, b in itertools.combinations(bowls, 2) if _stacked(a, b, step)]
    linked = [(a, b) for a, b in itertools.combinations(bowls, 2) if (a, b) in stacked or _overlapping(a, b, table)]
    three = len(bowls) == 3 and _stacked(bowls[0], bowls[1], step) and _stacked(bowls[1], bowls[2], step)
    level = 1.0 if three else 0.75 if len(linked) >= 2 else 0.5 if stacked else 0.25 if linked else 0.0
    said = [f"{b.name} {'in' if (a, b) in stacked else 'on'} {a.name}" for a, b in linked]
    return {"level": level, "condition": STACK_BOWLS[level], "detail": "; ".join(said),
            "values": {"stacked_pairs": float(len(stacked)), "overlapping_pairs": float(len(linked) - len(stacked))}}
