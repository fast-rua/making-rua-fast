"""ORA's vessel builder (a bowl, a cup or a plate), ported so the station's bowls collide, nest and slide as in ORA's
YAM physics cell (docs/ORA-SOURCES.md, "The vessel port").

Ported from ORA `ad39f728e` (`ora/environment/backends/yam/scene_objects.py`): `_vessel`, `_lathe`, `_turned_volume`,
`_capsule_ring` and `nesting_step_m`, with their constants. A vessel is a lathed shape:

- it is seen as one smooth mesh (`SECTORS_SEEN` steps about its axis) that collides with nothing;
- it collides as convex pieces hidden in geom group 3, like the finger pads: a floor disc, and `WALL_WEDGES` wedges of
  its wall about the axis, one mesh turned once per wedge;
- the wedges end a millimetre above the base (`WALL_ABOVE_BASE_M`), so a vessel stands on its disc alone;
- a wedge touches everything but another vessel's wedge (`WALL_CONTYPE`, `WALL_CONAFFINITY`), so one vessel in another
  rests floor on floor, held in place by its disc against the other's wall. Two vessels of one size nest when the
  floor is thick enough for the wall to clear (`nesting_step_m`);
- its parts slide at `VESSEL_FRICTION`, half the objects' friction. MuJoCo takes the greater of two geoms', so only
  vessel on vessel slides more: a bowl let go a centimetre off another's middle slides down into it.

Upside down (`upside_down`), the wedges end a millimetre short of the rim instead and the vessel stands on
`RIM_CAPSULES` capsules round its rim.

One change from ORA: the walls' contact type is bit 8, not 2 (docs/ORA-SOURCES.md, "Collision bits"). In ORA bit 2 is one
that nothing takes; here bit 2 is the cloth's (the cloth, the cloth pads, the gripper housing boxes), and every object
geom offers it to the cloth, so walls on bit 2 would touch each other and the cloth pads. Bit 8 is one nothing here
takes. Pure: no MuJoCo at import.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

SECTORS_SEEN = 48
WALL_WEDGES = 20
RIM_CAPSULES = 8
# A wall's wedges start this far above the vessel's base, so only its floor disc stands on the table.
WALL_ABOVE_BASE_M = 0.001
# A wall wedge's contact bits: it meets what has bit 1 (every rigid geom of the station) and offers bit 8, which
# nothing takes, so two walls never meet. (ORA: 2, 1; see the module docstring.)
WALL_CONTYPE, WALL_CONAFFINITY = 8, 1
# The sliding friction of a vessel's parts, half the objects'. (ORA: at 0.4 a nested cup once left through a wall.)
VESSEL_FRICTION = 0.5
# Geom group of a part that only collides: no camera draws it (MuJoCo's renderer shows groups 0 to 2).
HIDDEN_GROUP = 3
VESSELS = ("bowl", "cup", "plate")


@dataclass(frozen=True)
class Mesh:
    """Points in the object's frame and, for a mesh that is seen, its triangles (counter-clockwise from outside);
    without triangles the mesh is the convex hull of its points."""
    vertices: tuple
    faces: tuple = ()


@dataclass(frozen=True)
class VesselPart:
    """One geom of a vessel in its frame (its origin the middle of the box around it): ORA's `scene_objects.Part`."""
    kind: str                                   # "cylinder", "capsule" or "mesh"
    size: tuple = ()
    pos: tuple = (0.0, 0.0, 0.0)
    seen: bool = True                           # the cameras draw it
    collides: bool = True                       # it takes part in contact
    mass_share: float = 1.0
    mesh: Mesh | None = None
    quat: tuple = (1.0, 0.0, 0.0, 0.0)
    wall: bool = False                          # a wall wedge: it never meets another vessel's wall
    friction: float | None = None               # its own sliding friction (the objects' when None)


def _length(item: Mapping[str, Any], key: str) -> float:
    value = item.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not value > 0:
        raise ValueError(f"object '{item.get('name')}': {key} must be a length in metres, not {value!r}")
    return float(value)


def _lathe(section: Sequence[tuple], sectors: int) -> Mesh:
    """A closed section (`(radius, z)` points, counter-clockwise with the axis on its left) turned about the vertical:
    a watertight mesh. A point on the axis is one vertex."""
    vertices, rows = [], []
    for radius, z in section:
        start = len(vertices)
        if radius <= 0.0:
            vertices.append((0.0, 0.0, z))
            rows.append([start] * sectors)
        else:
            vertices.extend((radius * math.cos(2 * math.pi * k / sectors),
                             radius * math.sin(2 * math.pi * k / sectors), z) for k in range(sectors))
            rows.append(list(range(start, start + sectors)))
    faces = []
    for index, low in enumerate(rows):
        high = rows[(index + 1) % len(rows)]
        for k in range(sectors):
            after = (k + 1) % sectors
            if low[k] != low[after]:
                faces.append((low[k], low[after], high[after]))
            if high[k] != high[after]:
                faces.append((low[k], high[after], high[k]))
    return Mesh(tuple(vertices), tuple(faces))


def _turned_volume(section: Sequence[tuple]) -> float:
    """The volume a closed section sweeps about the vertical (Pappus: its area times its centroid's way round)."""
    volume = 0.0
    for (r0, z0), (r1, z1) in zip(section, [*section[1:], section[0]]):
        volume += (r0 * z1 - r1 * z0) * (r0 + r1)
    return abs(volume) * math.pi / 3


def _capsule_ring(middle: float, tube: float, count: int) -> list:
    """`count` hidden capsules of radius `tube` end to end round the level circle of radius `middle`."""
    half = math.pi / count
    at = 2 * middle / (1 + 1 / math.cos(half))                  # the capsules' middles, inside the middle circle
    ring = []
    for k in range(count):
        turn = 2 * half * k                                     # the capsule's axis (its z) laid along the tangent
        ring.append(VesselPart("capsule", (tube, at * math.tan(half), 0.0),
                               pos=(at * math.cos(turn), at * math.sin(turn), 0.0),
                               quat=(math.sqrt(0.5), math.sqrt(0.5) * math.cos(turn), math.sqrt(0.5) * math.sin(turn),
                                     0.0),
                               seen=False, mass_share=1.0 / count))
    return ring


def vessel_parts(item: Mapping[str, Any]) -> list:
    """A bowl, a cup or a plate (an entry of ORA's object schema: `rim_radius_m`, `base_radius_m` (both outer),
    `height_m`, `wall_m`, optional `floor_m` (else the wall's) and `upside_down`): a floor and a wall that widens
    evenly from the base to the rim. Upside down: the same turned over, its wall's wedges a millimetre short of the rim
    it now stands on, which is a ring of capsules as thick as the wall."""
    rim, base, height, wall = (_length(item, key) for key in ("rim_radius_m", "base_radius_m", "height_m", "wall_m"))
    floor = _length(item, "floor_m") if item.get("floor_m") is not None else wall
    if not (wall < base <= rim and floor + WALL_ABOVE_BASE_M < height):
        raise ValueError(f"object '{item.get('name')}': a {item.get('shape')} needs wall_m < base_radius_m <= "
                         "rim_radius_m and a floor lower than its height_m")
    over = bool(item.get("upside_down"))
    low, top, lean = -height / 2, height / 2, (rim - base) / height
    seen = [(0.0, low), (base, low), (rim, top), (rim - wall, top), (base - wall + lean * floor, low + floor),
            (0.0, low + floor)]
    start, end = (0.0, WALL_ABOVE_BASE_M) if over else (WALL_ABOVE_BASE_M, 0.0)   # short of the end it stands on
    section = [(base + lean * start - wall, low + start), (base + lean * start, low + start),
               (rim - lean * end, top - end), (rim - lean * end - wall, top - end)]
    disc, around = math.pi * base * base * floor, _turned_volume(section)
    feet = []
    if over:                                    # the section is turned over about the level through its middle
        seen, section = [(radius, -z) for radius, z in reversed(seen)], [(radius, -z) for radius, z in section]
        feet = [VesselPart(part.kind, part.size, pos=(*part.pos[:2], low + wall / 2), quat=part.quat, seen=False,
                           mass_share=0.0, friction=VESSEL_FRICTION)
                for part in _capsule_ring(rim - wall / 2, wall / 2, RIM_CAPSULES)]
    half = math.pi / WALL_WEDGES
    wedge = Mesh(tuple((radius * math.cos(side * half), radius * math.sin(side * half), z)
                       for side in (-1, 1) for radius, z in section))
    return [VesselPart("mesh", mesh=_lathe(seen, SECTORS_SEEN), collides=False, mass_share=0.0),
            VesselPart("cylinder", (base, floor / 2, 0.0),
                       pos=(0.0, 0.0, (top - floor / 2) if over else (low + floor / 2)),
                       seen=False, mass_share=disc / (disc + around), friction=VESSEL_FRICTION),
            *(VesselPart("mesh", mesh=wedge, quat=(math.cos(half * k), 0.0, 0.0, math.sin(half * k)), seen=False,
                         wall=True, mass_share=around / (disc + around) / WALL_WEDGES, friction=VESSEL_FRICTION)
              for k in range(WALL_WEDGES)),
            *feet]


def nesting_step_m(item: Mapping[str, Any]) -> float | None:
    """How much higher a vessel stands in another of its own size than that one: its floor's thickness, when the wall
    then clears the other's wall; None when it does not (the two would rest wall on wall)."""
    rim, base, height, wall = (float(item[key]) for key in ("rim_radius_m", "base_radius_m", "height_m", "wall_m"))
    floor = float(item.get("floor_m", wall))
    return floor if (rim - base) / height * floor > wall else None


def vessel(name: str, item: Mapping[str, Any], pos, quat=(1.0, 0.0, 0.0, 0.0), rgba=(0.85, 0.15, 0.1, 1.0),
           mass_kg: float | None = None, friction=(1.0, 0.01, 0.001)):
    """The vessel `item` as a free scene object (`scene.Obj`) at pos/quat (world, its middle): its main geom
    `<name>_geom` the seen mesh, its parts `<name>_part<k>` as ORA numbers them. Each part weighs its share of
    `mass_kg` (else the item's `mass_kg`); a part that collides slides at its own friction (`VESSEL_FRICTION`) and
    keeps the objects' torsional and rolling terms (`friction`), as ORA's physics cell gives them."""
    from robotd.robots.yam_station.scene import Obj, Part
    parts = vessel_parts(item)
    mass = float(item["mass_kg"] if mass_kg is None else mass_kg)
    geoms = []
    for k, p in enumerate(parts):
        if not p.collides:
            bits = (0, 0)
        elif p.wall:
            bits = (WALL_CONTYPE, WALL_CONAFFINITY)
        else:
            bits = (1, 1)
        slide = friction[0] if p.friction is None else p.friction
        geoms.append(Part(f"{name}_part{k}", p.kind, tuple(p.size) or (0.0, 0.0, 0.0), pos=tuple(p.pos),
                          quat=tuple(p.quat), mass=mass * p.mass_share, rgba=tuple(rgba),
                          friction=(slide, *friction[1:]), mesh=p.mesh, contype=bits[0], conaffinity=bits[1],
                          group=0 if p.seen else HIDDEN_GROUP))
    seen = geoms[0]
    return Obj(name, shape=seen.shape, size=seen.size, pos=tuple(pos), quat=tuple(quat), mass=seen.mass, rgba=seen.rgba,
               friction=seen.friction, mesh=seen.mesh, contype=seen.contype, conaffinity=seen.conaffinity,
               group=seen.group, parts=tuple(geoms[1:]))
