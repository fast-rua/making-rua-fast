"""stack_bowls (tasks/stack_bowls.py, tasks/stack_bowls_ora.py): the copy of ORA's layout and scoring reproduces what
ORA itself wrote at ad39f728e (tests/data/stack_bowls/: seeds 0-19 laid exactly; ORA's verdict on every recorded run
and on cases at each tolerance's edge); the vessel port builds ORA's parts; the collision bits; a bowl dropped on
another settles at ORA's nesting step; seeds 0-4 come to rest where they are laid; the check reads a stack 6/6 and
untouched bowls as nothing; the front camera is ORA's; the agent's sandbox can read neither the scoring nor ORA. No ORA
needed."""
import hashlib
import importlib.util
import itertools
import json
import math
import os
import subprocess

import numpy as np
import pytest

import tasks
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.robots.yam_station import scene as S
from robotd.robots.yam_station import vessel as V
from robotd.robots.yam_station.description import description
from tasks import stack_bowls as SB
from tasks import stack_bowls_ora as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "data", "stack_bowls")        # scripts/dev/stack_bowls_fixtures.py wrote them
LAYOUT, SCORING, PORTED = (json.load(open(os.path.join(DATA, f"{name}.json")))
                           for name in ("layout", "scoring", "ported"))
BOWLS = C.TASK["bowls"]
ITEMS = {item["name"]: item for item in C.OBJECTS}
STEP = V.nesting_step_m(ITEMS[BOWLS[0]])
HALF = ITEMS[BOWLS[0]]["height_m"] / 2


def _settle(b, seconds):
    """Step the world; return in how many of its 4 ms ticks two walls touched."""
    walls, touched = _walls(b.model), 0
    for _ in range(int(round(seconds / 0.004))):
        b.advance(0.004)
        touched += any(c.geom1 in walls and c.geom2 in walls for c in b.data.contact[:b.data.ncon])
    return touched


def _speed(b, name):
    a = b.model.jnt_dofadr[b.model.joint(f"{name}_free").id]
    return float(np.linalg.norm(b.data.qvel[a:a + 3]))


def _walls(m):
    """The bowls' wall wedges: their hidden meshes."""
    return {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.endswith("_bowl") and m.geom_group[g] == 3
            and m.geom_type[g] == 7}


# --------------------------------------------------------------------------------------------- the port
def _mesh(mesh):
    """A mesh as ported.json has ORA's: its counts and the sha256 of its points and faces."""
    if mesh is None:
        return None
    text = json.dumps({"vertices": mesh.vertices, "faces": mesh.faces})
    return {"vertices": len(mesh.vertices), "faces": len(mesh.faces),
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


@pytest.mark.parametrize("label", sorted(PORTED["vessels"]))
def test_the_vessel_port_builds_oras_parts(label):
    """Every part (kind, size, place, turn, mesh points and faces, mass share, friction, wall flag) as ORA's
    `scene_objects.parts` built it, for a bowl, a bowl upside down and two cups (tests/data/stack_bowls/ported.json)."""
    want = PORTED["vessels"][label]
    ours = V.vessel_parts(want["item"])
    assert len(ours) == len(want["parts"])
    for a, b in zip(ours, want["parts"]):
        assert (a.kind, a.seen, a.collides, a.wall) == (b["kind"], b["seen"], b["collides"], b["wall"])
        assert a.friction == b["friction"] and list(a.size) == b["size"] and list(a.pos) == b["pos"]
        assert list(a.quat) == b["quat"] and a.mass_share == b["mass_share"]
        assert _mesh(a.mesh) == b["mesh"]
    assert V.nesting_step_m(want["item"]) == want["nesting_step_m"]
    for name in ("SECTORS_SEEN", "WALL_WEDGES", "RIM_CAPSULES", "WALL_ABOVE_BASE_M", "VESSEL_FRICTION", "HIDDEN_GROUP"):
        assert getattr(V, name) == PORTED["constants"][name], name
    # the one change: the walls' own bit is 8 here (2 is the cloth's), what they meet is ORA's
    assert (PORTED["constants"]["WALL_CONTYPE"], PORTED["constants"]["WALL_CONAFFINITY"]) == (2, 1)
    assert (V.WALL_CONTYPE, V.WALL_CONAFFINITY) == (8, 1)


def _meets(m, a, b, flex=False):
    """MuJoCo's contact filter: geom a and geom b (or flex b) touch when one's contype meets the other's conaffinity."""
    cb, ab = (m.flex_contype[b], m.flex_conaffinity[b]) if flex else (m.geom_contype[b], m.geom_conaffinity[b])
    return bool((m.geom_contype[a] & ab) or (cb & m.geom_conaffinity[a]))


@pytest.mark.parametrize("extra", ["cloth", "rope"])
def test_collision_bits_walls_meet_all_a_rigid_object_meets_but_each_other(extra):
    """The audit (docs/ORA-SOURCES.md): with two bowls, a block and a cloth (or a rope), a wall wedge meets exactly what
    its bowl's floor disc meets (the table, the floor, the arm links, the finger pads, the gripper housings, the other
    objects, the cloth or the rope) except another bowl's walls; the cloth pads no more than the disc or the block
    does; the seen mesh meets nothing."""
    from tasks.yam_station import _towel_cloth
    bowls = [V.vessel(n, ITEMS[n], (0.30, y, HALF + 0.001)) for n, y in (("white_bowl", 0.1), ("blue_bowl", -0.1))]
    more = {"cloths": [_towel_cloth()]} if extra == "cloth" else \
        {"ropes": [S.Rope("rope", np.array([[0.45, -0.1, 0.01], [0.45, 0.1, 0.01]]))]}
    m = S.build(S.SceneConfig(objects=[*bowls, S.Obj("block", pos=(0.2, 0.0, 0.02))], **more))[0]
    walls = _walls(m)
    disc, seen, block = m.geom("white_bowl_part1").id, m.geom("white_bowl_geom").id, m.geom("block_geom").id
    assert len(walls) == 2 * V.WALL_WEDGES and all(m.geom_contype[w] == V.WALL_CONTYPE for w in walls)
    assert (m.geom_contype[seen], m.geom_conaffinity[seen], m.geom_group[seen]) == (0, 0, 0)
    assert all(m.geom_group[w] == V.HIDDEN_GROUP for w in walls) and m.geom_group[disc] == V.HIDDEN_GROUP
    for w in walls:
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == m.geom_bodyid[w]:
                continue                                 # one body: MuJoCo never collides its geoms
            name = m.geom(g).name or m.body(m.geom_bodyid[g]).name
            if g in walls:
                assert not _meets(m, w, g), (m.geom(w).name, name)
            else:
                assert _meets(m, w, g) == _meets(m, disc, g), name
                assert not _meets(m, seen, g), name
        if extra == "cloth":
            assert _meets(m, w, 0, flex=True) and _meets(m, disc, 0, flex=True) and not _meets(m, seen, 0, True)
    for g in range(m.ngeom):                             # the cloth pads: no rigid object's
        if m.geom(g).name.endswith("_cloth"):
            assert not _meets(m, disc, g) and not _meets(m, next(iter(walls)), g) and not _meets(m, block, g)


@pytest.mark.parametrize("bits", ["ours", "ORA's"])
def test_on_oras_own_wall_bits_the_walls_would_meet_here(bits, monkeypatch):
    """Why the walls' bit moved. On ORA's (2, 1) the walls here take the objects' cloth bit 2 (conaffinity 3), so the
    cloth pads would meet them, and two walls meet: a bowl let go 2 cm off another's middle, 1 cm above its nested
    place, stands on that one's rim, wall on wall, as it never does in ORA's cell. On bit 8 the walls never touch."""
    if bits == "ORA's":
        monkeypatch.setattr(V, "WALL_CONTYPE", PORTED["constants"]["WALL_CONTYPE"])
    b = _pair("blue_bowl", "white_bowl", 0.02, 0.01)
    m, walls = b.model, _walls(b.model)
    w = next(iter(walls))
    assert m.geom_conaffinity[w] == 3
    others = [g for g in walls if m.geom_bodyid[g] != m.geom_bodyid[w]]
    pads = [g for g in range(m.ngeom) if m.geom(g).name.endswith("_cloth")]
    touched = _settle(b, 2.0)
    print(f"\nwalls on {bits} bits: wall-wall contacts in {touched} of 500 ticks")
    if bits == "ours":
        assert not any(_meets(m, w, g) for g in others + pads) and touched == 0
    else:
        assert all(_meets(m, w, g) for g in others + pads) and touched > 0
    b.close()


# --------------------------------------------------------------------------------------------- nesting
def _pair(lower, upper, off_m, drop_m):
    x, y = 0.30, 0.0
    objs = [V.vessel(lower, ITEMS[lower], (x, y, HALF)),
            V.vessel(upper, ITEMS[upper], (x + off_m, y, HALF + STEP + drop_m))]
    return MujocoYamBackend(S.SceneConfig(objects=objs))


@pytest.mark.parametrize("off_m", [0.0, 0.01], ids=["centred", "1 cm off"])
@pytest.mark.parametrize("lower, upper", list(itertools.permutations(BOWLS, 2)))
def test_a_bowl_dropped_on_another_settles_at_oras_nesting_step(lower, upper, off_m):
    """Let go 3 cm above its nested place (centred, or 1 cm off the lower one's middle, where it lands on the wall
    and slides in), the upper bowl comes to rest ORA's nesting step (the floor, 1 cm) above the lower within 2 mm,
    level and centred, the walls never touching."""
    assert STEP == pytest.approx(0.010)
    b = _pair(lower, upper, off_m, 0.03)
    walls = _settle(b, 2.0)
    lo, up = b.object_pose(lower), b.object_pose(upper)
    step = up[2, 3] - lo[2, 3]
    print(f"\nnesting {upper} on {lower}, {off_m * 100:.0f} cm off: step {step * 1000:.2f} mm "
          f"(ORA {STEP * 1000:.1f}), off {1000 * math.dist(up[:2, 3], lo[:2, 3]):.2f} mm, up {up[2, 2]:.6f}")
    assert abs(step - STEP) <= 0.002
    assert math.dist(up[:2, 3], lo[:2, 3]) < 0.003 and up[2, 2] > 0.999 and lo[2, 2] > 0.9999
    assert lo[2, 3] == pytest.approx(HALF, abs=0.0005) and _speed(b, upper) < 0.01
    assert walls == 0
    b.close()


# --------------------------------------------------------------------------------------------- the scene
@pytest.mark.parametrize("seed", sorted(LAYOUT["seeds"], key=int))
def test_the_copy_lays_every_seed_as_ora(seed):
    """Seeds 0-19: the copy of ORA's sampler lays the bowls exactly as ORA's laid them on its physics cell (every entry
    field, the places to the digit), and the scene raises them by the 93 mm ORA's table lies below this one, turned
    and coloured as ORA's."""
    want = LAYOUT["seeds"][seed]
    assert SB.ORA_TABLE_TOP_Z_M == LAYOUT["table_top_z_m"]
    assert C.build(int(seed), LAYOUT["table_top_z_m"]) == [w["entry"] for w in want]
    cfg = tasks.get("stack_bowls").scene(seed=int(seed))
    assert [o.name for o in cfg.objects] == [w["entry"]["name"] for w in want] == BOWLS
    for o, w in zip(cfg.objects, want):
        x, y, z = w["entry"]["position_m"]
        assert o.pos[:2] == (x, y) and o.pos[2] == pytest.approx(z - SB.ORA_TABLE_TOP_Z_M, abs=1e-9)
        assert list(C.start_quat_xyzw(w["entry"])) == w["start_quat_xyzw"]
        qx, qy, qz, qw = w["start_quat_xyzw"]
        assert o.quat == (qw, qx, qy, qz) and list(o.rgba) == w["rgba"]
        assert sum(p.mass for p in S.object_parts(o)) == pytest.approx(w["entry"]["mass_kg"])


@pytest.mark.parametrize("seed", range(5))
def test_seeds_come_to_rest_where_they_are_laid(seed):
    """Laid where ORA lays them, the bowls come to rest there on their floors."""
    cfg = tasks.get("stack_bowls").scene(seed=seed)
    b = MujocoYamBackend(cfg)
    _settle(b, 0.5)
    for o in cfg.objects:
        T = b.object_pose(o.name)
        assert math.dist(T[:2, 3], o.pos[:2]) < 0.001 and T[2, 3] == pytest.approx(HALF, abs=0.0005)
        assert T[2, 2] > 0.9999 and _speed(b, o.name) < 0.01
    b.close()


def test_the_instruction_and_the_bowls_are_oras():
    assert C.INSTRUCTION == LAYOUT["instruction"] and C.TASK == LAYOUT["task"] and C.OBJECTS == LAYOUT["objects"]
    assert tasks.get("stack_bowls").instruction_for(3) == SB.INSTRUCTION
    assert SB.INSTRUCTION == LAYOUT["instruction"] + " Then call r.finish() with a short summary."


# --------------------------------------------------------------------------------------------- the scoring
def _close(a, b):
    """Two of a part's numbers: both None, or within 1e-9."""
    return a is None and b is None or a is not None and b is not None and abs(a - b) <= 1e-9


@pytest.mark.parametrize("case", SCORING["cases"], ids=[c["name"] for c in SCORING["cases"]])
def test_the_copy_scores_as_ora(case):
    """ORA's verdict (checks.check, rubrics.stack_bowls at ad39f728e) on every recorded stack_bowls run's end state
    and at r.finish(), and on cases at each tolerance's edge: the copy gives every part's id, words, held and detail
    exactly, its numbers within 1e-9, and the same rubric."""
    got, want = C.check(case["poses"], case["table_top_z"], case["arms"]), case["ora"]
    assert (got["held"], got["measured"], got["all_held"]) == (want["held"], want["measured"], want["all_held"])
    assert [p["id"] for p in got["parts"]] == [p["id"] for p in want["parts"]]
    for a, b in zip(got["parts"], want["parts"]):
        assert (a["part"], a["held"], a["unit"], a["detail"]) == (b["part"], b["held"], b["unit"], b["detail"]), a["id"]
        assert _close(a["value"], b["value"]), (a["id"], a["value"], b["value"])
        assert (a["values"] is None) == (b["values"] is None) and sorted(a["values"] or {}) == sorted(b["values"] or {})
        assert all(_close(a["values"][k], b["values"][k]) for k in a["values"] or {}), a["id"]
    r, w = got["rubric"], want["rubric"]
    assert (r["level"], r["condition"], r["detail"]) == (w["level"], w["condition"], w["detail"])
    assert sorted(r["values"]) == sorted(w["values"])
    assert all(_close(r["values"][k], w["values"][k]) for k in r["values"])


def test_the_fixtures_cover_the_runs_and_the_edges():
    """Every recorded run's verdict ORA wrote is one ORA reads the same again from the inputs kept (its arms' end the
    recorded tick at the verdict's time), and each part both holds and fails somewhere among the cases."""
    recorded = [c for c in SCORING["cases"] if c["kind"] == "recorded"]
    assert len({c["name"].split(":")[0] for c in recorded}) >= 60
    for c in recorded:
        same = c["recorded"]
        assert same["pose_parts"] and same["rubric"] and same["arms_back_held"] and same["held"], c["name"]
        assert same["arms_back_value_off"] <= 1e-4 and c["arms_end_from"]["bowls_off_m"] < 1e-5, c["name"]
    seen = {(p["id"], p["held"]) for c in SCORING["cases"] for p in c["ora"]["parts"]}
    assert all((part, held) in seen for part in ("one_stack", "centred", "rise", "upright", "base_flat",
                                                  "arms_back") for held in (True, False))
    assert {c["ora"]["rubric"]["level"] for c in SCORING["cases"]} == set(C.STACK_BOWLS)


# --------------------------------------------------------------------------------------------- the check
def _verdict(b):
    v = tasks.get("stack_bowls").evaluate(b)
    json.dumps(v)                                        # verdict.json
    return v, {p["id"]: p["held"] for p in v["parts"]}


def test_untouched_bowls_read_as_no_stack():
    b = MujocoYamBackend(tasks.get("stack_bowls").scene(seed=0))
    _settle(b, 1.0)
    v, held = _verdict(b)
    print(f"\nuntouched: {v['held']}/{v['measured']} {held}, rubric {v['rubric']['level']} "
          f"({v['rubric']['condition']})")
    assert v["success"] is False and (v["held"], v["measured"]) == (3, 6)
    assert held == {"one_stack": False, "centred": False, "rise": False, "upright": True, "base_flat": True,
                    "arms_back": True}
    assert v["rubric"]["level"] == 0.0 and v["rubric"]["detail"] == ""
    b.close()


@pytest.mark.parametrize("how", ["set nested", "dropped in"])
def test_a_scripted_stack_reads_six_of_six_and_rubric_one(how):
    """The bowls stacked by hand at the orange bowl's place, set a millimetre above their nested places or let go
    3 cm above them, 1 cm off the middle, one after the other: ORA's check reads all six parts, RoboCurve's level 1."""
    b = MujocoYamBackend(tasks.get("stack_bowls").scene(seed=0))
    x, y = b.object_pose("orange_bowl")[:2, 3]
    order = ["orange_bowl", "blue_bowl", "white_bowl"]
    for k, name in enumerate(order[1:], 1):
        if how == "set nested":
            b.set_object_pose(name, (x, y, HALF + k * (STEP + 0.001)))
        else:
            b.set_object_pose(name, (x + 0.01 * (-1) ** k, y, HALF + k * STEP + 0.03))
            _settle(b, 2.0)
    _settle(b, 2.0)
    v, held = _verdict(b)
    print(f"\n{how}: {v['held']}/{v['measured']}, rubric {v['rubric']['level']} ({v['rubric']['detail']}); "
          + ", ".join(f"{p['id']} {p['value']} {p['unit']}" for p in v["parts"]))
    assert v["success"] is True and (v["held"], v["measured"]) == (6, 6) and all(held.values())
    assert v["rubric"]["level"] == 1.0
    b.close()


def test_two_stacked_and_one_apart_read_as_two():
    b = MujocoYamBackend(tasks.get("stack_bowls").scene(seed=0))
    x, y = b.object_pose("orange_bowl")[:2, 3]
    b.set_object_pose("blue_bowl", (x, y, HALF + STEP + 0.001))
    _settle(b, 2.0)
    v, held = _verdict(b)
    assert v["success"] is False and held["one_stack"] is False and v["rubric"]["level"] == 0.5
    b.close()


def test_the_verdict_keeps_its_format_and_names_its_source():
    """verdict.json as its readers (scripts/profile_run.py) know it, the reading named by the copy and ORA's commit."""
    b = MujocoYamBackend(tasks.get("stack_bowls").scene(seed=2))
    v, _ = _verdict(b)
    assert sorted(v) == ["held", "measured", "parts", "poses", "rubric", "source", "success"]
    assert all(sorted(p) == ["detail", "held", "id", "part", "unit", "value", "values"] for p in v["parts"])
    assert sorted(v["rubric"]) == ["condition", "detail", "level", "values"] and sorted(v["poses"]) == sorted(BOWLS)
    assert v["source"] == {"copy": "tasks/stack_bowls_ora.py", "ora_commit": C.ORA_COMMIT, "files": list(C.FILES),
                           "scene": {"name": "stack_bowls", "seed": 2}}
    b.close()


# --------------------------------------------------------------------------------------------- the front camera
def test_the_front_camera_is_oras():
    """Four cameras; `front` stands and looks as ORA's physics cell's does (raised with the table), at its 848 x 480
    image and 42 degree field of view, so its K is ORA's."""
    assert S.CAMERA_NAMES == ("left_wrist", "right_wrist", "top", "front")
    assert sorted(description()["cameras"]) == sorted(S.CAMERA_NAMES)
    ora = PORTED["front_camera"]                         # ORA's sim_cell.DEFAULT_WORLD front, scene.SIM_* (ported.json)
    spec = ora["spec"]
    assert ora["table_top_z_m"] == SB.ORA_TABLE_TOP_Z_M
    raised = {**spec, "position_m": [*spec["position_m"][:2], spec["position_m"][2] - SB.ORA_TABLE_TOP_Z_M],
              "look_at_m": [*spec["look_at_m"][:2], spec["look_at_m"][2] - SB.ORA_TABLE_TOP_Z_M]}
    assert raised == ora["raised"]
    front = S.FIXED_CAMERAS["front"]
    assert np.allclose(front["position_m"], raised["position_m"])
    assert np.allclose(front["look_at_m"], raised["look_at_m"])
    assert front["fovy_deg"] == ora["fovy_deg"] and list(front["size_px"]) == ora["size_px"]
    b = MujocoYamBackend(tasks.get("stack_bowls").scene(seed=0))
    frames = b.cameras()
    assert list(frames) == list(S.CAMERA_NAMES)
    f = frames["front"]
    assert f["rgb"].shape == (480, 848, 3) and f["depth"].shape == (480, 848)
    assert np.allclose(f["K"], ora["K"])
    assert np.allclose(f["T"], ora["T"], atol=1e-9)
    for name in ("left_wrist", "right_wrist", "top"):
        assert frames[name]["rgb"].shape == (480, 640, 3)
    # a bowl's middle projects inside the front image, at the depth the frame reports there
    p = b.object_pose("orange_bowl")[:3, 3] + [0.0, 0.0, -HALF + 0.010]       # on its floor
    c = np.linalg.inv(f["T"]) @ np.r_[p, 1.0]
    u, v = (f["K"] @ (c[:3] / c[2]))[:2]
    assert 0 <= u < 848 and 0 <= v < 480 and f["depth"][int(v), int(u)] == pytest.approx(c[2], abs=0.003)
    b.close()


# --------------------------------------------------------------------------------------------- the sandbox
def test_the_agent_sandbox_can_read_neither_the_scoring_nor_ora():
    """The scoring (tasks/) and its fixtures (tests/) are on no path the agent's sandbox mounts (the robot venv, its
    .pth and editable-install directories, the agent code), and the venv's own Python can import neither the tasks nor
    ORA."""
    spec = importlib.util.spec_from_file_location("agent_run_for_test", os.path.join(ROOT, "scripts", "agent_run.py"))
    ar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ar)
    for root in (os.path.join(ROOT, "tasks"), DATA):
        for p in [*ar.VENVS, *ar.library_paths()]:
            assert not (root == p or root.startswith(p.rstrip("/") + "/") or p.startswith(root + "/")), p
    assert not any(c.startswith(("tasks", "tests")) for c in ar.AGENT_CODE)
    found = subprocess.run([os.path.join(ar.ROBOT_VENV, "bin", "python"), "-I", "-c",
                            "import importlib.util as u; print(u.find_spec('tasks'), u.find_spec('ora'))"],
                           capture_output=True, text=True, cwd="/")
    assert found.stdout.strip() == "None None", found
