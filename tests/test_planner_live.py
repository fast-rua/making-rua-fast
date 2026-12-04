"""Live, on the GPU: ORA's planner service (scripts/planner_service.py) on this station's model, reached as the agent
reaches it (the proxy's socket, ORA's client, planner/). The planner's FK and IK against the driver's own r.ik and
kinematic model at poses on both arms; then one plan on stack_bowls seed 0, from the arms' start to a pregrasp above a
bowl, in a world built from the cameras' depth by examples/02, timed by planner.timing, run with r.move(qs, times=)
and reaching the pregrasp. Needs $ORA_PIN, $ORA_PLANNER, $CUROBO_V2_PYTHON, $CUROBO_V2_ROOT and a GPU; run it under
the host's simulation lock (it starts a planner worker)."""
import os
import sys
import threading
import time

import mujoco
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import planner_service  # noqa: E402
from tasks import ora_pin  # noqa: E402

try:
    ora_pin.load()
    planner_service.check()
except (RuntimeError, OSError) as e:
    pytest.skip(f"no planner or pinned ORA here ({e})", allow_module_level=True)

import planner  # noqa: E402
import robot  # noqa: E402
from planner import curobo, timing  # noqa: E402
from robotd.backends.mujoco_sim import MujocoYamBackend  # noqa: E402
from robotd.robots.yam_station import scene as S  # noqa: E402
from robotd.robots.yam_station.description import description  # noqa: E402
from robotd.robots.yam_station.model_files import with_model_files  # noqa: E402
from robotd.server import Driver, serve  # noqa: E402
from tasks import stack_bowls as SB  # noqa: E402

EXAMPLES = os.path.join(ROOT, "planner", "examples")


@pytest.fixture(scope="module")
def station(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("planner")
    backend = MujocoYamBackend(SB.scene(0), realtime=False)          # lockstep: the world moves inside r.move
    desc = with_model_files(description(), backend.kinematics_model())
    addr, ready = f"unix:{tmp}/robot.sock", str(tmp / "ready")
    threading.Thread(target=serve, args=(Driver(backend, desc), addr, ready), daemon=True).start()
    for _ in range(400):
        if os.path.exists(ready):
            break
        time.sleep(0.05)
    svc = planner_service.Service(desc, str(tmp / "planner"))
    svc.start()
    proxy = planner_service.Proxy(str(tmp / "planner.sock"), "127.0.0.1", svc.port, svc.token,
                                  str(tmp / "planner" / "calls.jsonl"))
    r = robot.connect(addr, name="test_planner_live")
    P = planner.connect(f"unix:{tmp}/planner.sock")
    yield r, P, backend, svc
    r.close()
    proxy.close()
    svc.stop()


def _angle(A, B):
    return float(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)))


def _planner_tcp(P, arm, q):
    """The planner's FK of joint row q, as a world TCP pose (planner/__init__.py's frames)."""
    state = P.compute_kinematics(curobo.JointState.from_position(np.asarray(q, float)[None], joint_names=P.joint_names))
    tool = P.arm_bases[arm].multiply(state.tool_poses.get_link_pose(P.tool_frames[0]))
    return tool.get_matrix()[0] @ np.linalg.inv(planner.TCP_TO_PLANNER)


def _driver_tcp(backend, arm, q):
    """The driver's own kinematic model's TCP at the arm's joints q."""
    m = backend.kinematics_model()
    d = mujoco.MjData(m)
    for name, value in zip(S.ARM_JOINTS[arm], q):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = value
    mujoco.mj_kinematics(m, d)
    site = d.site(S.TCP_SITES[arm])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = site.xmat.reshape(3, 3), site.xpos
    return T


def _targets(arm):
    """TCP poses in front of the arm's base: jaws down, and tilted 25 degrees toward +x."""
    y0 = 0.305 if arm == "left" else -0.305
    out = []
    for x in (0.25, 0.32, 0.40):
        for dy in (-0.08, 0.0, 0.08):
            for z in (0.08, 0.15, 0.22):
                out.append(robot.pose([x, y0 + dy, z], rpy=[np.pi, 0.0, np.pi]))
                out.append(robot.pose([x, y0 + dy, z], rpy=[np.pi, -np.radians(25), np.pi]))
    return out


@pytest.mark.parametrize("arm", ["left", "right"])
def test_planner_fk_is_the_drivers_at_the_drivers_ik(station, arm):
    """r.ik solves a pose; the planner's FK of those joints is the pose the driver's IK reached (same URDF, same base,
    the TCP turned by TCP_TO_PLANNER), to cuRobo's float32."""
    r, P, backend, _ = station
    checked, worst = 0, [0.0, 0.0]
    for T in _targets(arm):
        found = r.ik(T, ee=arm)
        if not found["ok"]:
            continue
        assert list(found["joints"]) == planner.joints(r, arm)
        ours = _planner_tcp(P, arm, found["q"])
        miss = [float(np.linalg.norm(ours[:3, 3] - found["T"][:3, 3])), _angle(ours, found["T"])]
        assert miss[0] < 2e-4 and miss[1] < 2e-3, (arm, T[:3, 3], miss)
        worst = np.maximum(worst, miss).tolist()
        checked += 1
    print({"arm": arm, "poses": checked, "worst_m_rad": worst})
    assert checked >= 16, checked


@pytest.mark.parametrize("arm", ["left", "right"])
def test_planner_ik_lands_where_the_driver_puts_the_tcp(station, arm):
    """The planner's IK of a pose the driver reaches: the driver's own model at those joints puts its TCP at the pose,
    within the planner's tolerances (5 mm, 0.05)."""
    r, P, backend, _ = station
    poses = [T for T in _targets(arm) if r.ik(T, ee=arm)["ok"]]
    goals = P.arm_bases[arm].inverse().multiply(curobo.Pose.from_matrix(np.asarray(poses) @ planner.TCP_TO_PLANNER))
    start = curobo.JointState.from_position(r.state().q(planner.joints(r, arm))[None], joint_names=P.joint_names)
    P.update_world(_free(P))
    P.reset_seed()
    found = P.ik_solver.solve_pose(curobo.GoalToolPose.from_poses({P.tool_frames[0]: goals},
                                                                  ordered_tool_frames=P.tool_frames),
                                   current_state=start, return_seeds=1)
    solved = 0
    for k, T in enumerate(poses):
        if not found.success[k, 0]:
            continue
        reached = _driver_tcp(backend, arm, found.solution[k, 0])
        assert np.linalg.norm(reached[:3, 3] - T[:3, 3]) < 0.005, (arm, k)
        assert _angle(reached, T) < 0.05, (arm, k)
        solved += 1
    print({"arm": arm, "ik_solved": solved, "of": len(poses)})
    assert solved >= 0.75 * len(poses), (solved, len(poses))


def _free(P):
    cache = P.collision_cache["voxel"]
    free = np.ones([round(d / cache["voxel_size"]) for d in cache["dims"]], np.float16)
    return curobo.Scene(voxel=[curobo.VoxelGrid("free", None, cache["dims"], cache["voxel_size"], free)])


def test_a_plan_to_a_pregrasp_above_a_bowl_runs_and_arrives(station):
    """stack_bowls seed 0: the examples' world from the top and front cameras' depth, cuRobo's path from the arm's
    start to 10 cm above a bowl's rim, jaws down, timed by planner.timing and run with r.move(qs, times=): the TCP ends
    there within 1 cm and 0.05 rad."""
    r, P, backend, _ = station
    ns = {"PLANNER": P}
    for name in ("01_curobo_kinematics.py", "02_curobo_world.py", "03_move.py"):
        exec(compile(open(os.path.join(EXAMPLES, name)).read(), name, "exec"), ns)
    target = None
    for item in SB.layout(0, 0.0):
        arm = "left" if item["position_m"][1] > 0 else "right"
        top = item["position_m"][2] + item["height_m"] / 2
        T = robot.pose([item["position_m"][0], item["position_m"][1], top + 0.10], rpy=[np.pi, 0.0, np.pi])
        if r.reachable([T], ee=arm)[0]["ok"]:
            target = (arm, T, item["name"])
            break
    assert target is not None
    arm, T, bowl = target
    world = ns["world_from_depth"](r, arm, [0.30, 0.0, 0.30])         # the table (the bases' plane) inside the grid
    rows = ns["free_path"](r, arm, T)
    t = timing.retime({arm: rows}, timing.NORMAL, r=r, planner=P)
    assert t.ok, t.message
    res = r.move(t.knots[arm], joints=planner.joints(r, arm), times=t.times)
    assert res.status == "done", res
    r.step(25)                                                        # 1 s to settle
    here = r.state().ee[arm].T
    print({"bowl": bowl, "arm": arm, "rows": len(rows), "ticks": t.ticks, "duration_s": t.duration_s,
           "miss_m": float(np.linalg.norm(here[:3, 3] - T[:3, 3])), "miss_rad": _angle(here, T),
           "occupied_voxels": int((world["scene"].voxel[0].feature_tensor < 0).sum())})
    assert np.linalg.norm(here[:3, 3] - T[:3, 3]) < 0.01
    assert _angle(here, T) < 0.05
