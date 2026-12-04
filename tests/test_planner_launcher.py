"""--planner in the episode launcher: without it AGENTS.md is byte for byte what it was before --planner existed; with
it AGENTS.md carries docs/PLANNER.md and the sandbox the planner's socket; the planner's robot file is the driver's
URDF less its TCP link; ORA's planner checkout is on no path the sandbox mounts."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import planner_service  # noqa: E402

GOLDEN = json.load(open(os.path.join(ROOT, "tests", "data", "agents_md.json")))


def _launcher():
    spec = importlib.util.spec_from_file_location("agent_run_real_for_test", os.path.join(ROOT, "scripts",
                                                                                         "agent_run_real.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _print(argv):
    from tasks import ora_pin
    try:
        ora_pin.load()
    except RuntimeError as e:                            # stack_bowls' instruction is ORA's
        pytest.skip(f"the pinned ORA checkout is not available ({e})")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "agent_run_real.py"), *argv],
                         capture_output=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    assert out.returncode == 0, out.stderr.decode()[-2000:]
    return out.stdout


@pytest.mark.parametrize("case", sorted(GOLDEN["cases"]))
def test_without_planner_agents_md_is_byte_identical_to_before(case):
    found = _print(GOLDEN["cases"][case]["argv"])
    assert len(found) == GOLDEN["cases"][case]["bytes"]
    assert hashlib.sha256(found).hexdigest() == GOLDEN["cases"][case]["sha256"]


def test_with_planner_agents_md_names_planner_md_after_the_manual():
    """--planner: AGENTS.md names the planner's manual and examples (read on demand) after the robot manual, and the
    sockets line names the planner's socket; docs/PLANNER.md itself is not copied in (no agent used the planner in 9
    episodes, so its whole manual is not worth every request's prefix)."""
    argv = GOLDEN["cases"]["pi-stack_bowls-s0-staggered"]["argv"]
    off, on = _print(argv).decode(), _print(argv + ["--planner"]).decode()
    planner_md = open(os.path.join(ROOT, "docs", "PLANNER.md")).read().strip()
    assert planner_md not in on and planner_md.splitlines()[2] not in on
    pointer = on[on.index("# Motion planner"):].rstrip("\n")
    assert "docs/PLANNER.md" in pointer and "planner/examples/" in pointer and "# Motion planner" not in off
    assert "and the planner's (`planner.connect()`" in on
    assert on.index("# Robot manual") < on.index("# Motion planner")
    head = on[:on.index("# Motion planner")]
    assert head.replace(" and the planner's (`planner.connect()`, docs/PLANNER.md).", ".").rstrip("\n") == \
        off.rstrip("\n")                                 # nothing else changed


def test_the_sandbox_gets_the_planner_socket_only_with_planner(tmp_path):
    arr = _launcher()
    llm = arr.ar.llm_spec("gpt", None, "t")
    args = (str(tmp_path), str(tmp_path), ["/bin/true"], 3, 4, "pw", [], llm, False)
    off, on = arr.sandbox_argv(*args), arr.sandbox_argv(*args, planner=True)
    url = f"unix:{arr.ar.SOCKS}/{arr.PLANNER_SOCK}"
    assert "CUROBO_BRIDGE_URL" not in off
    i = on.index("CUROBO_BRIDGE_URL")
    assert on[i - 1] == "--setenv" and on[i + 1] == url
    assert on[:i - 1] + on[i + 2:] == off


def _desc():
    from robotd.robots.yam_station import scene as S
    from robotd.robots.yam_station.description import description
    from robotd.robots.yam_station.model_files import with_model_files
    return with_model_files(description(), S.kinematic_model())


def test_the_planners_robot_file_is_the_drivers_urdf_less_its_tcp(tmp_path):
    desc = _desc()
    path = planner_service.robot_file(desc, str(tmp_path))
    ours, theirs = ET.parse(path).getroot(), ET.parse(desc["arms"]["left"]["urdf"]).getroot()
    links = lambda root: sorted(l.get("name") for l in root.findall("link"))  # noqa: E731
    assert links(theirs) == sorted(links(ours) + ["left_tcp"])
    joints = {j.get("name"): ET.tostring(j) for j in ours.findall("joint")}
    assert joints == {j.get("name"): ET.tostring(j) for j in theirs.findall("joint") if j.get("name") != "left_tcp_joint"}
    lim = {j.get("name"): j.find("limit") for j in ours.findall("joint") if j.find("limit") is not None}
    assert float(lim["left_joint1"].get("velocity")) == desc["velocity_limit"]["left_joint1"]   # the driver's
    bases = planner_service.arm_bases(desc)
    for arm, pose in bases.items():
        np.testing.assert_allclose(pose[:3], np.asarray(desc["arms"][arm]["T_world_base"])[:3, 3])
    assert bases["left"][1] == pytest.approx(0.305) and bases["right"][1] == pytest.approx(-0.305)


def test_oras_planner_checkout_is_on_no_path_the_sandbox_mounts():
    arr = _launcher()
    root = planner_service.root()
    for p in [*arr.ar.VENVS, *arr.ar.library_paths()]:
        assert not (root == p or root.startswith(p.rstrip("/") + "/") or p.startswith(root + "/")), p
    assert not any(c.startswith(("scripts", "tasks")) for c in arr.ar.AGENT_CODE + arr.PLANNER_CODE)
    curobo = os.environ.get("CUROBO_V2_PYTHON")
    if curobo:                                           # nor the planner's interpreter
        env = os.path.dirname(os.path.dirname(curobo))
        assert not any(p == env or p.startswith(env + "/") for p in [*arr.ar.VENVS, *arr.ar.library_paths()])
