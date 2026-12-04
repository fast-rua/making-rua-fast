"""ORA as a pinned library, for the evaluator and the scenes only (docs/ORA-PIN.md).

ORA is a checkout at `PIN`, named by $ORA_PIN (default $ROBOT_HOME/ora-pin). It is not installed into the robot
venv: the agent's sandbox mounts that venv and every directory its .pth files and editable installs name
(scripts/agent_run.py, library_paths), so an installed ORA would be importable by the agent. `load()` puts the
checkout on sys.path of the calling process only (robotd, a test), after checking that it is at the pin with no
change to a tracked file. Only ORA's pure modules are imported (stdlib and numpy): the YAM scene presets and their
sampler, `scenes.checks`, `scenes.rubrics`, `scene_objects`, `scene_look` (colours) and `controllers.yam_station`.
"""
from __future__ import annotations

import os
import subprocess
import sys

PIN = "ad39f728e9a115f4816f291d2416a262864e770a"
_loaded: str | None = None


def root() -> str:
    """The ORA checkout this process reads: $ORA_PIN, else $ROBOT_HOME/ora-pin."""
    path = os.environ.get("ORA_PIN") or os.path.join(os.environ.get("ROBOT_HOME", os.path.expanduser("~/robot-cell")),
                                                     "ora-pin")
    return os.path.abspath(os.path.expanduser(path))


def _git(path: str, *args: str) -> str:
    return subprocess.run(["git", "-C", path, *args], check=True, capture_output=True, text=True).stdout.strip()


def load() -> str:
    """Put the pinned ORA checkout on sys.path (once per process) and return its path. RuntimeError when there is
    none, or it is at another commit, or a tracked file differs from the pin."""
    global _loaded
    if _loaded is not None:
        return _loaded
    path = root()
    if not os.path.isfile(os.path.join(path, "ora", "environment", "backends", "yam", "scenes", "checks.py")):
        raise RuntimeError(f"no ORA checkout at {path}: set ORA_PIN to a checkout of ORA at {PIN[:9]} "
                           "(docs/ORA-PIN.md)")
    try:
        head, changed = _git(path, "rev-parse", "HEAD"), _git(path, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(f"cannot read the ORA checkout at {path} with git: {e}") from None
    if head != PIN:
        raise RuntimeError(f"the ORA checkout at {path} is at {head[:9]}, not the pin {PIN[:9]} (docs/ORA-PIN.md: "
                           "moving the pin is a commit of its own)")
    if changed:
        raise RuntimeError(f"the ORA checkout at {path} has changes to tracked files: {changed.splitlines()[:5]}")
    if path not in sys.path:
        sys.path.append(path)
    _loaded = path
    return path


def modules():
    """ORA's YAM scene modules: (scenes, checks, rubrics, scene_objects, scene_look)."""
    load()
    from ora.environment.backends.yam import scene_look, scene_objects, scenes
    from ora.environment.backends.yam.scenes import checks, rubrics
    return scenes, checks, rubrics, scene_objects, scene_look
