"""cuRobo V2, ORA's planner service, for this station (docs/PLANNER.md).

    import planner
    from planner import curobo, timing          # curobo: ORA's cuRobo client (curobo_client.py), unchanged
    P = planner.connect()                       # one per kernel: keep it in a variable

`curobo` is ORA's client file as ORA ships it; this package only gives it its transport (the Unix socket the episode
binds in, $CUROBO_BRIDGE_URL; `transport.py`) and states the two facts of this station a caller needs:

- `joints(r, arm)`: the arm's joints in the planner's order. The planner is one arm's model (`left_joint1..6`) and
  plans either arm, each in its own base frame (`P.arm_bases[arm]`, the driver's `T_world_base`).
- `TCP_TO_PLANNER`: the planner's tool frame (ORA's `left_tcp`) is this station's TCP (where `r.move(T, ee=arm)` puts
  T) turned a quarter turn about its z axis: `T_planner = T_tcp @ TCP_TO_PLANNER` (`check_frames` in
  examples/01_curobo_kinematics.py measures it).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import curobo_client, transport

curobo = curobo_client
curobo_client.TRANSPORT = transport.connect            # MotionPlanner.connect() reaches the service through it

#: This station's TCP to the planner's tool frame: a quarter turn about the TCP's z axis.
TCP_TO_PLANNER = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def connect(url: str | None = None, **options: Any) -> curobo_client.MotionPlanner:
    """The episode's planner (`curobo.MotionPlanner`), at $CUROBO_BRIDGE_URL unless `url` names another."""
    return curobo_client.MotionPlanner.connect(url, **options)


def joints(r: Any, arm: str) -> list[str]:
    """The arm's six joints in the planner's order: a planned path runs as `r.move(rows, joints=joints(r, arm), ...)`."""
    return list(r.description["arms"][arm]["joints"])


__all__ = ["TCP_TO_PLANNER", "connect", "curobo", "joints"]
