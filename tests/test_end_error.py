"""A move's Result says where the measured TCP ended against the commanded end, and a move that arrives far from its
end (something in the way) ends 'blocked' or 'short', not 'reached'; status stays 'done'."""
import os
import threading
import time

import numpy as np

import robot
from robot import pose
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.robots.yam_station.description import description
from robotd.server import Driver, serve
import tasks

DOWN = dict(rpy=[np.pi, 0, np.pi])
ABOVE = pose([0.35, 0.3, 0.15], **DOWN)
INTO_TABLE = pose([0.35, 0.3, -0.04], **DOWN)          # 4 cm below the table top: the fingers stop on it


def _start(tmp_path, **desc_over):
    desc = dict(description(), **desc_over)
    addr, ready = f"unix:{tmp_path}/robot.sock", str(tmp_path / "ready")
    threading.Thread(target=serve, args=(Driver(MujocoYamBackend(tasks.get("empty").scene()), desc), addr, ready),
                     daemon=True).start()
    for _ in range(200):
        if os.path.exists(ready):
            break
        time.sleep(0.05)
    return robot.connect(addr)


def test_a_free_move_is_reached_with_its_small_end_error(tmp_path):
    r = _start(tmp_path)
    res = r.move(ABOVE, ee="left", duration=3)
    assert res.status == "done" and res.reason == "reached" and res.reached and not res.short and res.ok
    e = res.end_error["left"]
    assert e["m"] < 0.005 and set(e) == {"m", "dx", "dy", "dz", "short_along_m", "clipped"}
    assert "off" in repr(res) and "dz" in repr(res)
    res = r.move(r.state().q(r.description["arm_joints"]["left"]), joints=r.description["arm_joints"]["left"])
    assert res.reached and res.end_error["left"]["m"] < 0.005             # a joint move: its end pose by FK
    r._call("shutdown")


def test_a_move_stopped_by_the_table_is_blocked(tmp_path):
    r = _start(tmp_path)
    r.move(ABOVE, ee="left", duration=3)
    for kw in ({"duration": 3}, {"line": True}):
        res = r.move(INTO_TABLE, ee="left", **kw)
        assert res.status == "done" and res.reason == "blocked" and res.short and not res.reached and res.ok
        e = res.end_error["left"]
        assert e["dz"] > 0.03 and e["short_along_m"] > 0.03
        assert "blocked" in repr(res) and f"dz {e['dz'] * 1000:+.0f}" in repr(res)
        r.move(ABOVE, ee="left", duration=2)
    r._call("shutdown")


def test_short_when_off_beyond_the_tolerance_but_not_along_the_way(tmp_path):
    """With blocked_along_m out of the way the same stop reads 'short' (44 mm off > short_tolerance_m)."""
    r = _start(tmp_path, blocked_along_m=1.0)
    r.move(ABOVE, ee="left", duration=3)
    res = r.move(INTO_TABLE, ee="left", duration=3)
    assert res.reason == "short" and res.short
    r._call("shutdown")


def test_then_keyed_on_reached_does_not_run_on_a_blocked_move(tmp_path):
    r = _start(tmp_path)
    r.move(ABOVE, ee="left", duration=3)
    finger = [r.description["finger_joint"]["left"]]
    w0 = r.state().q(finger)[0]
    res = r.move(INTO_TABLE, ee="left", duration=3, then={"reached": {"op": "gripper", "name": "left", "width": 0.0}})
    assert res.reason == "blocked"
    r.step(25)
    assert abs(r.state().q(finger)[0] - w0) < 0.002
    r._call("shutdown")


def test_result_booleans():
    R = lambda reason, status="done": robot.Result({"op": "gripper", "status": status, "reason": reason, "duration": 1})
    assert R("stalled").stalled and not R("stalled").reached and R("stalled").ok
    assert R("short").short and R("blocked").short and not R("reached").short
    assert not R("cannot_track", "aborted").ok
    assert R("reached").end_error is None
