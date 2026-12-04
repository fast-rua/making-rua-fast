"""robotd --grip-force-max: the finger joints' effort limit is capped, the arm joints' are not."""
import pytest

from robotd.robots.yam_station.description import description
from robotd.server import cap_grip_force


def test_the_cap_lowers_only_the_fingers_limit():
    desc = description(0.5)
    arms_before = {n: v for n, v in desc["effort_limit"].items() if n not in desc["finger_joint"].values()}
    cap_grip_force(desc, 10.0)
    assert all(desc["effort_limit"][j] == 10.0 for j in desc["finger_joint"].values())
    assert {n: v for n, v in desc["effort_limit"].items() if n not in desc["finger_joint"].values()} == arms_before


def test_a_cap_above_the_limit_changes_nothing_and_a_bad_one_is_refused():
    desc = description(0.5)
    before = dict(desc["effort_limit"])
    cap_grip_force(desc, 500.0)
    assert desc["effort_limit"] == before
    with pytest.raises(ValueError):
        cap_grip_force(desc, 0.0)
