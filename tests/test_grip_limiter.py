"""robotd's adjustment of i2rt's gripper force limiter (robotd/backends/yam_i2rt.py adjust_limiter): it steps in at the
force asked for and holds that force plus FRICTION_NM, not plus 0.3 Nm; checked on i2rt's own GripperForceLimiter."""
import functools

import pytest

i2rt_utils = pytest.importorskip("i2rt.robots.utils")
from robotd.backends.yam_i2rt import FRICTION_NM, I2RT_CLOG_NM, MIN_CLOG_NM, adjust_limiter  # noqa: E402

N_PER_NM = 6.57 / 0.096


def _limiter(force):
    lim = i2rt_utils.GripperForceLimiter(max_force=50.0, gripper_type=i2rt_utils.GripperType.LINEAR_4310,
                                         arm_type=i2rt_utils.ArmType.YAM, kp=20.0)
    f = lim.gripper_force_torque_map
    lim.gripper_force_torque_map = functools.partial(f.func, *f.args, **{**f.keywords, "gripper_force": force})
    lim.max_force = force
    return lim


def _clogged_torque(lim, effort_nm):
    for _ in range(50):
        lim._past_gripper_effort_buffer.put(__import__("time").time(), effort_nm)
    state = {"current_qvel": 0.0, "current_qpos": 1.0, "current_normalized_qpos": 0.5, "target_normalized_qpos": 0.2}
    return lim.compute_target_gripper_torque(state)


def test_i2rt_unadjusted_holds_the_force_plus_20_n_and_steps_in_at_34_n():
    lim = _limiter(10.0)
    assert lim.clog_force_threshold == I2RT_CLOG_NM
    assert _clogged_torque(lim, 0.3) is None                       # 20 N: not yet
    assert _clogged_torque(_limiter(10.0), 0.6) * N_PER_NM == pytest.approx(10.0 + 0.3 * N_PER_NM)


def test_adjusted_steps_in_at_the_force_and_holds_it_plus_the_friction():
    lim = _limiter(20.0)
    adjust_limiter(lim, 20.0, N_PER_NM)
    assert lim.clog_force_threshold == pytest.approx(20.0 / N_PER_NM)
    assert _clogged_torque(lim, 0.25) is None                      # 17 N: below 20 N
    lim2 = _limiter(20.0)
    adjust_limiter(lim2, 20.0, N_PER_NM)
    assert _clogged_torque(lim2, 0.32) * N_PER_NM == pytest.approx(20.0 + FRICTION_NM * N_PER_NM)
    adjust_limiter(lim2, 20.0, N_PER_NM)                           # once: the offset is not taken twice
    assert _clogged_torque(lim2, 0.32) * N_PER_NM == pytest.approx(20.0 + FRICTION_NM * N_PER_NM)


def test_the_threshold_stays_between_its_floor_and_i2rts():
    lim = _limiter(2.0)
    adjust_limiter(lim, 2.0, N_PER_NM)
    assert lim.clog_force_threshold == MIN_CLOG_NM
    adjust_limiter(lim, 50.0, N_PER_NM)
    assert lim.clog_force_threshold == I2RT_CLOG_NM
