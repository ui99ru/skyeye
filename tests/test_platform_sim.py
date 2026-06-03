"""Platform dynamics invariants (iteration S3 DoD).

A step command gives a realistic transient: speed and acceleration stay within
limits, the axis converges to the setpoint without meaningful overshoot, and the
actuation delay holds the setpoint off for N frames.
"""

import numpy as np
import pytest

from skyeye.core.interfaces import Actuator
from skyeye.params import load_params
from skyeye.simulation.platform_sim import SimActuator

DT = 1.0 / 240.0
VMAX_DPS = 400.0
AMAX_DPS2 = 2000.0


def _step_response(target_rad, steps=3000, **kw):
    act = SimActuator(dt=DT, max_speed_dps=VMAX_DPS, max_accel_dps2=AMAX_DPS2,
                      command_delay_ms=0.0, **kw)
    act.command(target_rad, 0.0)
    return np.array([act.state()[0] for _ in range(steps)])


def test_implements_protocol():
    assert isinstance(SimActuator(dt=DT), Actuator)


def test_converges_to_setpoint():
    pans = _step_response(0.5)
    assert pans[-1] == pytest.approx(0.5, abs=1e-3)


def test_speed_limited():
    pans = _step_response(1.0)
    speed = np.abs(np.diff(pans)) / DT
    assert speed.max() <= np.radians(VMAX_DPS) + 1e-6


def test_accel_limited():
    pans = _step_response(1.0)
    speed = np.diff(pans) / DT
    accel = np.abs(np.diff(speed)) / DT
    assert accel.max() <= np.radians(AMAX_DPS2) + 1e-3


def test_no_overshoot():
    pans = _step_response(0.5)
    # trapezoidal profiler never crosses the setpoint
    assert pans.max() <= 0.5 + 1e-9


def test_negative_setpoint_symmetric():
    pans = _step_response(-0.7)
    assert pans[-1] == pytest.approx(-0.7, abs=1e-3)
    assert pans.min() >= -0.7 - 1e-9


def test_command_delay_holds_setpoint():
    dt = 1.0 / 100.0
    act = SimActuator(dt=dt, max_speed_dps=VMAX_DPS, max_accel_dps2=AMAX_DPS2,
                      command_delay_ms=50.0)  # 5 frames
    act.command(1.0, 0.0)
    pans = [act.state()[0] for _ in range(10)]
    assert all(abs(p) < 1e-12 for p in pans[:5])  # delayed: no motion yet
    assert pans[5] > 0.0                          # setpoint takes effect


def test_from_params():
    params = load_params()
    act = SimActuator.from_params(params, dt=DT)
    assert act.vmax == pytest.approx(np.radians(params.value("platform_max_speed_dps")))
    assert act.amax == pytest.approx(np.radians(params.value("platform_max_accel_dps2")))
