"""Pan-tilt platform model (Phase 1, iteration S3).

``SimActuator`` satisfies the ``Actuator`` Protocol. It is the node that decides
whether the camera can keep up with the target: a per-axis second-order servo
with a maximum angular speed and acceleration, plus an actuation delay. Replaced
on hardware by ``ServoActuator`` behind the same interface; its real limits
(measured in iteration H3) flow back into this model via ``params.yaml``.

Dynamics (per axis, discrete trapezoidal motion profile toward the setpoint):

    n     = floor((-1 + sqrt(1 + 8*|err| / (amax*dt^2))) / 2)  # safe decel steps
    v_des = sign(err) * min(vmax, n * amax * dt)               # stoppable speed
    v    += clip(v_des - v, -amax*dt, amax*dt)                 # accel-limited
    pos  += v * dt

``n`` is the largest number of full deceleration steps that still fits inside the
remaining distance, so ``v_des`` is the fastest speed from which the axis can
brake to a stop at the target. This gives the realistic step response —
accel-limited ramp, speed-limited cruise, clean stop with no overshoot, and is
robust across the frame rate ``dt``.

**Timing contract:** ``state()`` advances the simulation by one ``dt`` and must
be called exactly once per frame. ``command()`` only updates the setpoint (it
may be called zero or once per frame; the platform coasts to the last setpoint
if no new command arrives). Angles are radians.
"""

from __future__ import annotations

from collections import deque
from math import copysign, floor, sqrt

import numpy as np

from tracker.params import Params


class SimActuator:
    """Second-order, speed/accel-limited pan-tilt with actuation delay."""

    def __init__(
        self,
        dt: float = 1.0 / 60.0,
        *,
        max_speed_dps: float = 400.0,
        max_accel_dps2: float = 2000.0,
        command_delay_ms: float = 20.0,
        init_pan: float = 0.0,
        init_tilt: float = 0.0,
    ):
        self.dt = float(dt)
        self.vmax = np.radians(max_speed_dps)
        self.amax = np.radians(max_accel_dps2)

        self.pan = float(init_pan)
        self.tilt = float(init_tilt)
        self._vpan = 0.0
        self._vtilt = 0.0

        self._latest_cmd = (float(init_pan), float(init_tilt))
        # delay line of length N: state() pushes the latest command and pops the
        # one from N steps ago, so the setpoint takes effect after the lag.
        delay_steps = int(round(command_delay_ms / 1000.0 / self.dt))
        self._delay: deque[tuple[float, float]] = deque([self._latest_cmd] * delay_steps)

    @classmethod
    def from_params(cls, params: Params, dt: float, **overrides) -> SimActuator:
        """Build from the parameter journal."""
        kw = dict(
            max_speed_dps=params.value("platform_max_speed_dps"),
            max_accel_dps2=params.value("platform_max_accel_dps2"),
            command_delay_ms=params.value("platform_command_delay_ms"),
        )
        kw.update(overrides)
        return cls(dt=dt, **kw)

    # --- Actuator -------------------------------------------------------------

    def command(self, pan: float, tilt: float) -> None:
        self._latest_cmd = (float(pan), float(tilt))

    def state(self) -> tuple[float, float]:
        """Advance the servo one ``dt`` toward the (delayed) setpoint."""
        self._delay.append(self._latest_cmd)
        target_pan, target_tilt = self._delay.popleft()
        self.pan, self._vpan = self._slew(self.pan, self._vpan, target_pan)
        self.tilt, self._vtilt = self._slew(self.tilt, self._vtilt, target_tilt)
        return self.pan, self.tilt

    # --- internals ------------------------------------------------------------

    def _slew(self, pos: float, vel: float, target: float) -> tuple[float, float]:
        err = target - pos
        adt = self.amax * self.dt
        d = abs(err)
        # discrete trapezoidal profiler: largest n such that decelerating at amax
        # for n steps still fits within the remaining distance. The safe current
        # speed is n*amax*dt: guarantees no overshoot while respecting amax.
        if d > 0.0:
            n = floor((-1.0 + sqrt(1.0 + 8.0 * d / (self.amax * self.dt * self.dt))) / 2.0)
        else:
            n = 0
        v_safe = n * adt
        v_des = copysign(min(self.vmax, v_safe), err)
        dv = float(np.clip(v_des - vel, -adt, adt))
        vel += dv
        pos += vel * self.dt
        return pos, vel
