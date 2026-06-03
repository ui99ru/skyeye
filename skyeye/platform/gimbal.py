"""Aiming laws — visual servoing (Phase 1, iteration S4d).

Two ways to turn a target observation into a pan-tilt command, for comparison
(brief/plan S4). Both return an absolute ``(pan, tilt)`` setpoint to hand to the
``Actuator``; the closed loop (S4e) picks one.

* **PBVS** (position-based) — the target is already a world point (the Kalman
  lead point), so aiming is just ``world_to_angles``. Range-dependent, but the
  lead point carries the latency compensation directly.

* **IBVS** (image-based) — a PID drives the detected centroid toward the frame
  centre, working purely in the image plane (no range needed). Pixel error is
  converted to an angular error via the camera intrinsics; an optional angular
  feedforward (from the Kalman-predicted bearing rate) leads a moving target.

Sign conventions follow ``skyeye.core.geometry``: image x is right / y is down, pan
is a clockwise-from-north azimuth, tilt is elevation (up positive). A target to
the right of centre (px > cx) raises pan; a target above centre (py < cy) raises
tilt.
"""

from __future__ import annotations

from math import atan2

from skyeye.core.geometry import CameraModel, world_to_angles


class PID:
    """Minimal per-axis PID. Output is the control correction for one error."""

    def __init__(self, kp: float, ki: float, kd: float, dt: float):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, float(dt)
        self._integral = 0.0
        self._prev = 0.0
        self._started = False

    def __call__(self, error: float) -> float:
        self._integral += error * self.dt
        deriv = 0.0 if not self._started else (error - self._prev) / self.dt
        self._prev = error
        self._started = True
        return self.kp * error + self.ki * self._integral + self.kd * deriv

    def reset(self) -> None:
        self._integral = 0.0
        self._prev = 0.0
        self._started = False


class PBVSGuidance:
    """Position-based: aim straight at a world point (use the Kalman lead point)."""

    def command(self, aim_point_world) -> tuple[float, float]:
        pan, tilt, _ = world_to_angles(aim_point_world)
        return pan, tilt


class IBVSGuidance:
    """Image-based: PID on the centroid-vs-centre pixel error.

    ``feedforward`` (pan, tilt) radians is added to the PID output — supply the
    predicted bearing change over the chain latency to lead a moving target.
    """

    def __init__(self, cam: CameraModel, dt: float, *, kp: float = 0.6, ki: float = 0.0,
                 kd: float = 0.05):
        self.cam = cam
        self._pid_pan = PID(kp, ki, kd, dt)
        self._pid_tilt = PID(kp, ki, kd, dt)

    def command(
        self,
        centroid: tuple[float, float],
        current_pan: float,
        current_tilt: float,
        feedforward: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[float, float]:
        px, py = centroid
        # pixel error -> angular error off the optical axis
        err_pan = atan2(px - self.cam.cx, self.cam.fx)    # target right -> +pan
        err_tilt = -atan2(py - self.cam.cy, self.cam.fy)  # target up (py<cy) -> +tilt
        ff_pan, ff_tilt = feedforward
        pan = current_pan + self._pid_pan(err_pan) + ff_pan
        tilt = current_tilt + self._pid_tilt(err_tilt) + ff_tilt
        return pan, tilt

    def reset(self) -> None:
        self._pid_pan.reset()
        self._pid_tilt.reset()
