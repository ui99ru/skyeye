"""Sim marker trigger + shot-impact world model (branch C).

``SimTrigger`` satisfies the ``Trigger`` Protocol — the sim stand-in for the
Arduino/solenoid, replaced on hardware by ``ArduinoTrigger`` behind the same
interface. ``arm`` gates ``fire`` behind the SAFE/kill-switch.

``sample_impact``/``is_hit`` are the *world* (ground truth) for scoring a shot:
given the commanded intercept point, where does the ball actually land, and did it
strike the airframe? Systematic bias is taken to be calibrated out (the aim point
already compensates it via ``ballistics.aim_correction``), so the residual is the
dispersion spread in the plane across the line of sight — the same role
``target_sim`` plays as ground truth for the tracker.
"""

from __future__ import annotations

import numpy as np

from skyeye.core.datatypes import TriggerState
from skyeye.core.geometry import camera_basis, world_to_angles
from skyeye.firing.ballistics import BallisticsParams
from skyeye.firing.calibration import CalibrationModel


class SimTrigger:
    """Sim trigger: counts shots, gated by the arm/SAFE state."""

    def __init__(self) -> None:
        self._armed = False
        self._shots = 0
        self._last_fire_t_ms: float | None = None

    def fire(self, t_ms: float | None = None) -> None:
        if not self._armed:
            return  # SAFE / disarmed: a fire command is a no-op
        self._shots += 1
        self._last_fire_t_ms = t_ms

    def arm(self, armed: bool) -> None:
        self._armed = bool(armed)

    def state(self) -> TriggerState:
        return TriggerState(armed=self._armed, shots=self._shots,
                            last_fire_t_ms=self._last_fire_t_ms)


def sample_impact(
    intercept_point_world: np.ndarray,
    range_m: float,
    calib: CalibrationModel,
    bp: BallisticsParams,
    rng: np.random.Generator,
) -> np.ndarray:
    """Where the ball actually lands: intercept + dispersion across the bore.

    The dispersion sigma at this range is drawn in the two directions
    perpendicular to the line of sight (the across-bore miss plane), leaving the
    along-bore component unchanged. Systematic bias is assumed compensated.
    """
    point = np.asarray(intercept_point_world, dtype=float)
    sigma = calib.sigma_at(range_m)
    if sigma <= 0.0:
        return point
    pan, tilt, _ = world_to_angles(point)
    right, down, _ = camera_basis(pan, tilt)
    e1, e2 = rng.normal(0.0, sigma), rng.normal(0.0, sigma)
    return point + e1 * right + e2 * down


def is_hit(
    impact_world: np.ndarray,
    target_world: np.ndarray,
    target_eff_radius_m: float,
) -> bool:
    """True if the impact lands within ``target_eff_radius_m`` of the target."""
    miss = float(np.linalg.norm(np.asarray(impact_world, float)
                                - np.asarray(target_world, float)))
    return miss <= target_eff_radius_m
