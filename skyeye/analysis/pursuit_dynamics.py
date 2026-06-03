"""Pursuit dynamics — chase curves vs lead guidance (brief section 12.1).

Pure-math 2D kinematic simulation, decoupled from the platform (actuates
nothing). Compares guidance laws on a pursuer chasing a moving target and
reports the metrics that matter: was it captured, time-to-intercept, miss
distance. The same maths underlies robotics, sports analytics and
predator-prey models.

Laws:
* ``"pure"`` — pure pursuit: always head at the target's *current* position
  (tail-chase; inefficient against a crossing target).
* ``"pn"`` — proportional navigation: turn at a rate proportional to the
  line-of-sight rotation rate (lead guidance; the missile-guidance classic).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PursuitResult:
    law: str
    captured: bool
    time_s: float
    miss_distance: float       # closest approach achieved (0 if captured)
    pursuer_path: np.ndarray   # (N, 2)
    target_path: np.ndarray    # (N, 2)


def _wrap(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def simulate_pursuit(
    pursuer_pos,
    pursuer_speed: float,
    target_pos,
    target_vel,
    *,
    law: str = "pure",
    turn_rate_dps: float = 180.0,
    nav_constant: float = 3.0,
    target_turn_rate_dps: float = 0.0,
    capture_radius: float = 0.3,
    dt: float = 0.01,
    max_time: float = 30.0,
) -> PursuitResult:
    """Simulate a pursuer chasing a target under the chosen guidance law."""
    if law not in ("pure", "pn"):
        raise ValueError(f"law must be 'pure' or 'pn', got {law!r}")
    pp = np.array(pursuer_pos, dtype=float)
    tp = np.array(target_pos, dtype=float)
    tv = np.array(target_vel, dtype=float)
    t_speed = float(np.linalg.norm(tv))
    t_heading = float(np.arctan2(tv[1], tv[0])) if t_speed > 0 else 0.0

    los = float(np.arctan2(tp[1] - pp[1], tp[0] - pp[0]))
    p_heading = los  # start aimed at the target
    max_turn = np.radians(turn_rate_dps)
    t_turn = np.radians(target_turn_rate_dps)

    p_path, t_path = [pp.copy()], [tp.copy()]
    miss = float(np.linalg.norm(tp - pp))
    t = 0.0
    captured = False

    while t < max_time:
        d = tp - pp
        dist = float(np.linalg.norm(d))
        miss = min(miss, dist)
        if dist <= capture_radius:
            captured = True
            break

        new_los = float(np.arctan2(d[1], d[0]))
        if law == "pure":
            rate = _wrap(new_los - p_heading) / dt
        else:  # proportional navigation on the LOS rate
            rate = nav_constant * _wrap(new_los - los) / dt
        d_psi = np.clip(rate, -max_turn, max_turn) * dt
        p_heading += d_psi
        pp = pp + pursuer_speed * np.array([np.cos(p_heading), np.sin(p_heading)]) * dt

        if t_turn != 0.0:
            t_heading += t_turn * dt
        tp = tp + t_speed * np.array([np.cos(t_heading), np.sin(t_heading)]) * dt

        los = new_los
        t += dt
        p_path.append(pp.copy())
        t_path.append(tp.copy())

    return PursuitResult(law=law, captured=captured, time_s=t,
                         miss_distance=0.0 if captured else miss,
                         pursuer_path=np.array(p_path), target_path=np.array(t_path))
