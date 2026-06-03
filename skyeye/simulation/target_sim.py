"""Target kinematics — the world's ground truth (Phase 1, iteration S1).

Models the three flight profiles from brief section 2.1 as point targets flying
Dubins-style paths: straight segments and constant-radius arcs, the arc radius
never tighter than the profile's minimum turn radius. Flight is level (constant
altitude) — enough for the tracking problem, where target *bearing rate* is what
stresses the platform.

This is the truth source, not a sensor: it emits exact world ENU states. The
sensor model (S2, ``sensor_sim.py``) reads these and produces noisy, delayed,
FOV-clipped detections. Trajectories are fully deterministic given their
parameters; the only randomness (optional heading jitter) is seeded.

Frames match ``skyeye.core.geometry``: world ENU, heading is a compass azimuth
(clockwise from north), so the horizontal unit velocity is ``[sin h, cos h, 0]``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

# --- Flight profiles (brief section 2.1) -------------------------------------


@dataclass(frozen=True)
class TargetProfile:
    """One target class. Representative mid-range values from the brief."""

    name: str
    speed_mps: float
    min_turn_radius_m: float
    altitude_m: float
    wingspan_m: float


SLOW_TRAINER = TargetProfile("slow_trainer", speed_mps=13.0, min_turn_radius_m=17.0,
                             altitude_m=20.0, wingspan_m=1.20)
CRUISE_WING = TargetProfile("cruise_wing", speed_mps=24.0, min_turn_radius_m=10.0,
                            altitude_m=12.0, wingspan_m=0.85)
HIGH_PERF = TargetProfile("high_perf", speed_mps=35.0, min_turn_radius_m=6.5,
                          altitude_m=10.0, wingspan_m=0.65)

PROFILES: dict[str, TargetProfile] = {
    p.name: p for p in (SLOW_TRAINER, CRUISE_WING, HIGH_PERF)
}

# Branch B: a swift-like profile (change-order v2) — small, fast, very tight
# erratic turns. Kept out of the drone PROFILES dict (branch-A operability
# semantics unchanged); used as ground truth to validate the maneuvering filter.
SWIFT = TargetProfile("swift", speed_mps=12.0, min_turn_radius_m=2.0,
                      altitude_m=30.0, wingspan_m=0.42)


# --- Trajectory primitives ----------------------------------------------------


@dataclass(frozen=True)
class Straight:
    """Straight leg of the given length (metres)."""

    length_m: float


@dataclass(frozen=True)
class Arc:
    """Turn through ``turn_deg``, signed by compass convention.

    Heading is an azimuth clockwise from north, so a positive ``turn_deg``
    increases the heading: a turn to the right (clockwise from above). Negative
    turns left. ``radius_m`` defaults to the profile's minimum turn radius and is
    clamped up to it — the target cannot turn tighter than physics allows.
    """

    turn_deg: float
    radius_m: float | None = None


Segment = Straight | Arc


@dataclass(frozen=True)
class TargetState:
    """Exact target state at one instant, world ENU."""

    t_s: float
    position: np.ndarray  # [E, N, U] metres
    velocity: np.ndarray  # [E, N, U] m/s
    heading_rad: float    # azimuth of horizontal velocity, CW from north


def _heading_unit(heading_rad: float) -> np.ndarray:
    return np.array([np.sin(heading_rad), np.cos(heading_rad), 0.0])


# --- Target simulator ---------------------------------------------------------


class TargetSim:
    """Integrates a segment list into a stream of world states at fixed ``dt``.

    Forward-Euler integration on a global time grid; ``dt`` small (e.g. 1/fps)
    keeps it tight. Speed and altitude are invariants of the integrator (level
    flight, constant speed); arc curvature comes straight from ``v / radius`` so
    the turn radius is exact regardless of step size.
    """

    def __init__(
        self,
        profile: TargetProfile,
        start_pos: np.ndarray,
        start_heading_rad: float,
        segments: list[Segment],
        dt: float = 1.0 / 60.0,
        jitter_deg: float = 0.0,
        seed: int = 0,
    ):
        self.profile = profile
        self.start_pos = np.asarray(start_pos, dtype=float)
        self.start_heading_rad = float(start_heading_rad)
        self.segments = segments
        self.dt = float(dt)
        self.jitter_deg = float(jitter_deg)
        self._rng = np.random.default_rng(seed)
        self._timeline = self._build_timeline()

    def _build_timeline(self) -> list[tuple[float, float]]:
        """Per-segment ``(duration_s, turn_rate_rad_s)``."""
        v = self.profile.speed_mps
        timeline: list[tuple[float, float]] = []
        for seg in self.segments:
            if isinstance(seg, Straight):
                timeline.append((seg.length_m / v, 0.0))
            elif isinstance(seg, Arc):
                radius = seg.radius_m if seg.radius_m is not None else 0.0
                radius = max(radius, self.profile.min_turn_radius_m)
                turn_rad = np.radians(seg.turn_deg)
                arc_len = radius * abs(turn_rad)
                omega = np.sign(turn_rad) * v / radius
                timeline.append((arc_len / v, omega))
            else:  # pragma: no cover - exhaustive over Segment union
                raise TypeError(f"unknown segment type: {seg!r}")
        return timeline

    @property
    def total_duration_s(self) -> float:
        return sum(d for d, _ in self._timeline)

    def states(self) -> Iterator[TargetState]:
        """Yield one :class:`TargetState` per ``dt`` step over the whole path."""
        v = self.profile.speed_mps
        pos = self.start_pos.copy()
        heading = self.start_heading_rad
        total = self.total_duration_s
        jitter_sigma = np.radians(self.jitter_deg)

        # cumulative segment end times for picking the active turn rate
        seg_idx = 0
        seg_end = self._timeline[0][0] if self._timeline else 0.0

        t = 0.0
        eps = self.dt * 1e-6
        while t <= total + eps:
            vel = v * _heading_unit(heading)
            yield TargetState(t_s=t, position=pos.copy(), velocity=vel, heading_rad=heading)

            omega = self._timeline[seg_idx][1] if self._timeline else 0.0
            pos = pos + vel * self.dt
            heading += omega * self.dt
            if jitter_sigma > 0.0:  # heading-rate noise (rad/s sigma), seeded
                heading += float(self._rng.normal(0.0, jitter_sigma)) * self.dt
            t += self.dt
            while seg_idx < len(self._timeline) - 1 and t >= seg_end - eps:
                seg_idx += 1
                seg_end += self._timeline[seg_idx][0]

    def as_arrays(self) -> dict[str, np.ndarray]:
        """Materialise the run as arrays (handy for tests and plots)."""
        states = list(self.states())
        return {
            "t_s": np.array([s.t_s for s in states]),
            "position": np.array([s.position for s in states]),
            "velocity": np.array([s.velocity for s in states]),
            "heading_rad": np.array([s.heading_rad for s in states]),
        }


# --- Scenario builders --------------------------------------------------------


def straight_pass(
    profile: TargetProfile,
    *,
    closest_m: float = 30.0,
    bearing_deg: float = 0.0,
    altitude_m: float | None = None,
    pre_s: float = 2.0,
    post_s: float = 2.0,
    dt: float = 1.0 / 60.0,
) -> TargetSim:
    """A straight crossing pass with closest horizontal approach ``closest_m``.

    The closest-approach point sits at horizontal ``bearing_deg`` from the
    platform; the target flies perpendicular to that bearing (a pure crossing),
    starting ``pre_s`` before the closest point and ending ``post_s`` after.
    """
    alt = altitude_m if altitude_m is not None else profile.altitude_m
    bearing = np.radians(bearing_deg)
    closest_point = np.array([
        closest_m * np.sin(bearing),
        closest_m * np.cos(bearing),
        alt,
    ])
    heading = bearing + np.pi / 2.0  # perpendicular crossing
    v = profile.speed_mps
    start = closest_point - _heading_unit(heading) * v * pre_s
    segments: list[Segment] = [Straight(length_m=v * (pre_s + post_s))]
    return TargetSim(profile, start, heading, segments, dt=dt)


def weave_pass(
    profile: TargetProfile,
    *,
    closest_m: float = 30.0,
    bearing_deg: float = 0.0,
    altitude_m: float | None = None,
    weaves: int = 4,
    weave_deg: float = 40.0,
    leg_s: float = 0.6,
    radius_m: float | None = None,
    dt: float = 1.0 / 60.0,
) -> TargetSim:
    """An evasive S-weave pass: alternating min-radius arcs between short legs.

    Stresses the tracker with bearing-rate reversals. ``weave_deg`` per turn,
    ``radius_m`` clamped to the profile minimum.
    """
    alt = altitude_m if altitude_m is not None else profile.altitude_m
    bearing = np.radians(bearing_deg)
    v = profile.speed_mps
    # start the same way as a crossing, then weave around the mean heading
    closest_point = np.array([
        closest_m * np.sin(bearing),
        closest_m * np.cos(bearing),
        alt,
    ])
    heading = bearing + np.pi / 2.0
    start = closest_point - _heading_unit(heading) * v * (leg_s * (weaves + 1))

    segments: list[Segment] = [Straight(length_m=v * leg_s)]
    for i in range(weaves):
        turn = weave_deg if i % 2 == 0 else -weave_deg
        segments.append(Arc(turn_deg=turn, radius_m=radius_m))
        segments.append(Straight(length_m=v * leg_s))
    return TargetSim(profile, start, heading, segments, dt=dt)


def ragged_pass(
    profile: TargetProfile,
    *,
    closest_m: float = 30.0,
    bearing_deg: float = 0.0,
    altitude_m: float | None = None,
    n_segments: int = 12,
    leg_s: float = 0.3,
    turn_deg: float = 55.0,
    radius_m: float | None = None,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
) -> TargetSim:
    """An erratic swift-like pass: short legs with random-sign min-radius turns.

    Ground truth for validating the maneuvering (IMM) filter — a target that
    never holds a constant heading or turn for long (change-order v2 section 3).
    Deterministic given ``seed``.
    """
    alt = altitude_m if altitude_m is not None else profile.altitude_m
    bearing = np.radians(bearing_deg)
    v = profile.speed_mps
    rng = np.random.default_rng(seed)
    closest_point = np.array([
        closest_m * np.sin(bearing),
        closest_m * np.cos(bearing),
        alt,
    ])
    heading = bearing + np.pi / 2.0
    start = closest_point - _heading_unit(heading) * v * (leg_s * (n_segments / 2 + 1))

    segments: list[Segment] = [Straight(length_m=v * leg_s)]
    for _ in range(n_segments):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        segments.append(Arc(turn_deg=sign * turn_deg, radius_m=radius_m))
        segments.append(Straight(length_m=v * leg_s))
    return TargetSim(profile, start, heading, segments, dt=dt)
