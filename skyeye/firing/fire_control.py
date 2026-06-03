"""Fail-safe fire-control state machine (branch C; brief §5).

The active-engagement analogue of the passive ``skyeye.platform.state_machine``
(STANDBY/SEARCH/TRACK/ALERT/LOST). It is a **separate class**, not a subclass: it
takes many more guard inputs and must never alter branch-A behaviour. It does
mirror that machine's confidence/loss-timer idea.

States (AIM and ARMED merged per the brief — FIRE happens when the gimbal is in
the ±2° window AND the computed fire instant has arrived):

    SAFE --enable--> IDLE --start--> SEARCH --good--> TRACK --stable--> AIM
    AIM --(in tolerance & fire-time & solution converged)--> FIRE --> TRACK
    AIM --(drifts out / fire-time slips)--> TRACK            (de-commit, no abort)
    <any active state> --ABORT--> SAFE                        (sticky; needs re-enable)

ABORT (checked first, every frame, fail-safe) on any of: low confidence sustained
past ``abort_low_conf_s``; range unknown or beyond ``max_range_m``; target outside
the allowed sector; a person in the zone; the hardware SAFE/kill-switch; loss of
comms with the mount. Aborts are sticky to SAFE — re-arming needs a fresh
``enable()``, so a transient fault cannot silently resume firing.
"""

from __future__ import annotations

from enum import StrEnum

from skyeye.core.datatypes import Detection


class FireState(StrEnum):
    SAFE = "SAFE"
    IDLE = "IDLE"
    SEARCH = "SEARCH"
    TRACK = "TRACK"
    AIM = "AIM"
    FIRE = "FIRE"


class FireControlMachine:
    """Fail-safe supervisor for the firing loop."""

    def __init__(
        self,
        dt: float,
        *,
        gimbal_tolerance_deg: float = 2.0,
        confidence_threshold: float = 0.6,
        abort_low_conf_s: float = 0.5,
        max_range_m: float = 50.0,
        allowed_sector_half_deg: float = 40.0,
    ):
        self.dt = float(dt)
        self.gimbal_tolerance_deg = float(gimbal_tolerance_deg)
        self.confidence_threshold = float(confidence_threshold)
        self.abort_low_conf_s = float(abort_low_conf_s)
        self.max_range_m = float(max_range_m)
        self.allowed_sector_half_deg = float(allowed_sector_half_deg)

        self.state = FireState.SAFE
        self._low_conf_s = 0.0
        self._fired_this_frame = False

    # --- operator control ------------------------------------------------------

    def enable(self) -> None:
        """Operator permits engagement: SAFE -> IDLE."""
        if self.state == FireState.SAFE:
            self.state = FireState.IDLE

    def start(self) -> None:
        """Begin searching: IDLE -> SEARCH."""
        if self.state == FireState.IDLE:
            self.state = FireState.SEARCH

    # --- per-frame update ------------------------------------------------------

    def update(
        self,
        *,
        detection: Detection | None,
        range_m: float | None,
        aim_error_deg: float,
        fire_time_reached: bool,
        solution_converged: bool = True,
        person_in_zone: bool = False,
        hardware_safe: bool = False,
        comms_ok: bool = True,
        target_bearing_deg: float = 0.0,
    ) -> FireState:
        """Advance one frame; returns the new state."""
        self._fired_this_frame = False

        good = detection is not None and detection.confidence >= self.confidence_threshold
        self._low_conf_s = 0.0 if good else self._low_conf_s + self.dt

        # 1. unconditional hazards kill from any armed state (even IDLE)
        if self.state != FireState.SAFE and (person_in_zone or hardware_safe or not comms_ok):
            self.state = FireState.SAFE
            return self.state

        if self.state in (FireState.SAFE, FireState.IDLE):
            return self.state  # other guards only apply once searching/engaging

        # 2. engagement guards: once a target is being worked, losing range / sector /
        #    confidence is a hard ABORT -> SAFE (sticky). In SEARCH we are still
        #    looking, so these do not apply — the machine simply keeps scanning.
        committed = self.state in (FireState.TRACK, FireState.AIM, FireState.FIRE)
        if committed:
            out_of_range = range_m is None or range_m > self.max_range_m
            out_of_sector = abs(target_bearing_deg) > self.allowed_sector_half_deg
            lost = self._low_conf_s > self.abort_low_conf_s
            if out_of_range or out_of_sector or lost:
                self.state = FireState.SAFE
                return self.state

        # 3. normal progression SEARCH -> TRACK -> AIM -> FIRE -> TRACK
        engageable = (
            good
            and range_m is not None
            and range_m <= self.max_range_m
            and abs(target_bearing_deg) <= self.allowed_sector_half_deg
        )

        if self.state == FireState.SEARCH:
            if engageable:
                self.state = FireState.TRACK
        elif self.state == FireState.TRACK:
            if engageable:
                self.state = FireState.AIM
            # else coast in TRACK (abort above if the loss persists)
        elif self.state == FireState.AIM:
            if engageable:
                in_window = abs(aim_error_deg) <= self.gimbal_tolerance_deg
                if in_window and fire_time_reached and solution_converged:
                    self.state = FireState.FIRE
                    self._fired_this_frame = True
            # else coast in AIM
        elif self.state == FireState.FIRE:
            self.state = FireState.TRACK  # one shot per FIRE entry, then re-engage

        return self.state

    @property
    def should_fire(self) -> bool:
        """True only on the frame the machine enters FIRE (rising edge)."""
        return self._fired_this_frame

    @property
    def time_low_confidence_s(self) -> float:
        return self._low_conf_s
