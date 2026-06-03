"""Tracking state machine (Phase 1, iteration S5a).

Pure logic, no actuator: it consumes one detection per frame and reports the
operating state. The closed loop (S5b) drives behaviour off the state — scan in
SEARCH, run guidance in TRACK/ALERT, fall back to SEARCH after a loss.

States and transitions (brief section 5):

    STANDBY --start--> SEARCH
    SEARCH  --good detection--> TRACK   (or ALERT if class is of interest)
    TRACK/ALERT --good detection--> TRACK / ALERT   (stays, resets loss timer)
    TRACK/ALERT --no detection > lost_timeout--> LOST
    LOST    --> SEARCH   (re-scan; reacquires immediately if a detection is present)

A "good" detection is one present with confidence at or above the threshold; a
missing or low-confidence detection starts the loss timer. The platform keeps
coasting through brief dropouts until the timer exceeds ``lost_timeout_s``.
ALERT is TRACK with the alert raised — it still tracks; the alert is raised when
the tracked target's class is one of ``alert_classes``.
"""

from __future__ import annotations

from enum import StrEnum

from skyeye.core.datatypes import Detection


class TrackState(StrEnum):
    STANDBY = "STANDBY"
    SEARCH = "SEARCH"
    TRACK = "TRACK"
    ALERT = "ALERT"
    LOST = "LOST"


class StateMachine:
    """Five-state tracking supervisor."""

    def __init__(
        self,
        dt: float,
        *,
        confidence_threshold: float = 0.5,
        lost_timeout_s: float = 2.0,
        alert_classes: tuple[str, ...] = ("drone",),
    ):
        self.dt = float(dt)
        self.confidence_threshold = float(confidence_threshold)
        self.lost_timeout_s = float(lost_timeout_s)
        self.alert_classes = tuple(alert_classes)

        self.state = TrackState.STANDBY
        self._since_detection_s = 0.0

    # --- control ---------------------------------------------------------------

    def start(self) -> None:
        """Arm the supervisor: STANDBY -> SEARCH."""
        if self.state == TrackState.STANDBY:
            self.state = TrackState.SEARCH

    def update(self, detection: Detection | None) -> TrackState:
        """Advance one frame given the current detection (or ``None``)."""
        good = detection is not None and detection.confidence >= self.confidence_threshold
        self._since_detection_s = 0.0 if good else self._since_detection_s + self.dt

        if self.state == TrackState.STANDBY:
            return self.state  # wait for start()

        # a loss always re-enters SEARCH; a present detection then reacquires
        # within the same frame below
        if self.state == TrackState.LOST:
            self.state = TrackState.SEARCH

        if self.state == TrackState.SEARCH:
            if good:
                self.state = self._tracking_state_for(detection)
        elif self.state in (TrackState.TRACK, TrackState.ALERT):
            if good:
                self.state = self._tracking_state_for(detection)
            elif self._since_detection_s > self.lost_timeout_s:
                self.state = TrackState.LOST

        return self.state

    # --- views -----------------------------------------------------------------

    @property
    def alert_raised(self) -> bool:
        return self.state == TrackState.ALERT

    @property
    def is_tracking(self) -> bool:
        return self.state in (TrackState.TRACK, TrackState.ALERT)

    @property
    def time_since_detection_s(self) -> float:
        return self._since_detection_s

    # --- internals -------------------------------------------------------------

    def _tracking_state_for(self, detection: Detection | None) -> TrackState:
        if detection is not None and detection.class_name in self.alert_classes:
            return TrackState.ALERT
        return TrackState.TRACK
