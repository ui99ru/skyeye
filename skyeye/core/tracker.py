"""Multi-object tracker — nearest-neighbour + Hungarian (change-order v2, C4).

Critical for branch B (a flock of swifts in frame). A learning-grade baseline:
associate detections to existing tracks by gated nearest-neighbour, solved
optimally per frame with the Hungarian algorithm
(``scipy.optimize.linear_sum_assignment``); birth of new tracks for unmatched
detections, death for tracks unseen too long. Track ids are stable and
monotonic.

This is the own-baseline step the change-order calls for (section 9.1); the same
clips can later be run through TRex / idtracker.ai and compared for ID
robustness through crossings. Prediction is constant-velocity here; the
maneuvering IMM (C5) plugs in as a per-track predictor later.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from skyeye.core.datatypes import Detection, Track


class MultiObjectTracker:
    """Gated nearest-neighbour multi-object tracker.

    * ``max_distance`` — association gate in pixels.
    * ``max_age`` — frames a track survives unmatched before deletion.
    * ``min_hits`` — matched frames before a track is *confirmed* (reported).
    """

    def __init__(self, *, max_distance: float = 50.0, max_age: int = 10, min_hits: int = 3):
        self.max_distance = float(max_distance)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self._tracks: list[Track] = []
        self._next_id = 0

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance one frame; return the confirmed tracks seen this frame."""
        matches, unmatched_tracks, unmatched_dets = self._associate(detections)

        for ti, di in matches:
            self._update_track(self._tracks[ti], detections[di])
        for ti in unmatched_tracks:
            t = self._tracks[ti]
            t.time_since_update += 1
            t.age += 1
        for di in unmatched_dets:
            self._spawn(detections[di])

        # death
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]

        return [t for t in self._tracks if t.confirmed and t.time_since_update == 0]

    # --- internals ------------------------------------------------------------

    def _associate(self, detections: list[Detection]):
        n_t, n_d = len(self._tracks), len(detections)
        if n_t == 0 or n_d == 0:
            return [], list(range(n_t)), list(range(n_d))

        cost = np.empty((n_t, n_d))
        for ti, t in enumerate(self._tracks):
            px, py = t.predicted_centroid()
            for di, d in enumerate(detections):
                dx, dy = d.centroid
                cost[ti, di] = np.hypot(px - dx, py - dy)

        rows, cols = linear_sum_assignment(cost)
        matches, matched_t, matched_d = [], set(), set()
        for ti, di in zip(rows, cols, strict=True):
            if cost[ti, di] <= self.max_distance:  # gate
                matches.append((ti, di))
                matched_t.add(ti)
                matched_d.add(di)
        unmatched_tracks = [ti for ti in range(n_t) if ti not in matched_t]
        unmatched_dets = [di for di in range(n_d) if di not in matched_d]
        return matches, unmatched_tracks, unmatched_dets

    def _update_track(self, t: Track, d: Detection) -> None:
        cx, cy = d.centroid
        t.vx, t.vy = cx - t.cx, cy - t.cy
        t.cx, t.cy = cx, cy
        t.bbox = d.bbox
        t.hits += 1
        t.age += 1
        t.time_since_update = 0
        if t.hits >= self.min_hits:
            t.confirmed = True

    def _spawn(self, d: Detection) -> None:
        cx, cy = d.centroid
        self._tracks.append(Track(id=self._next_id, cx=cx, cy=cy, bbox=d.bbox,
                                  confirmed=self.min_hits <= 1))
        self._next_id += 1
