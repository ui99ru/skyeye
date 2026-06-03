"""Multi-object tracker — Hungarian association + per-track IMM (change-order v2).

Critical for branch B (a flock of swifts in frame). Each track carries its own
``IMMFilter`` (coordinated-turn IMM, see ``core.kalman``), which gives:

* **Smoothing** — track position/velocity come from the filter, not the raw
  (jittery) detection centroid, so flight metrics (speed, turn rate) are honest.
* **Prediction** — association gates around the *predicted* next position, not
  the last one, which is more robust through crossings.
* **Coasting** — when a track has no detection (brief dropout / a disturbed
  frame the detector rejected), the filter predicts it forward so the track
  keeps following the target instead of freezing, surviving up to ``max_age``
  frames before deletion.

Association is gated nearest-neighbour solved per frame with the Hungarian
algorithm (``scipy.optimize.linear_sum_assignment``); track ids are stable and
monotonic. This is the own-baseline (change-order 9.1); the same clips can later
be compared against TRex / idtracker.ai for ID robustness.

Velocity convention: ``Track.vx, vy`` are px/frame (the IMM estimate, px/s,
scaled by ``dt``), matching downstream consumers (flight, fusion).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from skyeye.core.datatypes import Detection, Track
from skyeye.core.kalman import IMMFilter


class MultiObjectTracker:
    """Gated nearest-neighbour MOT with a per-track coordinated-turn IMM.

    * ``max_distance`` — association gate in pixels.
    * ``max_age`` — frames a track survives unmatched (coasting) before deletion
      (default 30 ≈ 1 s @30 fps; raised from 10 after benchmarking against
      Norfair, which fragments less by coasting longer — see bench/tune_max_age).
    * ``min_hits`` — matched frames before a track is *confirmed* (reported).
    * ``dt`` — seconds per frame (drives the IMM); ``meas_std`` / ``process_std``
      / ``ct_process_std`` / ``turn_rate_dps`` tune the filter.
    """

    def __init__(
        self,
        *,
        dt: float = 1.0 / 30.0,
        max_distance: float = 50.0,
        max_age: int = 30,
        min_hits: int = 3,
        meas_std: float = 3.0,
        process_std: float = 20.0,
        ct_process_std: float = 40.0,
        turn_rate_dps: float = 60.0,
    ):
        self.dt = float(dt)
        self.max_distance = float(max_distance)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self._imm_kwargs = dict(turn_rate_dps=turn_rate_dps, process_std=process_std,
                                ct_process_std=ct_process_std, meas_std=meas_std)
        self._tracks: list[Track] = []
        self._filters: dict[int, IMMFilter] = {}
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
            self._coast(self._tracks[ti])
        for di in unmatched_dets:
            self._spawn(detections[di])

        # death — drop tracks (and their filters) unseen for too long
        survivors = []
        for t in self._tracks:
            if t.time_since_update <= self.max_age:
                survivors.append(t)
            else:
                self._filters.pop(t.id, None)
        self._tracks = survivors

        return [t for t in self._tracks if t.confirmed and t.time_since_update == 0]

    # --- internals ------------------------------------------------------------

    def _associate(self, detections: list[Detection]):
        n_t, n_d = len(self._tracks), len(detections)
        if n_t == 0 or n_d == 0:
            return [], list(range(n_t)), list(range(n_d))

        cost = np.empty((n_t, n_d))
        for ti, t in enumerate(self._tracks):
            px, py = t.predicted_centroid()  # IMM one-step prediction (px/frame)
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

    def _refresh(self, t: Track) -> None:
        """Pull the smoothed estimate out of the track's filter."""
        f = self._filters[t.id]
        pos, vel = f.position, f.velocity
        t.cx, t.cy = float(pos[0]), float(pos[1])
        t.vx, t.vy = float(vel[0] * self.dt), float(vel[1] * self.dt)  # px/s -> px/frame

    def _recenter_bbox(self, t: Track, w: float, h: float) -> None:
        t.bbox = (t.cx - w / 2.0, t.cy - h / 2.0, w, h)

    def _update_track(self, t: Track, d: Detection) -> None:
        cx, cy = d.centroid
        self._filters[t.id].step(np.array([cx, cy]))   # predict + correct
        self._refresh(t)
        _, _, w, h = d.bbox
        self._recenter_bbox(t, w, h)
        t.hits += 1
        t.age += 1
        t.time_since_update = 0
        if t.hits >= self.min_hits:
            t.confirmed = True

    def _coast(self, t: Track) -> None:
        self._filters[t.id].step(None)                 # predict only (coast)
        self._refresh(t)
        _, _, w, h = t.bbox
        self._recenter_bbox(t, w, h)
        t.age += 1
        t.time_since_update += 1

    def _spawn(self, d: Detection) -> None:
        cx, cy = d.centroid
        f = IMMFilter(self.dt, **self._imm_kwargs)
        f.step(np.array([cx, cy]))
        _, _, w, h = d.bbox
        tid = self._next_id
        track = Track(id=tid, cx=cx, cy=cy, bbox=(cx - w / 2.0, cy - h / 2.0, w, h),
                      confirmed=self.min_hits <= 1)
        self._filters[tid] = f
        self._tracks.append(track)
        self._next_id += 1
