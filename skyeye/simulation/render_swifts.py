"""Render a swift flock clip with erratic, swift-like flight (branch B input).

Used to *show our detection system actually working*: this renders a sky with
several dark swift silhouettes doing fast, darting, banking flight (grounded in the
project's swift findings — ~6 birds/frame, tight erratic turns), then the real
``MOG2Detector`` + ``MultiObjectTracker`` (the same classes that ran on real swift
clips) are run over it to box and ID them.

Image-plane animation (not the world-frame ``target_sim``): for a detection demo we
only need believable moving blobs on a static sky, so each swift wanders in pixels
with a random-walk heading + occasional sharp banks, the silhouette rolling into
the turn. Deterministic given ``seed``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, pi, sin
from pathlib import Path

import cv2
import numpy as np

from skyeye.simulation.render_clip import _sky_background


@dataclass
class _Swift:
    x: float
    y: float
    heading: float
    speed: float          # px/s
    size: float           # px wingspan
    turn: float = 0.0     # current turn rate (rad/s) -> bank
    burst: float = 0.0    # seconds left of a darting burst
    rng: np.random.Generator = field(default=None)

    def update(self, dt, w, h):
        # erratic flight: random-walk heading + occasional sharp banking bursts
        if self.burst > 0:
            self.burst -= dt
        elif self.rng.random() < 0.04:
            self.burst = 0.15 + self.rng.random() * 0.35
            self.turn = self.rng.choice([-1.0, 1.0]) * (4.0 + self.rng.random() * 6.0)
        else:
            self.turn += (self.rng.normal(0, 2.0) - self.turn) * dt * 3.0
        self.heading += self.turn * dt
        # steer back toward the frame when near an edge
        m = 0.12
        if self.x < w * m or self.x > w * (1 - m) or self.y < h * m or self.y > h * (1 - m):
            to_c = np.arctan2(h / 2 - self.y, w / 2 - self.x)
            self.heading += np.clip(((to_c - self.heading + pi) % (2 * pi)) - pi, -1, 1) * dt * 3.0
        sp = self.speed * (1.7 if self.burst > 0 else 1.0)
        self.x += cos(self.heading) * sp * dt
        self.y += sin(self.heading) * sp * dt


def _draw_swift(img, sw: _Swift):
    """Dark swift silhouette: short body + swept-back scythe wings, banked into turn."""
    s = sw.size
    bank = float(np.clip(sw.turn / 8.0, -1.0, 1.0))   # wings tilt with the turn
    a = np.array([cos(sw.heading), sin(sw.heading)])  # forward
    p = np.array([-a[1], a[0]])                       # left-perp
    c = np.array([sw.x, sw.y])
    colour = (30, 30, 36)

    def poly(pts):
        cv2.polylines(img, [np.array(pts, np.int32)], False, colour,
                      max(int(s * 0.10), 2), cv2.LINE_AA)

    body0 = c - a * s * 0.22
    body1 = c + a * s * 0.18
    cv2.line(img, tuple(body0.astype(int)), tuple(body1.astype(int)),
             colour, max(int(s * 0.16), 2), cv2.LINE_AA)
    # each wing: root -> swept-back tip (boomerang); bank scales the two wing spans
    for side, scale in ((1.0, 1.0 + 0.25 * bank), (-1.0, 1.0 - 0.25 * bank)):
        root = c - a * s * 0.05
        mid = root + p * side * s * 0.30 * scale - a * s * 0.12
        tip = root + p * side * s * 0.52 * scale - a * s * 0.40
        poly([root, mid, tip])


def render_swift_clip(
    out_path: str | Path = "runs/swifts.mp4",
    *,
    n_swifts: int = 6,
    width: int = 960,
    height: int = 540,
    fps: float = 30.0,
    seconds: float = 6.0,
    seed: int = 0,
) -> Path:
    """Render the flock clip; return the path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    bg = _sky_background(width, height, seed)
    flock = [
        _Swift(x=rng.uniform(0.2, 0.8) * width, y=rng.uniform(0.2, 0.7) * height,
               heading=rng.uniform(0, 2 * pi), speed=(0.18 + rng.random() * 0.12) * width,
               size=(10 + rng.random() * 10), rng=np.random.default_rng(seed + i + 1))
        for i in range(n_swifts)
    ]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))
    dt = 1.0 / fps
    for _ in range(int(seconds * fps)):
        img = np.clip(bg + rng.normal(0, 3, bg.shape), 0, 255).astype(np.uint8)
        for sw in flock:
            sw.update(dt, width, height)
            _draw_swift(img, sw)
        writer.write(img)
    writer.release()
    return out_path


if __name__ == "__main__":
    p = render_swift_clip()
    print(f"wrote {p}")
