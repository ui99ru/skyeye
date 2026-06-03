"""Prediction: smoothing + lead-point aiming.

Phase 1 (iteration S4):
* ``kalman.py`` — Kalman filter (constant-velocity -> constant-acceleration),
  world-frame and image-frame variants; predicts target at t + chain latency.
"""
