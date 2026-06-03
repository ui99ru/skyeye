"""Shared core used by both branches (change-order v2).

Source-agnostic building blocks: interfaces, data types, geometry, detection,
multi-object tracking, Kalman prediction, telemetry. Neither branch's specifics
(camera pointing, rangefinder, audio) live here — only what both the live
platform (branch A) and the offline swift analysis (branch B) call.
"""
