"""Branch A — live observer platform (real-time).

The pan-tilt camera-pointing platform from brief v3.0: live camera source,
rangefinder, gimbal guidance (PBVS/IBVS), lead-aiming estimator, state machine,
and the real-time tracking loop. "Aiming" here means pointing the camera/sensor
at the target to keep it in frame — observation only, no actuation against it.

Uses the shared ``skyeye.core``; the simulation backends in ``skyeye.simulation``
stand in for hardware behind the same interfaces.
"""
