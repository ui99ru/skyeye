"""SkyEye — passive optical observation, multi-branch (change-order v2).

A shared ``core`` (interfaces, detection, multi-object tracking, Kalman,
geometry, telemetry) feeds two branches:

* ``platform`` — branch A: live real-time camera-pointing observer (brief v3.0).
* ``swifts``   — branch B: offline swift video + audio analysis.

Plus ``simulation`` (sim backends behind the core interfaces) and ``analysis``
(pursuit dynamics, interception economics, swift flight) on simulated/recorded
data. Control code depends only on the Protocols in ``skyeye.core.interfaces``.
"""

__version__ = "0.1.0"
