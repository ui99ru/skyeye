"""SkyEye — passive optical pan-tilt tracking platform.

Phase 0 foundation: coordinate geometry, hardware-agnostic interfaces,
telemetry contract, parameter journal. The control algorithm depends only
on the Protocols in ``tracker.interfaces``; sim and hardware are swappable
implementations behind them.
"""

__version__ = "0.1.0"
