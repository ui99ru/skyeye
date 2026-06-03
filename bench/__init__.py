"""Benchmark harness — compare SkyEye tracking against reference trackers.

Tools (TRex, idtracker.ai, BirdNET) live in a separate environment; this package
holds only the comparison code. The contract is a common track format
(``(frame_idx, track_id, cx, cy)``), so any reference tracker is compared by
writing an adapter that emits that format.
"""
