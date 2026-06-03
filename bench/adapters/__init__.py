"""Adapters: reference-tracker output -> the common track format.

Each reference tracker emits its own files; an adapter here converts them to a
list of ``(frame_idx, track_id, cx, cy)`` tuples so ``bench.compare`` can score
them against SkyEye on the same clip.
"""
