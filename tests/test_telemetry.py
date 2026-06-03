"""Telemetry contract round-trip (change-order v2 section 6).

A row written to CSV and read back must come out unchanged; the header must be
the base schema plus any declared extension columns; undeclared extras raise.
"""

import pytest

from skyeye.core.telemetry import BASE_COLUMNS, TelemetryWriter, TrackRecord, read_run

PLATFORM_EXTRA = ["pan_cmd", "pan_actual", "tilt_cmd", "tilt_actual",
                  "range_m", "range_source", "state"]


def test_header_is_base_plus_extra(tmp_path):
    path = tmp_path / "run.csv"
    with TelemetryWriter(path, extra_columns=["state"]) as w:
        w.write(TrackRecord(frame_idx=0), state="SEARCH")
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == [*BASE_COLUMNS, "state"]


def test_base_only_roundtrip(tmp_path):
    path = tmp_path / "run.csv"
    with TelemetryWriter(path) as w:
        w.write(TrackRecord(frame_idx=2, t_ms=33.4, track_id=1, cx=900.0, cy=500.0,
                            vx=2.0, vy=-1.0, area=840.0, confidence=0.91, n_tracks=3))
    row = read_run(path)[0]
    assert row == {
        "frame_idx": 2, "t_ms": 33.4, "track_id": 1, "cx": 900.0, "cy": 500.0,
        "vx": 2.0, "vy": -1.0, "area": 840.0, "confidence": 0.91, "n_tracks": 3,
    }


def test_extension_roundtrip_and_none(tmp_path):
    path = tmp_path / "run.csv"
    with TelemetryWriter(path, extra_columns=PLATFORM_EXTRA) as w:
        # a tracked frame
        w.write(TrackRecord(frame_idx=0, t_ms=16.7, track_id=0, cx=960.0, cy=540.0,
                            area=900.0, confidence=0.8, n_tracks=1),
                pan_cmd=0.04, pan_actual=0.039, tilt_cmd=0.01, tilt_actual=0.009,
                range_m=30.0, range_source="lidar", state="TRACK")
        # a no-detection frame: optionals stay None
        w.write(TrackRecord(frame_idx=1, t_ms=33.4, n_tracks=0),
                pan_actual=0.0, tilt_actual=0.0, state="SEARCH")
    rows = read_run(path)
    assert rows[0]["track_id"] == 0
    assert rows[0]["range_source"] == "lidar"
    assert rows[0]["state"] == "TRACK"
    assert rows[1]["track_id"] is None       # empty -> None
    assert rows[1]["cx"] is None
    assert rows[1]["range_m"] is None
    assert rows[1]["state"] == "SEARCH"


def test_undeclared_extra_raises(tmp_path):
    path = tmp_path / "run.csv"
    with TelemetryWriter(path, extra_columns=["state"]) as w:
        with pytest.raises(KeyError):
            w.write(TrackRecord(frame_idx=0), state="TRACK", range_m=30.0)
