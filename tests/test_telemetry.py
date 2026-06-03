"""Telemetry contract round-trip (plan section 0.3 DoD).

A record written to CSV and read back must come out unchanged, and the header
must match the frozen column schema.
"""

from skyeye.core.telemetry import CSV_COLUMNS, TelemetryLogger, TelemetryRecord, read_run


def test_header_matches_schema(tmp_path):
    path = tmp_path / "run.csv"
    with TelemetryLogger(path) as log:
        log.write(TelemetryRecord(timestamp_ms=0.0))
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == CSV_COLUMNS


def test_record_roundtrip(tmp_path):
    path = tmp_path / "run.csv"
    records = [
        # full detection frame
        TelemetryRecord(
            timestamp_ms=16.7,
            detected=True,
            obj_class="drone",
            confidence=0.91,
            bbox_x=900.0, bbox_y=500.0, bbox_w=30.0, bbox_h=28.0,
            range_m=30.0, range_source="lidar",
            world_x=1.2, world_y=29.9, world_z=0.5,
            kalman_x=1.1, kalman_y=29.8, kalman_z=0.5,
            kalman_vx=2.0, kalman_vy=0.0, kalman_vz=0.1,
            pan_cmd=0.04, tilt_cmd=0.016,
            pan_actual=0.039, tilt_actual=0.015,
            state="TRACK", alert_raised=True,
        ),
        # no-detection frame: optionals stay None
        TelemetryRecord(timestamp_ms=33.4, detected=False, state="SEARCH"),
    ]
    with TelemetryLogger(path) as log:
        for r in records:
            log.write(r)

    loaded = read_run(path)
    assert loaded == records  # dataclass equality across all 25 fields


def test_none_optionals_become_none(tmp_path):
    path = tmp_path / "run.csv"
    with TelemetryLogger(path) as log:
        log.write(TelemetryRecord(timestamp_ms=1.0, detected=False))
    rec = read_run(path)[0]
    assert rec.range_m is None
    assert rec.obj_class is None
    assert rec.detected is False
    assert rec.alert_raised is False
