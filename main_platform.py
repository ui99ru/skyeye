"""Branch A entry point — live observer platform pipeline skeleton.

Wires the interfaces into one loop and logs every frame in the telemetry
contract (base per-track schema + branch-A extension columns):

    stub-source -> stub-detector -> (trivial geometry 'algorithm') -> stub-actuator -> log

The 'algorithm' here is a placeholder: back-project the detected centroid to a
world point and steer the mount at it. The real perception/Kalman/state-machine
stack (skyeye.platform.control) replaces this without touching the seam.

Run directly to produce ``runs/stub.csv`` and verify it round-trips through
replay:

    python main_platform.py
"""

from __future__ import annotations

from pathlib import Path

from skyeye.core.geometry import CameraModel, world_to_angles
from skyeye.core.stubs import (
    StubActuator,
    StubDetector,
    StubRangeFinder,
    StubSensor,
    fake_target_world,
)
from skyeye.core.telemetry import TelemetryWriter, TrackRecord, read_run
from skyeye.params import load_params
from skyeye.platform.telemetry import PLATFORM_EXTRA_COLUMNS


def run_stub_pipeline(steps: int, out_path: str | Path) -> Path:
    """Run the stub loop for ``steps`` frames, logging to ``out_path``."""
    params = load_params()
    cam = CameraModel.from_fov(
        width=int(params.value("camera_width_px")),
        height=int(params.value("camera_height_px")),
        hfov_deg=float(params.value("camera_fov_deg")),
    )
    fps = float(params.value("camera_fps"))

    sensor = StubSensor(cam, fps)
    detector = StubDetector(cam)
    ranger = StubRangeFinder(range_m=30.0)
    actuator = StubActuator()

    out_path = Path(out_path)
    with TelemetryWriter(out_path, extra_columns=PLATFORM_EXTRA_COLUMNS) as log:
        for k in range(steps):
            frame = sensor.read()
            detections = detector.detect(frame)
            pan_actual, tilt_actual = actuator.state()

            rec = TrackRecord(frame_idx=k, t_ms=frame.timestamp_ms,
                              n_tracks=1 if detections else 0)
            extra = {
                "pan_cmd": None, "pan_actual": pan_actual,
                "tilt_cmd": None, "tilt_actual": tilt_actual,
                "range_m": None, "range_source": None, "state": "SEARCH",
            }

            if detections:
                det = detections[0]
                rng = ranger.range()
                world = fake_target_world(det, rng, pan_actual, tilt_actual, cam)
                pan_cmd, tilt_cmd, _ = world_to_angles(world)
                actuator.command(pan_cmd, tilt_cmd)

                cx, cy = det.centroid
                _, _, bw, bh = det.bbox
                rec.track_id = 0
                rec.cx, rec.cy = cx, cy
                rec.area = bw * bh
                rec.confidence = det.confidence
                extra.update(pan_cmd=pan_cmd, tilt_cmd=tilt_cmd, range_m=rng,
                             range_source="size", state="TRACK")

            log.write(rec, **extra)

    return out_path


def main() -> None:
    out = run_stub_pipeline(steps=120, out_path="runs/stub.csv")
    rows = read_run(out)
    detected = sum(1 for r in rows if r["track_id"] is not None)
    print(f"wrote {out} : {len(rows)} frames, {detected} with detection")
    print("replay round-trip OK" if len(rows) == 120 else "replay MISMATCH")


if __name__ == "__main__":
    main()
