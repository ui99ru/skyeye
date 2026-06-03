"""Phase 0 pipeline skeleton.

Wires the four interfaces into one loop and logs every frame in the telemetry
contract:

    stub-sensor -> stub-detector -> (trivial geometry 'algorithm') -> stub-actuator -> log

The 'algorithm' here is a placeholder: back-project the detected centroid to a
world point and steer the mount at it. The real perception/Kalman/state-machine
stack replaces this in Phases 1-3 without touching the interface seam.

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
from skyeye.core.telemetry import TelemetryLogger, TelemetryRecord, read_run
from skyeye.params import load_params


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
    with TelemetryLogger(out_path) as log:
        for _ in range(steps):
            frame = sensor.read()
            detections = detector.detect(frame)
            pan_actual, tilt_actual = actuator.state()

            rec = TelemetryRecord(timestamp_ms=frame.timestamp_ms, state="SEARCH")

            if detections:
                det = detections[0]
                rng = ranger.range()
                world = fake_target_world(det, rng, pan_actual, tilt_actual, cam)
                pan_cmd, tilt_cmd, _ = world_to_angles(world)
                actuator.command(pan_cmd, tilt_cmd)

                bx, by, bw, bh = det.bbox
                rec.detected = True
                rec.obj_class = det.class_name
                rec.confidence = det.confidence
                rec.bbox_x, rec.bbox_y, rec.bbox_w, rec.bbox_h = bx, by, bw, bh
                rec.range_m = rng
                rec.range_source = "size"
                rec.world_x, rec.world_y, rec.world_z = (float(world[0]), float(world[1]),
                                                         float(world[2]))
                rec.pan_cmd, rec.tilt_cmd = pan_cmd, tilt_cmd
                rec.state = "TRACK"

            rec.pan_actual, rec.tilt_actual = pan_actual, tilt_actual
            log.write(rec)

    return out_path


def main() -> None:
    out = run_stub_pipeline(steps=120, out_path="runs/stub.csv")
    records = read_run(out)
    detected = sum(1 for r in records if r.detected)
    print(f"wrote {out} : {len(records)} frames, {detected} with detection")
    print("replay round-trip OK" if len(records) == 120 else "replay MISMATCH")


if __name__ == "__main__":
    main()
