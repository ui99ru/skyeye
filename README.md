# SkyEye

Passive optical pan-tilt platform: **detect → track → classify → range → alert**
aerial objects within line of sight. Observation only — no actuation against the
target. See [analytics/tracking_platform_brief.md](analytics/tracking_platform_brief.md)
(brief v3.0) and [analytics/implementation_plan.md](analytics/implementation_plan.md).

## Status: Phase 0 — Foundation

The load-bearing layer the sim↔real loop hangs off:

| Piece | Module |
|---|---|
| Coordinate frames + transforms (world ENU / platform angles / image px) | [tracker/geometry.py](tracker/geometry.py) |
| Hardware-agnostic contracts (Sensor / Detector / RangeFinder / Actuator) | [tracker/interfaces.py](tracker/interfaces.py) |
| Telemetry CSV contract (write + replay) | [tracker/telemetry/](tracker/telemetry/) |
| Parameter journal (`assumed` → `measured`) | [params.yaml](params.yaml), [tracker/params.py](tracker/params.py) |
| Stub pipeline (sensor → detector → algo → actuator → log) | [tracker/main.py](tracker/main.py) |

Sim and hardware are swappable implementations behind the four Protocols; the
control algorithm never imports a concrete class. Coordinate conventions live in
exactly one module, guarded by round-trip tests.

## Setup

Built on **Python 3.11** (not 3.13 — compiled CV/ML wheels lag the newest
interpreter).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
.venv\Scripts\python.exe -m pytest          # geometry + telemetry + interface tests
.venv\Scripts\python.exe -m tracker.main     # stub pipeline -> runs/stub.csv, replay round-trip
.venv\Scripts\ruff.exe check tracker tests   # lint
```

## Layout

```
tracker/
├── interfaces.py     # Sensor / Detector / RangeFinder / Actuator (the seam)
├── datatypes.py      # Frame, Detection
├── geometry.py       # 3 frames + transforms
├── params.py         # params.yaml loader
├── stubs.py          # Phase-0 stand-ins for the four interfaces
├── perception/       # Phase 2: detector, tracker, range_finder
├── prediction/       # Phase 1: kalman
├── control/          # Phase 1: gimbal (visual servoing), state_machine
├── alerting/         # notifier
├── simulation/       # Phase 1: drone_sim, sensor_sim, platform_sim, visualizer
├── analysis/         # decoupled: pursuit_dynamics, interception_economics
├── telemetry/        # logger (CSV write) + replay (read)
└── main.py           # pipeline skeleton
```

## Next

Phase 1, iteration **S1** — `simulation/drone_sim.py` (three target profiles,
Dubins-style trajectories). Then **S2** sensor model: target flies, projects to
the frame, pixel size per distance — the "free hour" that decides feasibility
before any hardware purchase.
