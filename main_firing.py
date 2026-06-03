"""Branch C entry point — one logged active-engagement run (turret brief 2.1).

Runs a single engagement against a Cruise Wing crossing at 30 m, logging every
frame in the telemetry contract (base per-track + branch-A platform + branch-C
firing columns) and writing the per-run JSON metadata sidecar (brief §10).

    python main_firing.py

Everything here is simulation for research on a closed range (brief §19); the
fire-control machine carries a hard person-in-zone -> ABORT fail-safe.
"""

from __future__ import annotations

from pathlib import Path

from skyeye.core.telemetry import TelemetryWriter
from skyeye.firing.engagement import run_engagement
from skyeye.firing.telemetry import FIRING_EXTRA_COLUMNS, RunMeta
from skyeye.params import load_params
from skyeye.platform.telemetry import PLATFORM_EXTRA_COLUMNS
from skyeye.simulation.target_sim import CRUISE_WING


def run_logged_engagement(out_path: str | Path, *, distance_m: float = 30.0) -> Path:
    """Run one engagement, logging frames to ``out_path`` and a meta JSON beside it."""
    params = load_params()
    out_path = Path(out_path)
    columns = PLATFORM_EXTRA_COLUMNS + FIRING_EXTRA_COLUMNS
    with TelemetryWriter(out_path, extra_columns=columns) as log:
        result = run_engagement(CRUISE_WING, closest_m=distance_m, noise=True,
                                params=params, log=log)
    RunMeta(
        target_profile=CRUISE_WING.name,
        distance_m=distance_m,
        hits=result.hits,
        shots=result.shots,
        notes="single-shot sim engagement",
    ).write(out_path)
    return out_path


def main() -> None:
    out = run_logged_engagement("runs/firing.csv")
    print(f"wrote {out} and {out.with_name(out.stem + '_meta.json')}")


if __name__ == "__main__":
    main()
