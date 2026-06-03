"""Engagement loop, hit-probability matrix, telemetry (brief §10, §11).

Absolute hit rates depend on the still-assumed §7 budget, so the empirical
assertions check structure (a clean shot lands with no noise; the rangefinder
helps) rather than meeting the aspirational §11 targets. ``test_passive_branch_*``
guards that branch A is untouched.
"""

import csv
import json

from skyeye.core.telemetry import BASE_COLUMNS, TelemetryWriter
from skyeye.firing.engagement import (
    SECTION_11_TARGETS,
    hit_probability_sweep,
    run_engagement,
)
from skyeye.firing.telemetry import FIRING_EXTRA_COLUMNS, RunMeta
from skyeye.platform.control import run_closed_loop
from skyeye.platform.telemetry import PLATFORM_EXTRA_COLUMNS
from skyeye.simulation.target_sim import CRUISE_WING


def test_noise_off_engagement_hits():
    r = run_engagement(CRUISE_WING, closest_m=30.0, noise=False)
    assert r.fired and r.shots == 1
    assert r.hit
    assert r.miss_distance_m is not None and r.miss_distance_m < 0.425


def test_rangefinder_helps_empirically():
    def rate(with_rf):
        hits = sum(run_engagement(CRUISE_WING, closest_m=20.0, noise=True, seed=s,
                                  with_rangefinder=with_rf).hit for s in range(20))
        return hits
    assert rate(True) >= rate(False)


def test_telemetry_columns_and_meta(tmp_path):
    csv_path = tmp_path / "run.csv"
    columns = PLATFORM_EXTRA_COLUMNS + FIRING_EXTRA_COLUMNS
    with TelemetryWriter(csv_path, extra_columns=columns) as log:
        result = run_engagement(CRUISE_WING, closest_m=30.0, noise=True, seed=0, log=log)
    with csv_path.open() as fh:
        header = next(csv.reader(fh))
    assert header == BASE_COLUMNS + PLATFORM_EXTRA_COLUMNS + FIRING_EXTRA_COLUMNS

    meta_path = RunMeta(target_profile=CRUISE_WING.name, distance_m=30.0,
                        hits=result.hits, shots=result.shots).write(csv_path)
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["target_profile"] == CRUISE_WING.name
    assert meta["shots"] == result.shots and meta["hits"] == result.hits
    assert meta["date"]


def test_hit_probability_sweep_reports_section_11():
    cells = hit_probability_sweep([CRUISE_WING], [30.0], n_runs=3)
    assert len(cells) == 1
    cell = cells[0]
    assert cell.target == SECTION_11_TARGETS[30.0]["cruise_wing"]
    assert 0.0 <= cell.p_hit <= 1.0
    assert 0.0 <= cell.empirical_hit_rate <= 1.0
    assert cell.passed == (cell.p_hit >= cell.target)


def test_passive_branch_untouched():
    # branch A still tracks cleanly — the firing branch is purely additive
    r = run_closed_loop(CRUISE_WING, closest_m=30.0, noise=False)
    assert r.in_frame_fraction > 0.8
