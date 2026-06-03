"""Interception economics (brief 12.2)."""

import pytest

from skyeye.analysis.interception_economics import (
    Sensor,
    cost_exchange_ratio,
    expected_campaign_cost,
    expected_shots_to_kill,
    is_economical,
    optimal_sensor_allocation,
)


def test_expected_shots():
    assert expected_shots_to_kill(1.0) == 1.0
    assert expected_shots_to_kill(0.5) == 2.0
    with pytest.raises(ValueError):
        expected_shots_to_kill(0.0)


def test_expensive_interceptor_vs_cheap_threat_is_uneconomical():
    # $1M missile vs $1k drone — the cost-asymmetry the brief warns about
    ratio = cost_exchange_ratio(1_000_000, 1_000, p_kill=1.0)
    assert ratio == 1000.0
    assert not is_economical(1_000_000, 1_000)


def test_cheap_interceptor_vs_costly_threat_is_economical():
    assert is_economical(500.0, 50_000.0)
    assert cost_exchange_ratio(500.0, 50_000.0) < 1.0


def test_low_pkill_raises_cost():
    # halving p_kill doubles expected interceptor spend
    assert cost_exchange_ratio(1000, 1000, p_kill=0.5) == 2.0


def test_campaign_cost():
    c = expected_campaign_cost(10, 1_000_000, 1_000, p_kill=0.5)
    assert c.interceptor_total == 10 * 1_000_000 * 2
    assert c.threat_total == 10_000
    assert c.economical is False


def test_sensor_allocation_maximises_coverage_under_budget():
    sensors = [
        Sensor("A", cost=10.0, coverage=5.0),
        Sensor("B", cost=10.0, coverage=8.0),
        Sensor("C", cost=10.0, coverage=3.0),
    ]
    out = optimal_sensor_allocation(budget=20.0, sensors=sensors)
    assert set(out["chosen"]) == {"A", "B"}        # best two by coverage within budget
    assert out["total_coverage"] == 13.0
    assert out["total_cost"] == 20.0


def test_sensor_allocation_respects_budget():
    sensors = [Sensor("big", cost=100.0, coverage=99.0), Sensor("small", cost=5.0, coverage=4.0)]
    out = optimal_sensor_allocation(budget=10.0, sensors=sensors)
    assert out["chosen"] == ["small"]              # can't afford "big"
