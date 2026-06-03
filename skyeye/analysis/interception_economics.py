"""Interception economics — the cost-asymmetry of drone defence (brief 12.2).

Pure analytic model, decoupled from the platform. The central puzzle of modern
counter-drone work is the **cost-exchange ratio**: a cheap threat can force an
expensive response. This module quantifies when active interception is
economically losing, and when detection + passive measures dominate — exactly
the intersection SkyEye's observe-only stance is built on.
"""

from __future__ import annotations

from dataclasses import dataclass


def expected_shots_to_kill(p_kill: float) -> float:
    """Expected interceptors fired to defeat one threat (geometric, indep. shots)."""
    if not 0.0 < p_kill <= 1.0:
        raise ValueError("p_kill must be in (0, 1]")
    return 1.0 / p_kill


def cost_exchange_ratio(interceptor_cost: float, threat_cost: float, *,
                        p_kill: float = 1.0) -> float:
    """Cost to defeat one threat / cost of the threat.

    > 1 means you spend more defeating the threat than it cost to field — the
    losing side of the asymmetry.
    """
    spend = interceptor_cost * expected_shots_to_kill(p_kill)
    return spend / threat_cost


def is_economical(interceptor_cost: float, threat_cost: float, *, p_kill: float = 1.0) -> bool:
    """True when active interception costs no more than the threat (ratio <= 1)."""
    return cost_exchange_ratio(interceptor_cost, threat_cost, p_kill=p_kill) <= 1.0


@dataclass
class CampaignCost:
    n_threats: int
    interceptor_total: float
    threat_total: float
    exchange_ratio: float
    economical: bool


def expected_campaign_cost(n_threats: int, interceptor_cost: float, threat_cost: float,
                           *, p_kill: float = 1.0) -> CampaignCost:
    """Expected total spend to defeat ``n_threats`` vs the threats' total cost."""
    interceptor_total = n_threats * interceptor_cost * expected_shots_to_kill(p_kill)
    threat_total = n_threats * threat_cost
    return CampaignCost(
        n_threats=n_threats,
        interceptor_total=interceptor_total,
        threat_total=threat_total,
        exchange_ratio=interceptor_total / threat_total,
        economical=interceptor_total <= threat_total,
    )


@dataclass
class Sensor:
    name: str
    cost: float
    coverage: float   # arbitrary coverage units (area, arc, prob.)


def optimal_sensor_allocation(budget: float, sensors: list[Sensor]) -> dict:
    """Pick sensors maximising coverage under ``budget`` (0/1 knapsack, exact DP).

    Costs are scaled to integer cents for the DP, so fractional costs are fine.
    Returns the chosen sensors, total coverage and total cost.
    """
    scale = 100
    cap = int(round(budget * scale))
    items = [(int(round(s.cost * scale)), s.coverage, s) for s in sensors]
    # dp[c] = (best_coverage, chosen_indices) achievable with cost <= c
    dp = [(0.0, ()) for _ in range(cap + 1)]
    for idx, (w, cov, _) in enumerate(items):
        if w > cap:
            continue
        for c in range(cap, w - 1, -1):
            cand_cov = dp[c - w][0] + cov
            if cand_cov > dp[c][0]:
                dp[c] = (cand_cov, dp[c - w][1] + (idx,))
    best_cov, chosen_idx = max(dp, key=lambda x: x[0])
    chosen = [items[i][2] for i in chosen_idx]
    return {
        "chosen": [s.name for s in chosen],
        "total_coverage": best_cov,
        "total_cost": sum(s.cost for s in chosen),
    }
