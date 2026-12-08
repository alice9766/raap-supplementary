from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import math
import numpy as np

from .config import ModelConfig, SearchConfig
from .mechanism import PreparedMarkets, per_market_payment_coefficients, per_market_outcomes
from .quota import solve_increment_lp


@dataclass(frozen=True)
class CoefficientTable:
    reserve: np.ndarray
    reserve_quantile: np.ndarray
    revenue: np.ndarray
    exposure: np.ndarray
    admission: np.ndarray
    admission_rate: np.ndarray


@dataclass(frozen=True)
class Policy:
    policy_class: str  # descriptive policy identifier
    kappa: float
    reserve: float
    reserve_quantile: float
    quota: np.ndarray
    fit_objective: float
    fit_revenue: float
    fit_exposure: float
    fit_capacity: float
    quota_levels: int
    positive_upgrades: int
    no_trade: bool = False


def reserve_grid(prepared: PreparedMarkets, search: SearchConfig) -> tuple[np.ndarray, np.ndarray]:
    probs = np.linspace(0.0, search.reserve_quantile_upper, search.reserve_points)
    flat = prepared.sorted_scores.ravel()
    reserves = np.unique(np.concatenate(([0.0], np.quantile(flat, probs))))
    quantiles = np.asarray([np.mean(flat <= r) for r in reserves])
    return reserves, quantiles


def estimate_coefficients(prepared: PreparedMarkets, search: SearchConfig) -> CoefficientTable:
    reserves, quantiles = reserve_grid(prepared, search)
    m = reserves.size
    n = prepared.n_buyers
    revenue = np.empty((m, n))
    exposure = np.empty((m, n))
    admission = np.empty((m, n))
    admission_rate = np.empty(m)
    for t, reserve in enumerate(reserves):
        admitted = prepared.sorted_scores >= reserve
        revenue[t] = per_market_payment_coefficients(prepared, float(reserve)).mean(axis=0)
        exposure[t] = (prepared.sorted_exposure * admitted).mean(axis=0)
        admission[t] = admitted.mean(axis=0)
        admission_rate[t] = admitted.mean()
    return CoefficientTable(reserves, quantiles, revenue, exposure, admission, admission_rate)


def _count_levels(quota: np.ndarray, tol: float = 1e-8) -> int:
    values: list[float] = []
    for x in np.asarray(quota):
        if not any(abs(float(x) - old) <= tol for old in values):
            values.append(float(x))
    return len(values)


def _uniform_quota(net: np.ndarray, admission: np.ndarray, cfg: ModelConfig) -> np.ndarray | None:
    total_adm = float(np.sum(admission))
    if total_adm <= 1e-14 or float(np.sum(net)) <= 0:
        return None
    q = min(cfg.quota_cap, cfg.capacity / total_adm)
    if q < cfg.quota_floor - 1e-9:
        return None
    return np.full(cfg.n_buyers, q)


def candidates_for_table(table: CoefficientTable, kappa: float, liability_price: float,
                         cfg: ModelConfig, tiered: bool, policy_class: str) -> list[Policy]:
    out: list[Policy] = []
    for t, reserve in enumerate(table.reserve):
        qcoef = table.admission[t]
        if cfg.quota_floor * float(np.sum(qcoef)) > cfg.capacity + 1e-9:
            continue
        net = table.revenue[t] - float(liability_price) * table.exposure[t]
        if tiered:
            sol = solve_increment_lp(net, qcoef, cfg.capacity, cfg.quota_floor, cfg.quota_cap)
            quota = sol.quota
            levels = sol.quota_levels
            upgrades = sol.positive_upgrades
        else:
            quota = _uniform_quota(net, qcoef, cfg)
            if quota is None:
                continue
            levels = 1
            upgrades = int(quota[0] > cfg.quota_floor + 1e-9)
        revenue = float(table.revenue[t] @ quota)
        exposure = float(table.exposure[t] @ quota)
        objective = revenue - float(liability_price) * exposure
        if objective <= 0:
            continue
        out.append(Policy(
            policy_class=policy_class,
            kappa=float(kappa),
            reserve=float(reserve),
            reserve_quantile=float(table.reserve_quantile[t]),
            quota=quota,
            fit_objective=objective,
            fit_revenue=revenue,
            fit_exposure=exposure,
            fit_capacity=float(qcoef @ quota),
            quota_levels=levels,
            positive_upgrades=upgrades,
        ))
    if not out:
        out.append(Policy(policy_class, float(kappa), float("inf"), 1.0, np.zeros(cfg.n_buyers),
                          0.0, 0.0, 0.0, 0.0, 1, 0, True))
    return out


def evaluate_policy(prepared: PreparedMarkets, policy: Policy, liability_price: float) -> dict[str, np.ndarray]:
    if policy.no_trade:
        z = np.zeros(prepared.markets)
        return {"revenue": z.copy(), "exposure": z.copy(), "objective": z.copy(),
                "realized_quota": z.copy(), "capacity": z.copy(),
                "admission_count": z.copy()}
    return per_market_outcomes(prepared, policy.reserve, policy.quota, liability_price)


def top_candidates(candidates: Iterable[Policy], count: int) -> list[Policy]:
    return sorted(candidates, key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve))[:count]


def select_on_holdout(candidates: Iterable[Policy], prepared_by_kappa: dict[float, PreparedMarkets],
                      liability_price: float, tolerance_fraction: float = 1e-6) -> tuple[Policy, dict[str, np.ndarray]]:
    scored: list[tuple[Policy, dict[str, np.ndarray], float]] = []
    for policy in candidates:
        outcomes = evaluate_policy(prepared_by_kappa[policy.kappa], policy, liability_price)
        scored.append((policy, outcomes, float(outcomes["objective"].mean())))
    best = max(x[2] for x in scored)
    scale = max(1.0, abs(best))
    eligible = [x for x in scored if x[2] >= best - tolerance_fraction * scale]
    eligible.sort(key=lambda x: (
        x[0].kappa,
        -float(x[1]["admission_count"].mean()),
        x[0].quota_levels,
        x[0].reserve_quantile,
    ))
    return eligible[0][0], eligible[0][1]


