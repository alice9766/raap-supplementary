"""Exposure-subtracted rank-allocation policy for the successor study.

The policy uses the one-dimensional score

    score_i = bid_i - theta * ell(e_i),   theta = eta * lambda,

with a nonnegative score reserve.  Conditional on the fixed exposure score,
the allocation is monotone in the reported value.  Layered critical payments
therefore use value thresholds

    max(reserve, rival_score) + theta * ell(e_i).

This module mirrors the production RAAP fit-select-freeze-confirm interfaces
without changing the frozen baseline implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .config import ModelConfig, SearchConfig
from .environment import MarketSamples, exposure_per_unit
from .exceedance import (
    admission_count_probabilities,
    exceedance_probability,
    expected_exceedance,
)
from .objective_omega import provider_objective
from .optimize import _count_levels
from .optimize_sla import SLACoefficientTable, prefix_quota_sum
from .sla_admission import SLAConfig, admission_counts, k_series_from_counts, sla_floor_feasible
from .sparse_solver_omega import solve_sparse_quota_omega


TOL = 1e-12


@dataclass(frozen=True)
class PreparedExposureSubtractedMarkets:
    eta: float
    theta: float
    sorted_scores: np.ndarray
    sorted_reliability: np.ndarray
    sorted_exposure: np.ndarray
    sorted_adjustment: np.ndarray

    @property
    def markets(self) -> int:
        return int(self.sorted_scores.shape[0])

    @property
    def n_buyers(self) -> int:
        return int(self.sorted_scores.shape[1])


@dataclass(frozen=True)
class ExposureSubtractedPolicy:
    policy_class: str
    eta: float
    theta: float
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
    fit_exceedance: float = 0.0
    fit_exceedance_probability: float = 0.0
    omega: float = 0.0
    capacity_limit: float = float("nan")

    @property
    def J(self) -> float:
        return self.fit_objective

    @property
    def R(self) -> float:
        return self.fit_revenue

    @property
    def L(self) -> float:
        return self.fit_exposure

    @property
    def O(self) -> float:
        return self.fit_exceedance

    @property
    def levels(self) -> int:
        return self.quota_levels

    @property
    def increments(self) -> int:
        return self.positive_upgrades


def prepare_exposure_subtracted_markets(
    samples: MarketSamples,
    cfg: ModelConfig,
    eta: float,
    liability_price: float,
    gamma: float,
) -> PreparedExposureSubtractedMarkets:
    if not np.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and nonnegative")
    if not np.isfinite(liability_price) or liability_price < 0.0:
        raise ValueError("liability_price must be finite and nonnegative")
    theta = float(eta) * float(liability_price)
    exposure = exposure_per_unit(samples.reliability, cfg, gamma)
    adjustment = theta * exposure
    scores = np.asarray(samples.valuation, dtype=float) - adjustment
    order = np.argsort(-scores, axis=1, kind="stable")
    return PreparedExposureSubtractedMarkets(
        eta=float(eta),
        theta=float(theta),
        sorted_scores=np.take_along_axis(scores, order, axis=1),
        sorted_reliability=np.take_along_axis(samples.reliability, order, axis=1),
        sorted_exposure=np.take_along_axis(exposure, order, axis=1),
        sorted_adjustment=np.take_along_axis(adjustment, order, axis=1),
    )


def exposure_subtracted_reserve_grid(
    prepared: PreparedExposureSubtractedMarkets,
    search: SearchConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the common nonnegative score-reserve grid.

    Negative score quantiles are discarded so the additive class uses the same
    nonnegative reserve domain as the RAAP class and never relies on subsidies.
    """
    probs = np.linspace(0.0, search.reserve_quantile_upper, search.reserve_points)
    flat = prepared.sorted_scores.ravel()
    quantile_values = np.asarray(np.quantile(flat, probs), dtype=float)
    reserves = np.unique(np.concatenate(([0.0], quantile_values[quantile_values >= 0.0])))
    quantiles = np.asarray([np.mean(flat <= reserve) for reserve in reserves], dtype=float)
    return reserves, quantiles


def exact_allocation_exposure_subtracted(
    report: float,
    exposure: float,
    theta: float,
    rival_scores: np.ndarray,
    quotas: np.ndarray,
    reserve: float,
) -> float:
    own_score = float(report) - float(theta) * float(exposure)
    if own_score < float(reserve):
        return 0.0
    rank = int(np.sum(np.asarray(rival_scores, dtype=float) > own_score))
    return float(np.asarray(quotas, dtype=float)[rank])


def layered_critical_payment_exposure_subtracted(
    report: float,
    exposure: float,
    theta: float,
    rival_scores: np.ndarray,
    quotas: np.ndarray,
    reserve: float,
) -> float:
    quotas = np.asarray(quotas, dtype=float)
    rivals = np.sort(np.asarray(rival_scores, dtype=float))[::-1]
    if quotas.size != rivals.size + 1:
        raise ValueError("quota length must equal total number of buyers")
    if theta < 0.0 or exposure < 0.0:
        raise ValueError("theta and exposure must be nonnegative")
    adjustment = float(theta) * float(exposure)
    own_score = float(report) - adjustment
    if own_score < float(reserve):
        return 0.0
    rank = int(np.sum(rivals > own_score))
    payment = float(quotas[-1] * (float(reserve) + adjustment))
    increments = quotas[:-1] - quotas[1:]
    if rank < quotas.size - 1:
        thresholds = np.maximum(float(reserve), rivals) + adjustment
        payment += float(increments[rank:] @ thresholds[rank:])
    return payment


def allocation_integral_payment_exposure_subtracted(
    report: float,
    exposure: float,
    theta: float,
    rival_scores: np.ndarray,
    quotas: np.ndarray,
    reserve: float,
) -> float:
    x = exact_allocation_exposure_subtracted(
        report, exposure, theta, rival_scores, quotas, reserve
    )
    if x <= 0.0:
        return 0.0
    adjustment = float(theta) * float(exposure)
    rivals = np.asarray(rival_scores, dtype=float)
    thresholds = np.concatenate((
        np.maximum(float(reserve), rivals) + adjustment,
        [float(reserve) + adjustment],
    ))
    interior = thresholds[(thresholds > 0.0) & (thresholds < float(report))]
    points = np.unique(np.concatenate(([0.0, float(report)], interior)))
    integral = 0.0
    for left, right in zip(points[:-1], points[1:]):
        midpoint = 0.5 * (left + right)
        integral += exact_allocation_exposure_subtracted(
            midpoint, exposure, theta, rivals, quotas, reserve
        ) * (right - left)
    return float(float(report) * x - integral)


def per_market_payment_coefficients_exposure_subtracted(
    prepared: PreparedExposureSubtractedMarkets,
    reserve: float,
) -> np.ndarray:
    admitted = prepared.sorted_scores >= float(reserve)
    cumulative_count = np.cumsum(admitted, axis=1, dtype=float)
    cumulative_adjustment = np.cumsum(
        prepared.sorted_adjustment * admitted, axis=1, dtype=float
    )
    h = np.empty_like(prepared.sorted_scores, dtype=float)
    h[:, :-1] = (
        np.maximum(float(reserve), prepared.sorted_scores[:, 1:])
        * cumulative_count[:, :-1]
        + cumulative_adjustment[:, :-1]
    )
    h[:, -1] = (
        float(reserve) * cumulative_count[:, -1]
        + cumulative_adjustment[:, -1]
    )
    coefficients = np.empty_like(h)
    coefficients[:, 0] = h[:, 0]
    coefficients[:, 1:] = h[:, 1:] - h[:, :-1]
    return coefficients


def per_market_outcomes_exposure_subtracted(
    prepared: PreparedExposureSubtractedMarkets,
    reserve: float,
    quota: np.ndarray,
    liability_price: float,
) -> dict[str, np.ndarray]:
    quota = np.asarray(quota, dtype=float)
    admitted = prepared.sorted_scores >= float(reserve)
    revenue = per_market_payment_coefficients_exposure_subtracted(
        prepared, reserve
    ) @ quota
    exposure = (prepared.sorted_exposure * admitted) @ quota
    realized_quota = admitted @ quota
    return {
        "revenue": revenue,
        "exposure": exposure,
        "objective": revenue - float(liability_price) * exposure,
        "realized_quota": realized_quota,
        "capacity": realized_quota,
        "admission_count": admitted.sum(axis=1).astype(float),
    }


def estimate_coefficients_exposure_subtracted(
    prepared: PreparedExposureSubtractedMarkets,
    search: SearchConfig,
    *,
    sla: SLAConfig,
) -> SLACoefficientTable:
    reserves, quantiles = exposure_subtracted_reserve_grid(prepared, search)
    m, n = reserves.size, prepared.n_buyers
    revenue = np.empty((m, n), dtype=float)
    exposure = np.empty((m, n), dtype=float)
    admission = np.empty((m, n), dtype=float)
    admission_rate = np.empty(m, dtype=float)
    counts = np.empty((m, prepared.markets), dtype=int)

    for row, reserve in enumerate(reserves):
        admitted = prepared.sorted_scores >= float(reserve)
        revenue[row] = per_market_payment_coefficients_exposure_subtracted(
            prepared, float(reserve)
        ).mean(axis=0)
        exposure[row] = (prepared.sorted_exposure * admitted).mean(axis=0)
        admission[row] = admitted.mean(axis=0)
        admission_rate[row] = admitted.mean()
        counts[row] = admission_counts(admitted)

    series = k_series_from_counts(counts, n, sla)
    return SLACoefficientTable(
        reserve=reserves,
        reserve_quantile=quantiles,
        revenue=revenue,
        exposure=exposure,
        admission=admission,
        admission_rate=admission_rate,
        admitted_counts=series.admitted_counts,
        alpha_hat=series.alpha_hat,
        k_eps=series.k_eps,
        m_calib=series.m_calib,
        eps_design=sla.eps_design,
        k_method=sla.k_method,
        ucb_conf=sla.ucb_conf,
    )


def _uniform_quota(
    net: np.ndarray,
    prob: np.ndarray,
    k_prefix: int,
    cfg: ModelConfig,
    omega: float,
) -> np.ndarray | None:
    upper = cfg.quota_cap if k_prefix == 0 else min(
        cfg.quota_cap, cfg.capacity / float(k_prefix)
    )
    if upper < cfg.quota_floor - 1e-10:
        return None
    values = [float(cfg.quota_floor), float(upper)]
    for admitted in range(1, cfg.n_buyers + 1):
        breakpoint = cfg.capacity / float(admitted)
        if cfg.quota_floor - TOL <= breakpoint <= upper + TOL:
            values.append(float(np.clip(breakpoint, cfg.quota_floor, upper)))
    best_quota: np.ndarray | None = None
    best_value = -np.inf
    for scalar in sorted(set(values)):
        quota = np.full(cfg.n_buyers, scalar, dtype=float)
        value = float(
            net @ quota
            - float(omega) * expected_exceedance(prob, quota, cfg.capacity)
        )
        if value > best_value + TOL:
            best_value = value
            best_quota = quota
    return best_quota


def candidates_for_exposure_subtracted_table(
    table: SLACoefficientTable,
    eta: float,
    liability_price: float,
    cfg: ModelConfig,
    *,
    tiered: bool = True,
    policy_class: str = "exposure_subtracted",
    omega: float = 0.0,
) -> list[ExposureSubtractedPolicy]:
    if not np.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and nonnegative")
    if not np.isfinite(omega) or omega < 0.0:
        raise ValueError("omega must be finite and nonnegative")
    theta = float(eta) * float(liability_price)
    out: list[ExposureSubtractedPolicy] = []

    for row, reserve in enumerate(table.reserve):
        k_prefix = int(table.k_eps[row])
        if not sla_floor_feasible(k_prefix, cfg):
            continue
        net = table.revenue[row] - float(liability_price) * table.exposure[row]
        prob = admission_count_probabilities(
            table.admitted_counts[row], cfg.n_buyers
        )
        if tiered:
            solution = solve_sparse_quota_omega(
                c_coeff=net,
                k_prefix=k_prefix,
                capacity=cfg.capacity,
                d_floor=cfg.quota_floor,
                d_upper=cfg.quota_cap,
                admission_count_prob=prob,
                omega=float(omega),
            )
            if solution["status"] in {"infeasible_floor", "lp_failed"}:
                continue
            quota = np.asarray(solution["quota"], dtype=float)
            levels = int(solution["n_levels"])
            upgrades = int(solution["n_upgrades"])
        else:
            quota = _uniform_quota(net, prob, k_prefix, cfg, float(omega))
            if quota is None:
                continue
            levels = _count_levels(quota)
            upgrades = int(quota[0] > cfg.quota_floor + 1e-9)

        revenue = float(table.revenue[row] @ quota)
        exposure = float(table.exposure[row] @ quota)
        overage = expected_exceedance(prob, quota, cfg.capacity)
        objective = float(
            provider_objective(
                revenue, exposure, overage, liability_price, omega
            )
        )
        if objective <= 0.0:
            continue
        assert prefix_quota_sum(quota, k_prefix) <= cfg.capacity + 1e-8
        out.append(ExposureSubtractedPolicy(
            policy_class=policy_class,
            eta=float(eta),
            theta=theta,
            reserve=float(reserve),
            reserve_quantile=float(table.reserve_quantile[row]),
            quota=quota,
            fit_objective=objective,
            fit_revenue=revenue,
            fit_exposure=exposure,
            fit_capacity=float(table.admission[row] @ quota),
            quota_levels=levels,
            positive_upgrades=upgrades,
            fit_exceedance=overage,
            fit_exceedance_probability=exceedance_probability(
                prob, quota, cfg.capacity
            ),
            omega=float(omega),
            capacity_limit=float(cfg.capacity),
        ))

    if not out:
        out.append(ExposureSubtractedPolicy(
            policy_class=policy_class,
            eta=float(eta),
            theta=theta,
            reserve=float("inf"),
            reserve_quantile=1.0,
            quota=np.zeros(cfg.n_buyers, dtype=float),
            fit_objective=0.0,
            fit_revenue=0.0,
            fit_exposure=0.0,
            fit_capacity=0.0,
            quota_levels=1,
            positive_upgrades=0,
            no_trade=True,
            fit_exceedance=0.0,
            fit_exceedance_probability=0.0,
            omega=float(omega),
            capacity_limit=float(cfg.capacity),
        ))
    return out


def evaluate_exposure_subtracted_policy(
    prepared: PreparedExposureSubtractedMarkets,
    policy: ExposureSubtractedPolicy,
    liability_price: float,
    *,
    omega: float | None = None,
    capacity: float | None = None,
    cfg: ModelConfig | None = None,
) -> dict[str, np.ndarray]:
    if cfg is not None:
        capacity = float(cfg.capacity)
    if omega is None:
        omega = float(policy.omega)
    if capacity is None:
        capacity = float(policy.capacity_limit)
    if not np.isfinite(capacity) or capacity < 0.0:
        raise ValueError("capacity or cfg is required")
    if policy.no_trade:
        zeros = np.zeros(prepared.markets, dtype=float)
        return {
            "revenue": zeros.copy(),
            "exposure": zeros.copy(),
            "objective": zeros.copy(),
            "realized_quota": zeros.copy(),
            "capacity": zeros.copy(),
            "admission_count": zeros.copy(),
            "exceedance": zeros.copy(),
            "overage": zeros.copy(),
            "omega_exceedance": zeros.copy(),
            "exceedance_indicator": zeros.copy(),
        }
    base = per_market_outcomes_exposure_subtracted(
        prepared, policy.reserve, policy.quota, liability_price
    )
    overage = np.maximum(
        np.asarray(base["realized_quota"], dtype=float) - float(capacity), 0.0
    )
    objective = provider_objective(
        base["revenue"], base["exposure"], overage, liability_price, float(omega)
    )
    result = dict(base)
    result.update({
        "objective": np.asarray(objective, dtype=float),
        "exceedance": overage,
        "overage": overage,
        "omega_exceedance": float(omega) * overage,
        "exceedance_indicator": (
            np.asarray(base["realized_quota"], dtype=float) > float(capacity)
        ).astype(float),
    })
    return result


def top_exposure_subtracted_candidates(
    candidates: Iterable[ExposureSubtractedPolicy],
    count: int,
) -> list[ExposureSubtractedPolicy]:
    return sorted(
        candidates,
        key=lambda policy: (
            -policy.fit_objective,
            policy.reserve_quantile,
            policy.reserve,
        ),
    )[:count]


def select_exposure_subtracted_on_holdout(
    candidates: Iterable[ExposureSubtractedPolicy],
    prepared_by_eta: dict[float, PreparedExposureSubtractedMarkets],
    liability_price: float,
    *,
    omega: float,
    cfg: ModelConfig,
    tolerance_fraction: float = 0.0,
) -> tuple[ExposureSubtractedPolicy, dict[str, np.ndarray]]:
    policies = list(candidates)
    if not policies:
        raise ValueError("candidates is empty")
    scored: list[tuple[ExposureSubtractedPolicy, dict[str, np.ndarray], float]] = []
    for policy in policies:
        outcomes = evaluate_exposure_subtracted_policy(
            prepared_by_eta[policy.eta],
            policy,
            liability_price,
            omega=omega,
            cfg=cfg,
        )
        scored.append((policy, outcomes, float(np.mean(outcomes["objective"]))))
    best = max(item[2] for item in scored)
    scale = max(1.0, abs(best))
    eligible = [
        item for item in scored
        if item[2] >= best - float(tolerance_fraction) * scale
    ]
    eligible.sort(key=lambda item: (
        item[0].eta,
        -float(np.mean(item[1]["admission_count"])),
        item[0].quota_levels,
        item[0].reserve_quantile,
    ))
    return eligible[0][0], eligible[0][1]

