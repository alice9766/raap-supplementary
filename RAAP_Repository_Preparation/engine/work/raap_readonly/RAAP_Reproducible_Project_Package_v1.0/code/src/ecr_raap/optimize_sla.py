"""
optimize_sla.py  (S2 + S3)

SLA-constrained coefficient tables and candidate construction for rank-based and uniform-allowance policies.

The legacy path in optimize.py stays untouched. This module never imports the
legacy Corollary-4.3 helpers (net_intensities / ordered_intensities /
full_partial_floor_candidate); an import-graph test enforces that.

What changes vs. optimize.py:
    feasibility   sum_j q_j d_j <= C          ->  sum_{j<=K_eps} d_j <= C
    uniform quota q = C / E[#admitted]        ->  q = C / K_eps
    tiered quota  solve_increment_lp(...)     ->  solve_quota_sla(...)

What stays:
    Q = sum_j q_j d_j is still computed, as an OPERATING STATISTIC only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .config import ModelConfig, SearchConfig
from .mechanism import PreparedMarkets, per_market_payment_coefficients
from .optimize import Policy, reserve_grid
from .quota_solver_sla import solve_quota_sla
from .sla_admission import (
    SLAConfig,
    admission_counts,
    k_series_from_counts,
    make_sla_provenance,
    sla_floor_feasible,
    uniform_quota_sla as _uniform_quota_scalar,
)


KMethod = Literal["point_alpha", "empirical", "alpha_ucb"]


@dataclass(frozen=True)
class SLACoefficientTable:
    reserve: np.ndarray            # (m_reserves,)
    reserve_quantile: np.ndarray   # (m_reserves,)
    revenue: np.ndarray            # (m_reserves, n_buyers)
    exposure: np.ndarray           # (m_reserves, n_buyers)
    admission: np.ndarray          # (m_reserves, n_buyers)  operating statistic
    admission_rate: np.ndarray     # (m_reserves,)

    # --- SLA fields (S2) ---
    admitted_counts: np.ndarray    # (m_reserves, markets)  realized A per market
    alpha_hat: np.ndarray          # (m_reserves,)
    k_eps: np.ndarray              # (m_reserves,) int
    m_calib: int
    eps_design: float
    k_method: str
    ucb_conf: float | None = None


def estimate_coefficients_sla(
    prepared: PreparedMarkets,
    search: SearchConfig,
    *,
    sla: SLAConfig | None = None,
    eps_design: float = 0.04,
    k_method: KMethod = "point_alpha",
) -> SLACoefficientTable:
    """Rank-dependent revenue/exposure table + SLA prefix index K_eps.

    The admission-quantile layer is delegated to sla_admission so that all policies estimate
    K_eps through one code path (S7-A). Passing `sla` is the sanctioned route;
    the loose kwargs remain only for the S1-S6 tests.
    """
    if sla is None:
        sla = SLAConfig(
            eps_report=max(eps_design, 0.05), eps_design=eps_design,
            k_method=k_method, ucb_conf=None,
        )

    reserves, quantiles = reserve_grid(prepared, search)
    m, n = reserves.size, prepared.n_buyers

    revenue = np.empty((m, n))
    exposure = np.empty((m, n))
    admission = np.empty((m, n))
    admission_rate = np.empty(m)
    counts = np.empty((m, prepared.markets), dtype=int)

    for t, reserve in enumerate(reserves):
        admitted = prepared.sorted_scores >= reserve
        revenue[t] = per_market_payment_coefficients(prepared, float(reserve)).mean(axis=0)
        exposure[t] = (prepared.sorted_exposure * admitted).mean(axis=0)
        admission[t] = admitted.mean(axis=0)
        admission_rate[t] = admitted.mean()
        counts[t] = admission_counts(admitted)

    series = k_series_from_counts(counts, n, sla)

    return SLACoefficientTable(
        reserve=reserves, reserve_quantile=quantiles,
        revenue=revenue, exposure=exposure,
        admission=admission, admission_rate=admission_rate,
        admitted_counts=series.admitted_counts, alpha_hat=series.alpha_hat,
        k_eps=series.k_eps, m_calib=series.m_calib,
        eps_design=sla.eps_design, k_method=sla.k_method, ucb_conf=sla.ucb_conf,
    )


def uniform_quota_sla(net: np.ndarray, k_eps: int, cfg: ModelConfig) -> np.ndarray | None:
    """Vector wrapper around the shared scalar rule (S7-A).

    Common-allowance policies call sla_admission.uniform_quota_sla with their own admission counts.
    Sharing the rule is what makes same-K-method true by construction.
    """
    q = _uniform_quota_scalar(float(np.sum(net)) > 0, k_eps, cfg)
    return None if q is None else np.full(cfg.n_buyers, q)


def prefix_quota_sum(quota: np.ndarray, k_eps: int) -> float:
    """The quantity constrained by the SLA. NOT sum_j q_j d_j."""
    return float(np.sum(np.asarray(quota, dtype=float)[:k_eps])) if k_eps > 0 else 0.0


def candidates_for_table_sla(
    table: SLACoefficientTable,
    kappa: float,
    liability_price: float,
    cfg: ModelConfig,
    tiered: bool,
    policy_class: str,
) -> list[Policy]:
    out: list[Policy] = []

    for t, reserve in enumerate(table.reserve):
        k = int(table.k_eps[t])

        # SLA floor feasibility: K * floor <= C   (NOT quota_floor * sum(q_j))
        if not sla_floor_feasible(k, cfg):
            continue

        net = table.revenue[t] - float(liability_price) * table.exposure[t]

        if tiered:
            sol = solve_quota_sla(
                c_coeff=net, k_prefix=k, capacity=cfg.capacity,
                d_floor=cfg.quota_floor, d_upper=cfg.quota_cap,
            )
            if sol["status"] == "infeasible_floor":
                continue
            quota = np.asarray(sol["quota"], dtype=float)
            levels = int(sol["n_levels"])
            upgrades = int(sol["n_upgrades"])
        else:
            uq = uniform_quota_sla(net, k, cfg)
            if uq is None:
                continue
            quota = uq
            levels = 1
            upgrades = int(quota[0] > cfg.quota_floor + 1e-9)

        revenue = float(table.revenue[t] @ quota)
        exposure = float(table.exposure[t] @ quota)
        objective = revenue - float(liability_price) * exposure
        if objective <= 0:
            continue

        # Guard: the SLA prefix constraint must hold for every emitted candidate.
        assert prefix_quota_sum(quota, k) <= cfg.capacity + 1e-8, (
            f"SLA prefix violated at reserve={reserve}, K={k}"
        )

        out.append(Policy(
            policy_class=policy_class,
            kappa=float(kappa),
            reserve=float(reserve),
            reserve_quantile=float(table.reserve_quantile[t]),
            quota=quota,
            fit_objective=objective,
            fit_revenue=revenue,
            fit_exposure=exposure,
            # OPERATING STATISTIC. Kept for reporting; never a feasibility test.
            fit_capacity=float(table.admission[t] @ quota),
            quota_levels=levels,
            positive_upgrades=upgrades,
        ))

    if not out:
        out.append(Policy(policy_class, float(kappa), float("inf"), 1.0,
                          np.zeros(cfg.n_buyers), 0.0, 0.0, 0.0, 0.0, 1, 0, True))
    return out


def sla_provenance(cfg: ModelConfig, table: SLACoefficientTable, liability_price: float,
                   gamma: float, eps_report: float, ucb_conf: float | None) -> dict:
    """Back-compat shim. New code should call sla_admission.make_sla_provenance
    with the shared SLAConfig instance."""
    sla = SLAConfig(eps_report=eps_report, eps_design=table.eps_design,
                    k_method=table.k_method, ucb_conf=ucb_conf)
    return make_sla_provenance(sla, cfg, liability_price, gamma)
