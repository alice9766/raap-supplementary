"""Candidate construction for the up-to-two-level RAAP benchmark."""

from __future__ import annotations

import numpy as np

from ecr_raap.config import ModelConfig
from ecr_raap.exceedance import (
    admission_count_probabilities,
    exceedance_probability,
    expected_exceedance,
)
from ecr_raap.objective_omega import provider_objective
from ecr_raap.optimize_omega import OmegaPolicy
from ecr_raap.optimize_sla import SLACoefficientTable, prefix_quota_sum
from ecr_raap.sla_admission import sla_floor_feasible

from two_level_solver import solve_two_level_quota_omega


def candidates_for_table_two_level(
    table: SLACoefficientTable,
    kappa: float,
    liability_price: float,
    cfg: ModelConfig,
    policy_class: str = "up_to_two_levels",
    omega: float = 0.0,
) -> list[OmegaPolicy]:
    """Return the exact best up-to-two-level quota for each reserve row."""
    if not np.isfinite(omega) or float(omega) < 0.0:
        raise ValueError("omega must be finite and nonnegative")

    candidates: list[OmegaPolicy] = []
    for row, reserve in enumerate(table.reserve):
        k_prefix = int(table.k_eps[row])
        if not sla_floor_feasible(k_prefix, cfg):
            continue
        net = table.revenue[row] - float(liability_price) * table.exposure[row]
        prob = admission_count_probabilities(
            table.admitted_counts[row], cfg.n_buyers
        )
        solution = solve_two_level_quota_omega(
            c_coeff=net,
            k_prefix=k_prefix,
            capacity=cfg.capacity,
            d_floor=cfg.quota_floor,
            d_upper=cfg.quota_cap,
            admission_count_prob=prob,
            omega=float(omega),
        )
        quota = np.asarray(solution.quota, dtype=float)
        revenue = float(table.revenue[row] @ quota)
        exposure = float(table.exposure[row] @ quota)
        overage = expected_exceedance(prob, quota, cfg.capacity)
        objective = float(provider_objective(
            revenue, exposure, overage, liability_price, omega
        ))
        if objective <= 0.0:
            continue
        if abs(objective - solution.objective) > 2e-8:
            raise AssertionError("two-level objective reconstruction failed")
        if solution.max_constraint_violation > 1e-8:
            raise AssertionError("two-level solver returned an infeasible quota")
        if prefix_quota_sum(quota, k_prefix) > cfg.capacity + 1e-8:
            raise AssertionError("two-level SLA prefix constraint failed")

        candidates.append(OmegaPolicy(
            policy_class=str(policy_class),
            kappa=float(kappa),
            reserve=float(reserve),
            reserve_quantile=float(table.reserve_quantile[row]),
            quota=quota,
            fit_objective=objective,
            fit_revenue=revenue,
            fit_exposure=exposure,
            fit_capacity=float(table.admission[row] @ quota),
            quota_levels=int(solution.quota_levels),
            positive_upgrades=int(solution.positive_upgrades),
            no_trade=False,
            fit_exceedance=overage,
            fit_exceedance_probability=exceedance_probability(
                prob, quota, cfg.capacity
            ),
            omega=float(omega),
            capacity_limit=float(cfg.capacity),
        ))

    if not candidates:
        candidates.append(OmegaPolicy(
            policy_class=str(policy_class),
            kappa=float(kappa),
            reserve=float("inf"),
            reserve_quantile=1.0,
            quota=np.zeros(cfg.n_buyers),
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
    return candidates
