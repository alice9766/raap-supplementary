"""Outer-policy optimization for the V8-omega extension.

The coefficient table, admission estimator, SLA feasibility rule, ranking,
reserve grid, and V7 tie-breaking are reused unchanged. Only the inner quota
objective and policy evaluation gain the expected exceedance term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .config import ModelConfig, SearchConfig
from .exceedance import (
    admission_count_probabilities,
    exceedance_probability,
    expected_exceedance,
)
from .mechanism import PreparedMarkets
from .objective_omega import provider_objective
from .optimize import (
    Policy,
    evaluate_policy as _evaluate_policy_v7,
    top_candidates,
)
from .optimize_sla import (
    SLACoefficientTable,
    candidates_for_table_sla,
    estimate_coefficients_sla,
    prefix_quota_sum,
)
from .sparse_solver_omega import solve_sparse_quota_omega
from .sla_admission import SLAConfig, sla_floor_feasible


OmegaCoefficientTable = SLACoefficientTable


@dataclass(frozen=True)
class OmegaPolicy(Policy):
    """V7 policy fields plus the V8 expected-exceedance accounting."""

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
    def omega_O(self) -> float:
        return self.omega * self.fit_exceedance

    @property
    def exceed_prob(self) -> float:
        return self.fit_exceedance_probability

    @property
    def levels(self) -> int:
        return self.quota_levels

    @property
    def increments(self) -> int:
        return self.positive_upgrades

    @property
    def fit_overage(self) -> float:
        return self.fit_exceedance

    def result_fields(self) -> dict:
        return {
            "omega": self.omega,
            "J": self.J,
            "R": self.R,
            "L": self.L,
            "O": self.O,
            "omega_O": self.omega_O,
            "exceed_prob": self.exceed_prob,
            "levels": self.levels,
            "increments": self.increments,
        }


def estimate_coefficients_omega(
    prepared: PreparedMarkets,
    search: SearchConfig,
    *,
    sla: SLAConfig | None = None,
    eps_design: float = 0.04,
    k_method: str = "point_alpha",
) -> OmegaCoefficientTable:
    """Reuse the frozen V7 SLA coefficient estimator without alteration."""
    return estimate_coefficients_sla(
        prepared,
        search,
        sla=sla,
        eps_design=eps_design,
        k_method=k_method,
    )


def _row_probability(table: SLACoefficientTable, row: int, n_buyer: int) -> np.ndarray:
    return admission_count_probabilities(table.admitted_counts[row], n_buyer)


def _row_for_reserve(table: SLACoefficientTable, reserve: float) -> int | None:
    if not np.isfinite(reserve):
        return None
    exact = np.flatnonzero(table.reserve == float(reserve))
    if exact.size:
        return int(exact[0])
    close = np.flatnonzero(np.isclose(table.reserve, float(reserve), atol=0.0, rtol=1e-14))
    if close.size != 1:
        raise RuntimeError(f"could not map reserve {reserve} to one coefficient-table row")
    return int(close[0])


def _extend_v7_policy(
    policy: Policy,
    table: SLACoefficientTable,
    cfg: ModelConfig,
    omega: float,
) -> OmegaPolicy:
    row = _row_for_reserve(table, policy.reserve)
    if row is None or policy.no_trade:
        overage = 0.0
        exceed_prob = 0.0
    else:
        prob = _row_probability(table, row, cfg.n_buyers)
        overage = expected_exceedance(prob, policy.quota, cfg.capacity)
        exceed_prob = exceedance_probability(prob, policy.quota, cfg.capacity)
    return OmegaPolicy(
        policy_class=policy.policy_class,
        kappa=policy.kappa,
        reserve=policy.reserve,
        reserve_quantile=policy.reserve_quantile,
        quota=np.asarray(policy.quota, dtype=float).copy(),
        fit_objective=policy.fit_objective,
        fit_revenue=policy.fit_revenue,
        fit_exposure=policy.fit_exposure,
        fit_capacity=policy.fit_capacity,
        quota_levels=policy.quota_levels,
        positive_upgrades=policy.positive_upgrades,
        no_trade=policy.no_trade,
        fit_exceedance=overage,
        fit_exceedance_probability=exceed_prob,
        omega=float(omega),
        capacity_limit=float(cfg.capacity),
    )


def _uniform_quota_omega(
    net: np.ndarray,
    prob: np.ndarray,
    k_prefix: int,
    cfg: ModelConfig,
    omega: float,
) -> np.ndarray | None:
    upper = (
        cfg.quota_cap
        if k_prefix == 0
        else min(cfg.quota_cap, cfg.capacity / float(k_prefix))
    )
    if upper < cfg.quota_floor - 1e-10:
        return None

    values = [float(cfg.quota_floor), float(upper)]
    for admitted in range(1, cfg.n_buyers + 1):
        breakpoint = cfg.capacity / float(admitted)
        if cfg.quota_floor - 1e-12 <= breakpoint <= upper + 1e-12:
            values.append(float(np.clip(breakpoint, cfg.quota_floor, upper)))

    best_quota: np.ndarray | None = None
    best_value = -np.inf
    for scalar in sorted(set(values)):
        quota = np.full(cfg.n_buyers, scalar, dtype=float)
        overage = expected_exceedance(prob, quota, cfg.capacity)
        value = float(net @ quota - float(omega) * overage)
        if value > best_value + 1e-12:
            best_value = value
            best_quota = quota
    return best_quota


def candidates_for_table_omega(
    table: OmegaCoefficientTable,
    kappa: float,
    liability_price: float,
    cfg: ModelConfig,
    tiered: bool,
    policy_class: str,
    omega: float = 0.0,
) -> list[OmegaPolicy]:
    """Construct reserve candidates under J=R-lambda L-omega O.

    The parameter order extends candidates_for_table_sla by appending omega.
    """
    if not np.isfinite(omega) or omega < 0.0:
        raise ValueError("omega must be finite and nonnegative")

    if float(omega) == 0.0:
        base = candidates_for_table_sla(
            table,
            kappa,
            liability_price,
            cfg,
            tiered,
            policy_class,
        )
        return [_extend_v7_policy(p, table, cfg, omega) for p in base]

    out: list[OmegaPolicy] = []
    for row, reserve in enumerate(table.reserve):
        k_prefix = int(table.k_eps[row])
        if not sla_floor_feasible(k_prefix, cfg):
            continue

        net = table.revenue[row] - float(liability_price) * table.exposure[row]
        prob = _row_probability(table, row, cfg.n_buyers)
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
            quota = _uniform_quota_omega(net, prob, k_prefix, cfg, float(omega))
            if quota is None:
                continue
            levels = 1
            upgrades = int(quota[0] > cfg.quota_floor + 1e-9)

        revenue = float(table.revenue[row] @ quota)
        exposure = float(table.exposure[row] @ quota)
        overage = expected_exceedance(prob, quota, cfg.capacity)
        objective = float(
            provider_objective(revenue, exposure, overage, liability_price, omega)
        )
        if objective <= 0.0:
            continue
        assert prefix_quota_sum(quota, k_prefix) <= cfg.capacity + 1e-8

        out.append(OmegaPolicy(
            policy_class=policy_class,
            kappa=float(kappa),
            reserve=float(reserve),
            reserve_quantile=float(table.reserve_quantile[row]),
            quota=quota,
            fit_objective=objective,
            fit_revenue=revenue,
            fit_exposure=exposure,
            fit_capacity=float(table.admission[row] @ quota),
            quota_levels=levels,
            positive_upgrades=upgrades,
            no_trade=False,
            fit_exceedance=overage,
            fit_exceedance_probability=exceedance_probability(
                prob, quota, cfg.capacity
            ),
            omega=float(omega),
            capacity_limit=float(cfg.capacity),
        ))

    if not out:
        out.append(OmegaPolicy(
            policy_class=policy_class,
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
    return out


def evaluate_policy_omega(
    prepared: PreparedMarkets,
    policy: Policy,
    liability_price: float,
    omega: float | None = None,
    capacity: float | None = None,
    *,
    cfg: ModelConfig | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate a frozen policy market by market under the V8 objective."""
    if cfg is not None:
        capacity = float(cfg.capacity)
    if omega is None:
        omega = float(getattr(policy, "omega", 0.0))
    if capacity is None:
        capacity = float(getattr(policy, "capacity_limit", float("nan")))
    if not np.isfinite(capacity) or capacity < 0.0:
        raise ValueError("capacity or cfg is required for omega policy evaluation")
    if not np.isfinite(omega) or omega < 0.0:
        raise ValueError("omega must be finite and nonnegative")

    outcomes = _evaluate_policy_v7(prepared, policy, liability_price)
    overage = np.maximum(
        np.asarray(outcomes["realized_quota"], dtype=float) - float(capacity),
        0.0,
    )
    objective = provider_objective(
        outcomes["revenue"],
        outcomes["exposure"],
        overage,
        liability_price,
        omega,
    )
    result = dict(outcomes)
    result.update({
        "objective": np.asarray(objective, dtype=float),
        "exceedance": overage,
        "overage": overage,
        "omega_exceedance": float(omega) * overage,
        "exceedance_indicator": (
            np.asarray(outcomes["realized_quota"], dtype=float) > float(capacity)
        ).astype(float),
    })
    return result


def top_candidates_omega(
    candidates: Iterable[OmegaPolicy],
    count: int,
) -> list[OmegaPolicy]:
    """Use the frozen V7 fit-objective ordering."""
    return list(top_candidates(candidates, count))


def select_on_holdout_omega(
    candidates: Iterable[OmegaPolicy],
    prepared_by_kappa: dict[float, PreparedMarkets],
    liability_price: float,
    omega: float | None = None,
    capacity: float | None = None,
    tolerance_fraction: float = 1e-6,
    *,
    cfg: ModelConfig | None = None,
) -> tuple[OmegaPolicy, dict[str, np.ndarray]]:
    """Select on holdout with the exact V7 eligibility and tie-breaking rule."""
    policies = list(candidates)
    if not policies:
        raise ValueError("candidates is empty")
    scored: list[tuple[OmegaPolicy, dict[str, np.ndarray], float]] = []
    for policy in policies:
        policy_omega = float(policy.omega if omega is None else omega)
        policy_capacity = (
            float(cfg.capacity)
            if cfg is not None
            else float(policy.capacity_limit if capacity is None else capacity)
        )
        outcomes = evaluate_policy_omega(
            prepared_by_kappa[policy.kappa],
            policy,
            liability_price,
            omega=policy_omega,
            capacity=policy_capacity,
        )
        scored.append((policy, outcomes, float(outcomes["objective"].mean())))

    best = max(item[2] for item in scored)
    scale = max(1.0, abs(best))
    eligible = [
        item
        for item in scored
        if item[2] >= best - tolerance_fraction * scale
    ]
    eligible.sort(key=lambda item: (
        item[0].kappa,
        -float(item[1]["admission_count"].mean()),
        item[0].quota_levels,
        item[0].reserve_quantile,
    ))
    return eligible[0][0], eligible[0][1]


# Short aliases used by some Step 4 notebooks.
estimate_coefficients = estimate_coefficients_omega
candidates_for_table = candidates_for_table_omega
evaluate_policy = evaluate_policy_omega
select_on_holdout = select_on_holdout_omega
