"""Hard commitment cap RAAP for the S4-P1 E1 experiment.

The mechanism keeps the ranking, reserve admission, rank-dependent allowance,
and layered-payment components of RAAP.  Its only policy-class change is the
deterministic contractual constraint

    sum_j d_j <= C.

The constraint is implemented by the existing two-row allowance solver with
``k_prefix == n_buyers``.  This module does not model realized API usage or
physical server capacity.
"""

from __future__ import annotations

import numpy as np

from .config import ModelConfig
from .optimize import CoefficientTable, Policy
from .optimize_omega import OmegaPolicy
from .quota_solver_sla import solve_quota_generic_lp, solve_quota_sla


HARD_CAP_TOLERANCE = 1e-10


def hard_cap_residual(
    quota: np.ndarray,
    cfg: ModelConfig,
    tolerance: float = HARD_CAP_TOLERANCE,
) -> float:
    """Maximum positive residual across the hard-cap allowance constraints."""
    d = np.asarray(quota, dtype=float)
    if d.shape != (cfg.n_buyers,):
        raise ValueError(
            f"quota must have shape ({cfg.n_buyers},); received {d.shape}"
        )
    residuals = [
        max(0.0, float(np.sum(d) - cfg.capacity)),
        max(0.0, float(cfg.quota_floor - np.min(d))),
        max(0.0, float(np.max(d) - cfg.quota_cap)),
    ]
    if d.size > 1:
        residuals.append(max(0.0, float(np.max(np.diff(d)))))
    value = float(max(residuals))
    return 0.0 if value <= tolerance else value


def solve_hard_cap(
    c_coeff: np.ndarray,
    cfg: ModelConfig,
) -> dict:
    """Solve the hard-cap allowance LP with the specialized sparse solver."""
    result = solve_quota_sla(
        c_coeff=np.asarray(c_coeff, dtype=float),
        k_prefix=cfg.n_buyers,
        capacity=cfg.capacity,
        d_floor=cfg.quota_floor,
        d_upper=cfg.quota_cap,
        tol=HARD_CAP_TOLERANCE,
    )
    if result["status"] not in {"optimal", "floor_only"}:
        return result
    quota = np.asarray(result["quota"], dtype=float)
    result = dict(result)
    result["hard_cap_residual"] = hard_cap_residual(quota, cfg)
    result["quota_sum"] = float(np.sum(quota))
    if result["hard_cap_residual"] > HARD_CAP_TOLERANCE:
        raise AssertionError("specialized hard-cap solver emitted an infeasible quota")
    return result


def solve_hard_cap_generic(
    c_coeff: np.ndarray,
    cfg: ModelConfig,
) -> dict:
    """Solve the same hard-cap LP with the generic HiGHS oracle."""
    result = solve_quota_generic_lp(
        c_coeff=np.asarray(c_coeff, dtype=float),
        k_prefix=cfg.n_buyers,
        capacity=cfg.capacity,
        d_floor=cfg.quota_floor,
        d_upper=cfg.quota_cap,
    )
    if result["status"] != "optimal":
        return result
    quota = np.asarray(result["quota"], dtype=float)
    result = dict(result)
    result["hard_cap_residual"] = hard_cap_residual(quota, cfg)
    result["quota_sum"] = float(np.sum(quota))
    return result


def candidates_for_hard_cap_table(
    table: CoefficientTable,
    kappa: float,
    liability_price: float,
    cfg: ModelConfig,
    *,
    policy_class: str = "hard_commitment_cap_raap",
    omega: float = 1.0,
) -> list[OmegaPolicy]:
    """Construct hard-cap policies for every reserve in a coefficient table."""
    if not np.isfinite(omega) or omega < 0.0:
        raise ValueError("omega must be finite and nonnegative")
    out: list[OmegaPolicy] = []
    for row, reserve in enumerate(table.reserve):
        net = table.revenue[row] - float(liability_price) * table.exposure[row]
        solution = solve_hard_cap(net, cfg)
        if solution["status"] not in {"optimal", "floor_only"}:
            continue
        quota = np.asarray(solution["quota"], dtype=float)
        if hard_cap_residual(quota, cfg) > HARD_CAP_TOLERANCE:
            raise AssertionError("candidate violates the hard commitment cap")
        revenue = float(table.revenue[row] @ quota)
        exposure = float(table.exposure[row] @ quota)
        objective = float(revenue - float(liability_price) * exposure)
        if objective <= 0.0:
            continue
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
            quota_levels=int(solution["n_levels"]),
            positive_upgrades=int(solution["n_upgrades"]),
            no_trade=False,
            fit_exceedance=0.0,
            fit_exceedance_probability=0.0,
            omega=float(omega),
            capacity_limit=float(cfg.capacity),
        ))
    if not out:
        out.append(OmegaPolicy(
            policy_class=policy_class,
            kappa=float(kappa),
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


def coefficient_row_for_policy(table: CoefficientTable, policy: Policy) -> int | None:
    """Locate a selected policy's reserve row without approximate remapping."""
    if policy.no_trade or not np.isfinite(policy.reserve):
        return None
    exact = np.flatnonzero(table.reserve == float(policy.reserve))
    if exact.size == 1:
        return int(exact[0])
    close = np.flatnonzero(
        np.isclose(table.reserve, float(policy.reserve), atol=0.0, rtol=1e-14)
    )
    if close.size != 1:
        raise RuntimeError(f"could not map reserve {policy.reserve} to one row")
    return int(close[0])


def validate_selected_hard_cap_policy(
    table: CoefficientTable,
    policy: Policy,
    liability_price: float,
    cfg: ModelConfig,
) -> dict[str, float | str]:
    """Cross-check a selected hard-cap policy against the generic LP oracle."""
    row = coefficient_row_for_policy(table, policy)
    if row is None:
        return {
            "specialized_status": "no_trade",
            "generic_status": "no_trade",
            "objective_gap": 0.0,
            "specialized_feasibility_residual": 0.0,
            "generic_feasibility_residual": 0.0,
        }
    net = table.revenue[row] - float(liability_price) * table.exposure[row]
    specialized = solve_hard_cap(net, cfg)
    generic = solve_hard_cap_generic(net, cfg)
    if specialized["status"] not in {"optimal", "floor_only"}:
        raise AssertionError("selected policy's specialized LP is not optimal")
    if generic["status"] != "optimal":
        raise AssertionError("selected policy's generic LP is not optimal")
    specialized_quota = np.asarray(specialized["quota"], dtype=float)
    generic_quota = np.asarray(generic["quota"], dtype=float)
    selected_value = float(net @ np.asarray(policy.quota, dtype=float))
    specialized_value = float(net @ specialized_quota)
    generic_value = float(net @ generic_quota)
    if abs(selected_value - specialized_value) > 1e-8:
        raise AssertionError("selected policy does not reproduce the specialized optimum")
    return {
        "specialized_status": str(specialized["status"]),
        "generic_status": str(generic["status"]),
        "objective_gap": float(abs(specialized_value - generic_value)),
        "specialized_feasibility_residual": float(
            hard_cap_residual(specialized_quota, cfg)
        ),
        "generic_feasibility_residual": float(
            hard_cap_residual(generic_quota, cfg)
        ),
    }
