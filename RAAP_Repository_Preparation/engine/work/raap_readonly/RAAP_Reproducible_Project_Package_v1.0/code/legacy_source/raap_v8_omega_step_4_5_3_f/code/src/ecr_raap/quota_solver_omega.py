"""Generic epigraph-LP oracle for the V8-omega quota problem.

This module is the audit baseline used in Step 4.5.4-A.  The production
sparse solver lives in :mod:`ecr_raap.sparse_solver_omega`.

For fixed ranking and reserve parameters, the problem is

    max_d  c @ d - omega E[(S_A-C)^+]

subject to nonincreasing quotas, the V7 SLA prefix constraint, and the common
floor/cap bounds.  Upgrade variables linearize monotonicity.  One epigraph
variable per admission count linearizes the positive-part term.

At omega=0 the public entry point delegates to the frozen V7 solver exactly;
this is what preserves Gate 1 bit-for-bit policy construction and tie-breaking.
"""

from __future__ import annotations

import numpy as np

from .exceedance import (
    admission_count_probabilities,
    exceedance_probability,
    expected_exceedance,
    normalize_admission_count_prob,
)
from .quota_solver_sla import (
    TOL as V7_TOL,
    cumulative_capacity_coefficients,
    quota_from_upgrades,
    solve_quota_sla,
)


TOL = V7_TOL


def manuscript_domain(d_floor: float, tol: float = TOL) -> bool:
    """Return whether the positive-floor theorem domain is active."""
    return bool(float(d_floor) > float(tol))


def count_positive_service_levels(
    quota: np.ndarray,
    tol: float = TOL,
) -> int:
    """Count distinct strictly positive quota levels; zero allocation is excluded."""
    positive = np.asarray(quota, dtype=float)
    positive = positive[positive > float(tol)]
    levels: list[float] = []
    for value in positive:
        if not any(abs(float(value) - old) <= tol for old in levels):
            levels.append(float(value))
    return len(levels)


def _count_levels(quota: np.ndarray, tol: float = TOL) -> int:
    levels: list[float] = []
    for value in np.asarray(quota, dtype=float):
        if not any(abs(float(value) - old) <= tol for old in levels):
            levels.append(float(value))
    return len(levels)


def _probability_vector(
    n_buyer: int,
    admission_count_prob: np.ndarray | None,
    admitted_counts: np.ndarray | None,
    omega: float,
) -> np.ndarray:
    if admission_count_prob is not None and admitted_counts is not None:
        raise ValueError("pass admission_count_prob or admitted_counts, not both")
    if admitted_counts is not None:
        return admission_count_probabilities(admitted_counts, n_buyer)
    if admission_count_prob is not None:
        return normalize_admission_count_prob(admission_count_prob, n_buyer)
    if omega > 0.0:
        raise ValueError("positive omega requires an admission-count distribution")
    prob = np.zeros(n_buyer + 1, dtype=float)
    prob[0] = 1.0
    return prob


def _validate_inputs(
    c_coeff: np.ndarray,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    omega: float,
) -> np.ndarray:
    c = np.asarray(c_coeff, dtype=float)
    if c.ndim != 1 or c.size == 0 or not np.all(np.isfinite(c)):
        raise ValueError("c_coeff must be a nonempty finite one-dimensional array")
    if not isinstance(k_prefix, (int, np.integer)) or not 0 <= int(k_prefix) <= c.size:
        raise ValueError(f"k_prefix must lie in [0, {c.size}]")
    if not np.isfinite(capacity) or capacity < 0.0:
        raise ValueError("capacity must be finite and nonnegative")
    if not np.isfinite(d_floor) or not np.isfinite(d_upper):
        raise ValueError("quota bounds must be finite")
    if d_floor < 0.0 or d_upper < d_floor:
        raise ValueError("quota bounds must satisfy 0 <= d_floor <= d_upper")
    if not np.isfinite(omega) or omega < 0.0:
        raise ValueError("omega must be finite and nonnegative")
    if not np.isfinite(TOL) or TOL <= 0.0:
        raise RuntimeError("solver tolerance must be positive and finite")
    return c


def _decorate_result(
    result: dict,
    c: np.ndarray,
    prob: np.ndarray,
    capacity: float,
    d_floor: float,
    omega: float,
) -> dict:
    if "quota" not in result:
        return {**result, "omega": float(omega)}
    quota = np.asarray(result["quota"], dtype=float)
    overage = expected_exceedance(prob, quota, capacity)
    floor_quota = np.full(c.size, d_floor, dtype=float)
    floor_overage = expected_exceedance(prob, floor_quota, capacity)
    total = float(c @ quota - float(omega) * overage)
    baseline = float(c @ floor_quota - float(omega) * floor_overage)
    out = dict(result)
    out.update({
        "quota": quota,
        "omega": float(omega),
        "exceedance": overage,
        "overage": overage,
        "omega_exceedance": float(omega) * overage,
        "exceedance_probability": exceedance_probability(prob, quota, capacity),
        "total_objective": total,
        "net_objective": total,
        "baseline_objective": baseline,
    })
    if "objective" not in out:
        out["objective"] = total - baseline
    return out


def _solve_generic_epigraph_lp(
    c: np.ndarray,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    prob: np.ndarray,
    omega: float,
) -> dict:
    from scipy.optimize import linprog

    n_buyer = c.size
    residual = float(capacity) - int(k_prefix) * float(d_floor)
    if residual < -TOL:
        return {
            "status": "infeasible_floor",
            "b_eps": residual,
            "k_prefix": int(k_prefix),
            "omega": float(omega),
            "solver": "generic_epigraph_lp",
        }

    # Variables are delta_1,...,delta_n,t_0,...,t_n, with
    # t_a >= S_a-C and t_a >= 0.
    n_overage = n_buyer + 1
    lp_objective = np.concatenate((-np.cumsum(c), float(omega) * prob))
    rows: list[np.ndarray] = []
    bounds: list[float] = []

    row = np.zeros(n_buyer + n_overage)
    row[:n_buyer] = 1.0
    rows.append(row)
    bounds.append(float(d_upper - d_floor))

    row = np.zeros(n_buyer + n_overage)
    row[:n_buyer] = cumulative_capacity_coefficients(n_buyer, int(k_prefix))
    rows.append(row)
    bounds.append(residual)

    for admitted in range(n_buyer + 1):
        row = np.zeros(n_buyer + n_overage)
        row[:n_buyer] = cumulative_capacity_coefficients(n_buyer, admitted)
        row[n_buyer + admitted] = -1.0
        rows.append(row)
        bounds.append(float(capacity) - admitted * float(d_floor))

    res = linprog(
        c=lp_objective,
        A_ub=np.asarray(rows),
        b_ub=np.asarray(bounds),
        bounds=[(0.0, None)] * (n_buyer + n_overage),
        method="highs",
        options={
            "dual_feasibility_tolerance": 1e-9,
            "primal_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-12,
        },
    )
    if not res.success:
        return {
            "status": "lp_failed",
            "message": res.message,
            "solver": "generic_epigraph_lp",
        }

    delta = np.asarray(res.x[:n_buyer], dtype=float)
    delta[np.abs(delta) <= TOL] = 0.0
    quota = quota_from_upgrades(delta, d_floor)
    return {
        "status": "optimal",
        "delta": delta,
        "quota": quota,
        "n_upgrades": int(np.sum(delta > TOL)),
        "n_levels": _count_levels(quota, TOL),
        "b_eps": residual,
        "k_prefix": int(k_prefix),
        "capacity_use": float(np.sum(quota[: int(k_prefix)])),
        "span_use": float(delta.sum()),
        "solver": "generic_epigraph_lp",
    }


def solve_quota_omega(
    c_coeff: np.ndarray,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    admission_count_prob: np.ndarray | None = None,
    omega: float = 0.0,
    tol: float = TOL,
    *,
    admitted_counts: np.ndarray | None = None,
) -> dict:
    """Solve with the generic LP oracle; reproduce V7 exactly at omega=0."""
    c = _validate_inputs(c_coeff, k_prefix, capacity, d_floor, d_upper, omega)
    prob = _probability_vector(c.size, admission_count_prob, admitted_counts, omega)

    if int(k_prefix) * float(d_floor) > float(capacity) + tol:
        return {
            "status": "infeasible_floor",
            "b_eps": float(capacity) - int(k_prefix) * float(d_floor),
            "k_prefix": int(k_prefix),
            "omega": float(omega),
            "solver": "v7_exact_omega0" if float(omega) == 0.0 else "generic_epigraph_lp",
        }

    if float(omega) == 0.0:
        base = solve_quota_sla(
            c_coeff=c,
            k_prefix=int(k_prefix),
            capacity=float(capacity),
            d_floor=float(d_floor),
            d_upper=float(d_upper),
            tol=tol,
        )
        base = {**base, "solver": "v7_exact_omega0"}
        return _decorate_result(base, c, prob, capacity, d_floor, omega)

    result = _solve_generic_epigraph_lp(
        c, int(k_prefix), float(capacity), float(d_floor), float(d_upper),
        prob, float(omega),
    )
    return _decorate_result(result, c, prob, capacity, d_floor, omega)


solve_quota_generic_lp_omega = solve_quota_omega
solve_quota_omega_generic_lp = solve_quota_omega
solve_quota_sla_omega = solve_quota_omega
