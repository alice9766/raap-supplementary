"""
quota_solver_sla.py
Exact inner quota solver under the SLA prefix capacity constraint.

Theorem 4.2':  with K = K_eps(kappa, r),
    B_eps   = C - K * d_floor
    H_m^eps = min(m, K)              (1-indexed m; SATURATES at K, never 0)
the transformed problem is

    max_{delta >= 0}  sum_m G_m delta_m
    s.t.              sum_m delta_m            <= D  = d_upper - d_floor
                      sum_m H_m^eps delta_m    <= B_eps

Two aggregate rows => an optimal extreme point has at most two positive
upgrades => at most three distinct quota levels including the floor.

Critical: H_m = min(m, K), NOT 1{m <= K} and NOT 0 for m > K. An upgrade at
position m > K still raises d_1..d_m, of which exactly K lie in the constrained
prefix.
"""

from __future__ import annotations

import numpy as np


TOL = 1e-10


def cumulative_capacity_coefficients(n_buyer: int, k_prefix: int) -> np.ndarray:
    """H_m = min(m, K) for m = 1..n_buyer, returned 0-indexed."""
    if k_prefix < 0 or k_prefix > n_buyer:
        raise ValueError(f"k_prefix must lie in [0, {n_buyer}]; got {k_prefix}.")
    return np.array([min(m + 1, k_prefix) for m in range(n_buyer)], dtype=float)


def quota_from_upgrades(delta: np.ndarray, d_floor: float) -> np.ndarray:
    """d_j = d_floor + sum_{m >= j} delta_m."""
    return d_floor + np.cumsum(delta[::-1])[::-1]


def _objective(g_cum: np.ndarray, delta: np.ndarray) -> float:
    return float(np.dot(g_cum, delta))


def solve_quota_sla(
    c_coeff: np.ndarray,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    tol: float = TOL,
) -> dict:
    """Exact finite-candidate solution of the SLA-constrained quota LP.

    c_coeff : per-rank net payoff c_j = a_j - lambda * h_j  (optionally minus
              c^s * q_j for a linear per-unit service cost).
    """
    c = np.asarray(c_coeff, dtype=float)
    n_buyer = c.size

    span = d_upper - d_floor
    b_eps = capacity - k_prefix * d_floor
    h_cum = cumulative_capacity_coefficients(n_buyer, k_prefix)
    g_cum = np.cumsum(c)

    if b_eps < -tol:
        return {
            "status": "infeasible_floor",
            "b_eps": b_eps,
            "k_prefix": k_prefix,
        }

    if span <= tol:
        delta = np.zeros(n_buyer)
        return {
            "status": "floor_only",
            "delta": delta,
            "quota": quota_from_upgrades(delta, d_floor),
            "objective": 0.0,
            "n_upgrades": 0,
            "n_levels": 1,
            "b_eps": b_eps,
            "k_prefix": k_prefix,
        }

    best_obj = 0.0
    best_delta = np.zeros(n_buyer)

    # --- one-upgrade candidates (vectorized) ---
    # capacity row slack where H_m == 0; otherwise B_eps / H_m
    amount = np.full(n_buyer, span, dtype=float)
    positive = h_cum > tol
    amount[positive] = np.minimum(span, b_eps / h_cum[positive])
    amount = np.maximum(amount, 0.0)
    one_values = g_cum * amount
    idx = int(np.argmax(one_values))
    if one_values[idx] > best_obj + tol:
        best_obj = float(one_values[idx])
        best_delta = np.zeros(n_buyer)
        best_delta[idx] = float(amount[idx])

    # --- two-upgrade candidates (vectorized; both aggregate rows bind) ---
    # H is nondecreasing and saturates at K, so H_m < H_l implies m < l and m < K.
    if b_eps > tol and span > tol:
        target = b_eps / span
        lower = np.flatnonzero(h_cum < target - tol)
        upper = np.flatnonzero(h_cum > target + tol)
        if lower.size and upper.size:
            hl_ = h_cum[lower][:, None]
            hu_ = h_cum[upper][None, :]
            denom = hu_ - hl_
            feasible = denom > tol
            with np.errstate(divide="ignore", invalid="ignore"):
                d_low = (hu_ * span - b_eps) / denom
                d_up = (b_eps - hl_ * span) / denom
            feasible &= (d_low >= -tol) & (d_up >= -tol)
            values = g_cum[lower][:, None] * d_low + g_cum[upper][None, :] * d_up
            values = np.where(feasible, values, -np.inf)
            flat = int(np.argmax(values))
            cand = float(values.ravel()[flat])
            if cand > best_obj + tol:
                row, col = np.unravel_index(flat, values.shape)
                best_delta = np.zeros(n_buyer)
                best_delta[lower[row]] = max(0.0, float(d_low[row, col]))
                best_delta[upper[col]] = max(0.0, float(d_up[row, col]))
                best_obj = cand

    best_delta[np.abs(best_delta) <= tol] = 0.0

    quota = quota_from_upgrades(best_delta, d_floor)
    n_up = int(np.sum(best_delta > tol))

    result = {
        "status": "optimal",
        "delta": best_delta,
        "quota": quota,
        "objective": best_obj,
        "n_upgrades": n_up,
        "n_levels": int(np.unique(np.round(quota, 9)).size),
        "b_eps": b_eps,
        "k_prefix": k_prefix,
        "capacity_use": float(np.dot(h_cum, best_delta) + k_prefix * d_floor),
        "span_use": float(np.sum(best_delta)),
    }

    assert result["n_upgrades"] <= 2, "Theorem 4.2' violated: >2 positive upgrades."
    assert result["n_levels"] <= 3, "Theorem 4.2' violated: >3 quota levels."
    assert result["capacity_use"] <= capacity + 1e-6, "SLA prefix constraint violated."
    return result


def solve_quota_generic_lp(
    c_coeff: np.ndarray,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
) -> dict:
    """Generic LP oracle, retained purely as an exactness audit."""
    from scipy.optimize import linprog

    c = np.asarray(c_coeff, dtype=float)
    n_buyer = c.size
    span = d_upper - d_floor
    b_eps = capacity - k_prefix * d_floor
    h_cum = cumulative_capacity_coefficients(n_buyer, k_prefix)
    g_cum = np.cumsum(c)

    if b_eps < -TOL:
        return {"status": "infeasible_floor"}

    res = linprog(
        c=-g_cum,
        A_ub=np.vstack([np.ones(n_buyer), h_cum]),
        b_ub=np.array([span, b_eps]),
        bounds=[(0.0, None)] * n_buyer,
        method="highs",
    )
    if not res.success:
        return {"status": "lp_failed", "message": res.message}

    delta = res.x
    return {
        "status": "optimal",
        "delta": delta,
        "quota": quota_from_upgrades(delta, d_floor),
        "objective": float(np.dot(g_cum, delta)),
    }
