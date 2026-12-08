from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class QuotaSolution:
    quota: np.ndarray
    net_objective: float
    served_capacity: float
    positive_upgrades: int
    quota_levels: int
    jumps: int
    max_constraint_violation: float


def _count_levels(values: np.ndarray, tolerance: float) -> int:
    levels: list[float] = []
    for value in np.asarray(values, dtype=float):
        if not any(abs(float(value) - old) <= tolerance for old in levels):
            levels.append(float(value))
    return len(levels)


def _violation(
    quota: np.ndarray,
    admission: np.ndarray,
    capacity: float,
    floor: float,
    cap: float,
) -> float:
    values = [
        max(0.0, float(admission @ quota - capacity)),
        max(0.0, float(floor - np.min(quota))),
        max(0.0, float(np.max(quota) - cap)),
    ]
    if quota.size > 1:
        values.append(max(0.0, float(np.max(np.diff(quota)))))
    return float(max(values))


def solve_increment_lp(
    net: np.ndarray,
    admission: np.ndarray,
    capacity: float,
    floor: float,
    cap: float,
    tolerance: float = 1e-9,
) -> QuotaSolution:
    """Enumerate extreme points of the two-resource cumulative-upgrade LP."""
    net = np.asarray(net, dtype=float)
    admission = np.asarray(admission, dtype=float)
    if net.shape != admission.shape:
        raise ValueError("net and admission must have identical shape")
    residual = float(capacity - floor * np.sum(admission))
    if residual < -tolerance:
        raise ValueError("minimum quota is infeasible at this reserve")
    residual = max(0.0, residual)
    span = float(cap - floor)
    cumulative_net = np.cumsum(net)
    cumulative_admission = np.cumsum(admission)
    n = net.size

    best_value = 0.0
    best_z = np.zeros(n, dtype=float)

    # At most one positive upgrade; either aggregate constraint may be slack.
    amount = np.full(n, span, dtype=float)
    positive = cumulative_admission > tolerance
    amount[positive] = np.minimum(span, residual / cumulative_admission[positive])
    amount = np.maximum(amount, 0.0)
    one_values = cumulative_net * amount
    idx = int(np.argmax(one_values))
    if one_values[idx] > best_value + tolerance:
        best_value = float(one_values[idx])
        best_z[idx] = float(amount[idx])

    # Two positive upgrades require both resource constraints to bind.
    if residual > tolerance and span > tolerance:
        target = residual / span
        lower = np.flatnonzero(cumulative_admission < target - tolerance)
        upper = np.flatnonzero(cumulative_admission > target + tolerance)
        if lower.size and upper.size:
            ql = cumulative_admission[lower][:, None]
            qu = cumulative_admission[upper][None, :]
            denominator = qu - ql
            feasible = denominator > tolerance
            with np.errstate(divide="ignore", invalid="ignore"):
                z_lower = (qu * span - residual) / denominator
                z_upper = (residual - ql * span) / denominator
            feasible &= (z_lower >= -tolerance) & (z_upper >= -tolerance)
            values = (
                cumulative_net[lower][:, None] * z_lower
                + cumulative_net[upper][None, :] * z_upper
            )
            values[~feasible] = -np.inf
            flat = int(np.argmax(values))
            candidate = float(values.ravel()[flat])
            if candidate > best_value + tolerance:
                row, col = np.unravel_index(flat, values.shape)
                best_z[:] = 0.0
                best_z[lower[row]] = max(0.0, float(z_lower[row, col]))
                best_z[upper[col]] = max(0.0, float(z_upper[row, col]))
                best_value = candidate

    best_z[np.abs(best_z) <= tolerance] = 0.0
    quota = floor + np.cumsum(best_z[::-1])[::-1]
    return QuotaSolution(
        quota=quota,
        net_objective=float(net @ quota),
        served_capacity=float(admission @ quota),
        positive_upgrades=int(np.sum(best_z > tolerance)),
        quota_levels=_count_levels(quota, tolerance),
        jumps=int(np.sum(np.abs(np.diff(quota)) > tolerance)),
        max_constraint_violation=_violation(quota, admission, capacity, floor, cap),
    )


def solve_direct_lp(
    net: np.ndarray,
    admission: np.ndarray,
    capacity: float,
    floor: float,
    cap: float,
    tolerance: float = 1e-9,
) -> QuotaSolution:
    n = len(net)
    rows = [np.asarray(admission, dtype=float)]
    bounds = [float(capacity)]
    for i in range(n - 1):
        row = np.zeros(n, dtype=float)
        row[i] = -1.0
        row[i + 1] = 1.0
        rows.append(row)
        bounds.append(0.0)
    result = linprog(
        -np.asarray(net, dtype=float),
        A_ub=np.asarray(rows),
        b_ub=np.asarray(bounds),
        bounds=[(floor, cap)] * n,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    quota = np.asarray(result.x, dtype=float)
    return QuotaSolution(
        quota=quota,
        net_objective=float(np.asarray(net) @ quota),
        served_capacity=float(np.asarray(admission) @ quota),
        positive_upgrades=-1,
        quota_levels=_count_levels(quota, tolerance),
        jumps=int(np.sum(np.abs(np.diff(quota)) > tolerance)),
        max_constraint_violation=_violation(quota, admission, capacity, floor, cap),
    )




# =====================================================================
# LEGACY EXPECTED-CAPACITY HELPERS  (Corollary 4.3)
# The ordered fractional-knapsack argument ranks positions by the density
# g_j = c_j / q_j. Under the SLA formulation the capacity coefficients are
# tilde_q_j = 1{j <= K_eps}, so g_j is undefined for every j > K_eps and the
# density ordering that drives the greedy argument no longer exists.
# Retained for legacy expected-capacity reproduction ONLY.
# The SLA pipeline must never import or call these. Enforced by
# tests/test_sla_import_graph.py.
# =====================================================================
def legacy_expected_capacity_net_intensities(net: np.ndarray, admission: np.ndarray) -> np.ndarray:
    return np.divide(
        np.asarray(net, dtype=float),
        np.asarray(admission, dtype=float),
        out=np.full_like(np.asarray(net, dtype=float), -np.inf),
        where=np.asarray(admission, dtype=float) > 1e-14,
    )


def legacy_expected_capacity_ordered_intensities(net: np.ndarray, admission: np.ndarray, tolerance: float = 1e-9) -> bool:
    g = legacy_expected_capacity_net_intensities(net, admission)
    finite = np.isfinite(g)
    values = g[finite]
    return bool(values.size <= 1 or np.all(values[:-1] >= values[1:] - tolerance))


def legacy_expected_capacity_full_partial_floor_candidate(
    net: np.ndarray,
    admission: np.ndarray,
    capacity: float,
    floor: float,
    cap: float,
) -> np.ndarray:
    if floor * float(np.sum(admission)) > capacity + 1e-9:
        raise ValueError("minimum quota is infeasible")
    quota = np.full_like(np.asarray(net, dtype=float), floor)
    remaining = float(capacity - floor * np.sum(admission))
    intensity = legacy_expected_capacity_net_intensities(net, admission)
    for rank in range(quota.size):
        if remaining <= 1e-12 or intensity[rank] <= 0:
            break
        if admission[rank] <= 1e-14:
            continue
        increase = min(cap - floor, remaining / admission[rank])
        quota[rank] += increase
        remaining -= increase * admission[rank]
    return quota
