"""Exact sparse solver for the V8-omega quota problem.

For a fixed crossing region q, expected exceedance is linear in the quota
upgrades.  The implementation inspects a broad active-row superset formed by
quota span and the two adjacent crossing boundaries.  Under the manuscript
domain ``d_floor > tol``, the two adjacent boundaries cannot bind
simultaneously because ``S_{q+1}-S_q >= d_floor > 0``.  Full regional
feasibility therefore leaves at most two positive upgrades and at most three
distinct positive service levels.

The broader active-row enumeration is retained as a generic implementation
path.  The finite vertex set depends only on physical quota constraints and is
cached because the outer sensitivity campaign solves many objectives on the
same (n,K,C,floor,cap) geometry.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from .exceedance import expected_exceedance
from .quota_solver_omega import (
    TOL,
    _count_levels,
    count_positive_service_levels,
    manuscript_domain,
    _decorate_result,
    _probability_vector,
    _validate_inputs,
)
from .quota_solver_sla import (
    cumulative_capacity_coefficients,
    quota_from_upgrades,
    solve_quota_sla,
)


def _region_inequalities(
    n_buyer: int,
    q_region: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return A,b for A delta <= b in crossing region q."""
    rows = [np.ones(n_buyer, dtype=float)]
    bounds = [float(d_upper - d_floor)]
    if q_region > 0:
        rows.append(cumulative_capacity_coefficients(n_buyer, q_region))
        bounds.append(float(capacity - q_region * d_floor))
    if q_region < n_buyer:
        rows.append(-cumulative_capacity_coefficients(n_buyer, q_region + 1))
        bounds.append(float(-(capacity - (q_region + 1) * d_floor)))
    return np.asarray(rows, dtype=float), np.asarray(bounds, dtype=float)


def _feasible(
    delta: np.ndarray,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    tol: float,
) -> bool:
    return bool(
        np.all(delta >= -tol)
        and np.all(a_ub @ delta <= b_ub + 20.0 * tol)
    )


def _region_row_labels(n_buyer: int, q_region: int) -> tuple[str, ...]:
    """Labels matching the row order returned by ``_region_inequalities``."""
    labels = ["span"]
    if q_region > 0:
        labels.append(f"S_{q_region}<=C")
    if q_region < n_buyer:
        labels.append(f"S_{q_region + 1}>=C")
    return tuple(labels)


def _regional_sparse_vertex_records(
    n_buyer: int,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    tol: float,
):
    """Yield audit records for the broad regional basic-candidate superset.

    The record exposes active aggregate rows and active variables so boundary
    audits can map code branches to Corollary 4.6 without changing production
    candidate geometry.
    """
    zero = np.zeros(n_buyer, dtype=float)
    if _feasible(zero, a_ub, b_ub, tol):
        yield {
            "delta": zero,
            "active_rows": tuple(),
            "active_vars": tuple(),
            "source": "zero_support",
        }

    aggregate_rows = range(a_ub.shape[0])
    variables = range(n_buyer)
    for n_positive in range(1, min(3, a_ub.shape[0], n_buyer) + 1):
        for active_rows in combinations(aggregate_rows, n_positive):
            row_idx = np.asarray(active_rows, dtype=int)
            for active_vars in combinations(variables, n_positive):
                var_idx = np.asarray(active_vars, dtype=int)
                matrix = a_ub[np.ix_(row_idx, var_idx)]
                if np.linalg.matrix_rank(matrix, tol=tol) < n_positive:
                    continue
                try:
                    values = np.linalg.solve(matrix, b_ub[row_idx])
                except np.linalg.LinAlgError:
                    continue
                delta = np.zeros(n_buyer, dtype=float)
                delta[var_idx] = values
                delta[np.abs(delta) <= tol] = 0.0
                if _feasible(delta, a_ub, b_ub, tol):
                    delta = np.maximum(delta, 0.0)
                    support = tuple(np.flatnonzero(delta > tol).tolist())
                    source = (
                        "one_support" if len(support) == 1
                        else "two_support" if len(support) == 2
                        else "three_support" if len(support) == 3
                        else "zero_support_downgrade"
                    )
                    yield {
                        "delta": delta,
                        "active_rows": tuple(int(x) for x in active_rows),
                        "active_vars": tuple(int(x) for x in active_vars),
                        "source": source,
                    }


def _regional_sparse_vertices(
    n_buyer: int,
    a_ub: np.ndarray,
    b_ub: np.ndarray,
    tol: float,
):
    """Enumerate a broad regional basic-candidate superset.

    With a positive quota floor, feasibility eliminates candidates that would
    require both adjacent crossing boundaries to bind, so feasible regional
    extreme points have at most two positive upgrades.
    """
    for record in _regional_sparse_vertex_records(n_buyer, a_ub, b_ub, tol):
        yield record["delta"]


def _tie_key(delta: np.ndarray, q_region: int, tol: float) -> tuple:
    return (
        int(np.sum(delta > tol)),
        int(q_region),
        tuple(np.round(np.asarray(delta, dtype=float), 13)),
    )


@lru_cache(maxsize=256)
def _cached_vertices(
    n_buyer: int,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    unique: dict[tuple[float, ...], tuple[np.ndarray, int]] = {}
    for q_region in range(int(k_prefix), int(n_buyer) + 1):
        a_ub, b_ub = _region_inequalities(
            n_buyer, q_region, capacity, d_floor, d_upper
        )
        for delta in _regional_sparse_vertices(n_buyer, a_ub, b_ub, tol):
            dedup = tuple(np.round(delta, 13))
            old = unique.get(dedup)
            if old is None or _tie_key(delta, q_region, tol) < _tie_key(old[0], old[1], tol):
                unique[dedup] = (delta.copy(), int(q_region))

    if not unique:
        return np.empty((0, n_buyer), dtype=float), np.empty(0, dtype=int)

    ordered = sorted(unique.values(), key=lambda item: _tie_key(item[0], item[1], tol))
    deltas = np.asarray([item[0] for item in ordered], dtype=float)
    regions = np.asarray([item[1] for item in ordered], dtype=int)
    deltas.setflags(write=False)
    regions.setflags(write=False)
    return deltas, regions


def candidate_vertex_count(
    n_buyer: int,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    tol: float = TOL,
) -> int:
    """Expose the cached candidate count for runtime and completeness audits."""
    vertices, _ = _cached_vertices(
        int(n_buyer), int(k_prefix), float(capacity), float(d_floor),
        float(d_upper), float(tol),
    )
    return int(vertices.shape[0])


def solve_sparse_quota_omega(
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
    """Solve exactly by evaluating the cached regional basic candidates.

    In the manuscript domain ``d_floor > tol``, the returned representative is
    required to have at most two positive upgrades and three positive service
    levels.  At ``omega == 0`` the frozen V7 exact branch is used directly.
    """
    c = _validate_inputs(c_coeff, k_prefix, capacity, d_floor, d_upper, omega)
    n_buyer = c.size
    prob = _probability_vector(n_buyer, admission_count_prob, admitted_counts, omega)

    if int(k_prefix) * float(d_floor) > float(capacity) + tol:
        return {
            "status": "infeasible_floor",
            "b_eps": float(capacity) - int(k_prefix) * float(d_floor),
            "k_prefix": int(k_prefix),
            "omega": float(omega),
            "solver": "sparse_regional_vertices",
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

    span = float(d_upper - d_floor)
    if span <= tol:
        delta = np.zeros(n_buyer, dtype=float)
        result = {
            "status": "floor_only",
            "delta": delta,
            "quota": quota_from_upgrades(delta, d_floor),
            "objective": 0.0,
            "n_upgrades": 0,
            "n_levels": 1,
            "b_eps": float(capacity) - int(k_prefix) * float(d_floor),
            "k_prefix": int(k_prefix),
            "region": int(n_buyer),
            "candidate_vertices": 1,
            "solver": "sparse_regional_vertices",
        }
        return _decorate_result(result, c, prob, capacity, d_floor, omega)

    deltas, regions = _cached_vertices(
        int(n_buyer), int(k_prefix), float(capacity), float(d_floor),
        float(d_upper), float(tol),
    )
    if deltas.shape[0] == 0:
        return {
            "status": "lp_failed",
            "message": "no feasible sparse regional vertex",
            "solver": "sparse_regional_vertices",
        }

    quotas = float(d_floor) + np.cumsum(deltas[:, ::-1], axis=1)[:, ::-1]
    loads = np.column_stack((np.zeros(quotas.shape[0]), np.cumsum(quotas, axis=1)))
    overages = np.maximum(loads - float(capacity), 0.0) @ prob
    values = quotas @ c - float(omega) * overages
    best_value = float(np.max(values))
    eligible = np.flatnonzero(values >= best_value - tol)
    idx = int(eligible[0])

    best_delta = np.asarray(deltas[idx], dtype=float).copy()
    best_delta[np.abs(best_delta) <= tol] = 0.0
    quota = np.asarray(quotas[idx], dtype=float).copy()
    h_sla = cumulative_capacity_coefficients(n_buyer, int(k_prefix))
    capacity_use = float(
        h_sla @ best_delta + int(k_prefix) * float(d_floor)
    )
    floor_quota = np.full(n_buyer, d_floor, dtype=float)
    floor_value = float(
        c @ floor_quota
        - float(omega) * expected_exceedance(prob, floor_quota, capacity)
    )
    result = {
        "status": "optimal",
        "delta": best_delta,
        "quota": quota,
        "objective": float(best_value - floor_value),
        "n_upgrades": int(np.sum(best_delta > tol)),
        "n_levels": _count_levels(quota, tol),
        "b_eps": float(capacity) - int(k_prefix) * float(d_floor),
        "k_prefix": int(k_prefix),
        "capacity_use": capacity_use,
        "span_use": float(best_delta.sum()),
        "region": int(regions[idx]),
        "candidate_vertices": int(deltas.shape[0]),
        "solver": "sparse_regional_vertices",
    }
    result["n_positive_levels"] = count_positive_service_levels(quota, tol)
    result["manuscript_domain"] = manuscript_domain(d_floor, tol)
    if result["manuscript_domain"]:
        assert result["n_upgrades"] <= 2, (
            "positive-floor sparse theorem violated: >2 positive upgrades"
        )
        assert result["n_positive_levels"] <= 3, (
            "positive-floor service-level bound violated: >3 positive levels"
        )
    assert capacity_use <= float(capacity) + 1e-7, "SLA prefix constraint violated"
    return _decorate_result(result, c, prob, capacity, d_floor, omega)


solve_quota_omega_sparse = solve_sparse_quota_omega
solve_quota_omega = solve_sparse_quota_omega
