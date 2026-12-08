"""Exact optimizer for the RAAP class with at most two quota levels.

For a fixed outer policy and break rank m, the objective is a concave
piecewise-linear function of the high and low quotas (a, b).  Its break lines
are the realized-capacity equalities S_A(a,b)=C.  Evaluating the vertices of
the arrangement formed by those break lines and the feasible polygon is
therefore exact.  The geometry depends only on (n,m,K,C,floor,cap) and is
cached across the outer search.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


TOL = 1e-9


@dataclass(frozen=True)
class TwoLevelSolution:
    quota: np.ndarray
    objective: float
    break_rank: int
    high_quota: float
    low_quota: float
    quota_levels: int
    positive_upgrades: int
    max_constraint_violation: float
    candidate_vertices: int


def _validate_inputs(
    c_coeff: np.ndarray,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    admission_count_prob: np.ndarray,
    omega: float,
) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(c_coeff, dtype=float)
    prob = np.asarray(admission_count_prob, dtype=float)
    if c.ndim != 1 or c.size < 2 or not np.isfinite(c).all():
        raise ValueError("c_coeff must be a finite vector of length at least two")
    if prob.shape != (c.size + 1,) or not np.isfinite(prob).all():
        raise ValueError("admission_count_prob must have length n+1")
    if np.any(prob < -1e-12) or not np.isclose(prob.sum(), 1.0, atol=1e-10):
        raise ValueError("admission_count_prob must be nonnegative and sum to one")
    if not 0 <= int(k_prefix) <= c.size:
        raise ValueError("k_prefix must lie in 0..n")
    if not np.isfinite(capacity) or float(capacity) < 0.0:
        raise ValueError("capacity must be finite and nonnegative")
    if not np.isfinite(d_floor) or not np.isfinite(d_upper):
        raise ValueError("quota bounds must be finite")
    if float(d_floor) < 0.0 or float(d_upper) < float(d_floor):
        raise ValueError("quota bounds are invalid")
    if not np.isfinite(omega) or float(omega) < 0.0:
        raise ValueError("omega must be finite and nonnegative")
    return c, np.maximum(prob, 0.0) / float(np.maximum(prob, 0.0).sum())


def _line_intersection(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
    tol: float,
) -> tuple[float, float] | None:
    matrix = np.asarray([[first[0], first[1]], [second[0], second[1]]], dtype=float)
    rhs = np.asarray([first[2], second[2]], dtype=float)
    determinant = float(np.linalg.det(matrix))
    if abs(determinant) <= tol:
        return None
    value = np.linalg.solve(matrix, rhs)
    if not np.isfinite(value).all():
        return None
    return float(value[0]), float(value[1])


def _feasible_ab(
    a: float,
    b: float,
    m: int,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    tol: float,
) -> bool:
    sla = min(m, k_prefix) * a + max(k_prefix - m, 0) * b
    return bool(
        d_floor - tol <= b <= a + tol
        and a <= d_upper + tol
        and b <= d_upper + tol
        and sla <= capacity + 20.0 * tol
    )


@lru_cache(maxsize=2048)
def _cached_vertices_for_break(
    n_buyer: int,
    break_rank: int,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    tol: float,
) -> np.ndarray:
    n = int(n_buyer)
    m = int(break_rank)
    k = int(k_prefix)
    if not 1 <= m < n:
        raise ValueError("break_rank must lie in 1..n-1")

    # Each tuple represents left*a + right*b = rhs.  The first five are the
    # feasible-polygon boundaries; the remainder are capacity break lines.
    lines: list[tuple[float, float, float]] = [
        (1.0, 0.0, float(d_floor)),
        (1.0, 0.0, float(d_upper)),
        (0.0, 1.0, float(d_floor)),
        (0.0, 1.0, float(d_upper)),
        (1.0, -1.0, 0.0),
    ]
    if k > 0:
        lines.append((float(min(m, k)), float(max(k - m, 0)), float(capacity)))
    for admitted in range(1, n + 1):
        lines.append((
            float(min(admitted, m)),
            float(max(admitted - m, 0)),
            float(capacity),
        ))

    points: dict[tuple[float, float], tuple[float, float]] = {}
    for i, first in enumerate(lines):
        for second in lines[i + 1:]:
            value = _line_intersection(first, second, tol)
            if value is None:
                continue
            a, b = value
            if _feasible_ab(a, b, m, k, capacity, d_floor, d_upper, tol):
                a = float(np.clip(a, d_floor, d_upper))
                b = float(np.clip(b, d_floor, d_upper))
                if b > a and b <= a + 20.0 * tol:
                    b = a
                points[(round(a, 13), round(b, 13))] = (a, b)

    if not points:
        return np.empty((0, 2), dtype=float)
    vertices = np.asarray([points[key] for key in sorted(points)], dtype=float)
    vertices.setflags(write=False)
    return vertices


def quota_levels(quota: np.ndarray, tol: float = TOL) -> int:
    values: list[float] = []
    for value in np.asarray(quota, dtype=float):
        if not any(abs(float(value) - old) <= tol for old in values):
            values.append(float(value))
    return len(values)


def positive_upgrades(quota: np.ndarray, d_floor: float, tol: float = TOL) -> int:
    d = np.asarray(quota, dtype=float)
    delta = np.empty_like(d)
    delta[:-1] = d[:-1] - d[1:]
    delta[-1] = d[-1] - float(d_floor)
    return int(np.sum(delta > tol))


def solve_two_level_quota_omega(
    c_coeff: np.ndarray,
    k_prefix: int,
    capacity: float,
    d_floor: float,
    d_upper: float,
    admission_count_prob: np.ndarray,
    omega: float,
    tol: float = TOL,
) -> TwoLevelSolution:
    """Solve the up-to-two-level quota problem exactly over all break ranks."""
    c, prob = _validate_inputs(
        c_coeff, k_prefix, capacity, d_floor, d_upper,
        admission_count_prob, omega,
    )
    n = c.size
    if int(k_prefix) * float(d_floor) > float(capacity) + tol:
        raise ValueError("minimum quota is infeasible under the SLA prefix")

    best: tuple[tuple, TwoLevelSolution] | None = None
    total_vertices = 0
    for m in range(1, n):
        vertices = _cached_vertices_for_break(
            n, m, int(k_prefix), float(capacity), float(d_floor),
            float(d_upper), float(tol),
        )
        if vertices.size == 0:
            continue
        total_vertices += int(vertices.shape[0])
        a = vertices[:, 0]
        b = vertices[:, 1]
        c_high = float(np.sum(c[:m]))
        c_low = float(np.sum(c[m:]))
        admitted = np.arange(n + 1, dtype=float)
        alpha = np.minimum(admitted, float(m))
        beta = np.maximum(admitted - float(m), 0.0)
        loads = a[:, None] * alpha[None, :] + b[:, None] * beta[None, :]
        overage = np.maximum(loads - float(capacity), 0.0) @ prob
        objective = c_high * a + c_low * b - float(omega) * overage
        best_value = float(np.max(objective))
        eligible = np.flatnonzero(objective >= best_value - tol)
        for index in eligible:
            high = float(a[index])
            low = float(b[index])
            quota = np.concatenate((
                np.full(m, high, dtype=float),
                np.full(n - m, low, dtype=float),
            ))
            levels = quota_levels(quota, tol)
            upgrades = positive_upgrades(quota, d_floor, tol)
            sla = float(np.sum(quota[:int(k_prefix)]))
            violation = max(
                0.0,
                sla - float(capacity),
                float(d_floor) - float(np.min(quota)),
                float(np.max(quota)) - float(d_upper),
                float(np.max(np.diff(quota), initial=-np.inf)),
            )
            solution = TwoLevelSolution(
                quota=quota,
                objective=float(objective[index]),
                break_rank=int(m),
                high_quota=high,
                low_quota=low,
                quota_levels=levels,
                positive_upgrades=upgrades,
                max_constraint_violation=float(violation),
                candidate_vertices=0,
            )
            tie_key = (
                -solution.objective,
                solution.quota_levels,
                solution.break_rank,
                round(solution.high_quota, 13),
                round(solution.low_quota, 13),
            )
            if best is None or tie_key < best[0]:
                best = (tie_key, solution)

    if best is None:
        raise RuntimeError("no feasible two-level vertex was found")
    chosen = best[1]
    return TwoLevelSolution(
        quota=chosen.quota,
        objective=chosen.objective,
        break_rank=chosen.break_rank,
        high_quota=chosen.high_quota,
        low_quota=chosen.low_quota,
        quota_levels=chosen.quota_levels,
        positive_upgrades=chosen.positive_upgrades,
        max_constraint_violation=chosen.max_constraint_violation,
        candidate_vertices=total_vertices,
    )


def break_rank_from_quota(quota: np.ndarray, tol: float = TOL) -> int:
    d = np.asarray(quota, dtype=float)
    changes = np.flatnonzero(d[:-1] - d[1:] > tol)
    return 0 if changes.size == 0 else int(changes[0] + 1)
