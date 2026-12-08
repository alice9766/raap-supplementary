from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent / "raap_readonly" / "RAAP_Reproducible_Project_Package_v1.0"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(PACKAGE / "code" / "src"))

from two_level_solver import solve_two_level_quota_omega


def _linprog_for_break(c, prob, m, k, capacity, floor, cap, omega):
    n = len(c)
    admitted = np.arange(n + 1, dtype=float)
    alpha = np.minimum(admitted, float(m))
    beta = np.maximum(admitted - float(m), 0.0)
    objective = np.concatenate(([
        -float(np.sum(c[:m])),
        -float(np.sum(c[m:])),
    ], float(omega) * prob))
    rows = []
    bounds = []
    row = np.zeros(n + 3)
    row[1] = 1.0
    row[0] = -1.0
    rows.append(row)
    bounds.append(0.0)
    if k > 0:
        row = np.zeros(n + 3)
        row[0] = min(m, k)
        row[1] = max(k - m, 0)
        rows.append(row)
        bounds.append(capacity)
    for admitted_count in range(n + 1):
        row = np.zeros(n + 3)
        row[0] = alpha[admitted_count]
        row[1] = beta[admitted_count]
        row[2 + admitted_count] = -1.0
        rows.append(row)
        bounds.append(capacity)
    result = linprog(
        objective,
        A_ub=np.asarray(rows),
        b_ub=np.asarray(bounds),
        bounds=[(floor, cap), (floor, cap)] + [(0.0, None)] * (n + 1),
        method="highs",
    )
    assert result.success, result.message
    return -float(result.fun)


def test_vertex_solver_matches_independent_linear_programs():
    rng = np.random.default_rng(20260911)
    for n in (4, 7):
        for _ in range(8):
            c = rng.normal(loc=0.4, scale=1.1, size=n)
            prob = rng.dirichlet(np.ones(n + 1))
            k = int(rng.integers(0, n + 1))
            floor = 0.5
            cap = 3.0
            capacity = max(float(k) * floor, float(rng.uniform(2.5, 8.0)))
            omega = float(rng.uniform(0.1, 2.0))
            solution = solve_two_level_quota_omega(
                c, k, capacity, floor, cap, prob, omega,
            )
            independent = max(
                _linprog_for_break(c, prob, m, k, capacity, floor, cap, omega)
                for m in range(1, n)
            )
            assert abs(solution.objective - independent) <= 2e-8
            assert solution.max_constraint_violation <= 1e-8
            assert solution.quota_levels <= 2


def test_two_level_solver_can_choose_uniform_or_strict_two_level():
    prob = np.asarray([0.0, 0.0, 0.0, 0.3, 0.7])
    uniform = solve_two_level_quota_omega(
        np.ones(4), 4, 4.0, 0.5, 3.0, prob, 1.0,
    )
    assert uniform.quota_levels == 1

    strict = solve_two_level_quota_omega(
        np.asarray([4.0, 4.0, -1.0, -1.0]),
        4, 4.0, 0.5, 3.0, prob, 0.2,
    )
    assert strict.quota_levels == 2
    assert strict.high_quota > strict.low_quota


def test_infeasible_floor_is_rejected():
    with np.testing.assert_raises(ValueError):
        solve_two_level_quota_omega(
            np.ones(4), 4, 1.0, 0.5, 3.0,
            np.full(5, 0.2), 1.0,
        )
