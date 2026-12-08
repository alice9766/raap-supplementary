"""Step 4.5.4-A: sparse V8-omega solver versus the generic LP oracle.

Run from ``code``:

    python tests/test_sparse_vs_generic_lp_omega.py

The test writes a case-level CSV and a concise report at the package root.
It exits nonzero unless every comparable objective agrees within 1e-10 and
every manuscript-domain sparse solution respects the two-increment/
three-positive-level bound.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))

from ecr_raap.quota_solver_omega import (  # noqa: E402
    count_positive_service_levels,
    manuscript_domain,
    solve_quota_omega,
)
from ecr_raap.sparse_solver_omega import solve_sparse_quota_omega  # noqa: E402


TOL = 1e-10
CSV_PATH = PACKAGE_ROOT / "sparse_vs_generic_lp_validation.csv"
REPORT_PATH = PACKAGE_ROOT / "sparse_vs_generic_lp_report.md"


def _case(
    case_id: str,
    coefficient: np.ndarray,
    probability: np.ndarray,
    k_prefix: int,
    capacity: float,
    floor: float,
    cap: float,
    omega: float,
) -> dict:
    generic = solve_quota_omega(
        coefficient, k_prefix, capacity, floor, cap,
        admission_count_prob=probability, omega=omega,
    )
    sparse = solve_sparse_quota_omega(
        coefficient, k_prefix, capacity, floor, cap,
        admission_count_prob=probability, omega=omega,
    )
    status_match = generic["status"] == sparse["status"]
    gap = 0.0
    sparse_feasible = True
    level_bound = True
    increment_bound = True
    generic_j = np.nan
    sparse_j = np.nan
    if "quota" in generic and "quota" in sparse:
        generic_j = float(generic["total_objective"])
        sparse_j = float(sparse["total_objective"])
        gap = abs(generic_j - sparse_j)
        q = np.asarray(sparse["quota"], dtype=float)
        sparse_feasible = bool(
            np.all(np.diff(q) <= TOL)
            and np.all(q >= floor - TOL)
            and np.all(q <= cap + TOL)
            and float(np.sum(q[:k_prefix])) <= capacity + 1e-8
        )
        in_domain = manuscript_domain(floor, TOL)
        positive_levels = count_positive_service_levels(q, TOL)
        level_bound = (not in_domain) or positive_levels <= 3
        increment_bound = (not in_domain) or int(sparse["n_upgrades"]) <= 2
    passed = bool(
        status_match and gap < TOL and sparse_feasible
        and level_bound and increment_bound
    )
    return {
        "case_id": case_id,
        "n_buyers": int(coefficient.size),
        "k_prefix": int(k_prefix),
        "capacity": float(capacity),
        "quota_floor": float(floor),
        "quota_cap": float(cap),
        "omega": float(omega),
        "generic_status": generic["status"],
        "sparse_status": sparse["status"],
        "generic_J": generic_j,
        "sparse_J": sparse_j,
        "abs_J_gap": float(gap),
        "sparse_increments": int(sparse.get("n_upgrades", 0)),
        "sparse_levels": int(sparse.get("n_levels", 0)),
        "sparse_positive_levels": int(
            count_positive_service_levels(
                np.asarray(sparse.get("quota", []), dtype=float), TOL
            )
        ) if "quota" in sparse else 0,
        "manuscript_domain": manuscript_domain(floor, TOL),
        "candidate_vertices": int(sparse.get("candidate_vertices", 0)),
        "status_match": status_match,
        "sparse_feasible": sparse_feasible,
        "increment_bound": increment_bound,
        "level_bound": level_bound,
        "tolerance": TOL,
        "pass": passed,
    }


def _cases() -> list[dict]:
    rows: list[dict] = []
    rng = np.random.default_rng(2026080602)
    omega_grid = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)

    # Structured coverage of the campaign geometry, including K=0 and K=n.
    serial = 0
    for n_buyer in (1, 2, 4, 8, 16):
        for capacity in (max(0.5, n_buyer * 0.25), 8.0, 12.0, 14.0):
            for k_prefix in sorted({0, n_buyer // 2, n_buyer}):
                for omega in omega_grid:
                    serial += 1
                    coefficient = rng.normal(loc=1.0, scale=4.0, size=n_buyer)
                    probability = rng.dirichlet(np.full(n_buyer + 1, 0.7))
                    rows.append(_case(
                        f"structured_{serial:04d}", coefficient, probability,
                        k_prefix, capacity, 0.5, 3.0, omega,
                    ))

    # Random coefficient/distribution draws at the production buyer count.
    for draw in range(360):
        n_buyer = 16
        capacity = float(rng.choice((8.0, 12.0, 14.0)))
        k_prefix = int(rng.integers(0, n_buyer + 1))
        omega = float(rng.choice(omega_grid))
        coefficient = rng.normal(loc=0.0, scale=float(rng.uniform(0.2, 12.0)), size=n_buyer)
        probability = rng.dirichlet(np.full(n_buyer + 1, float(rng.uniform(0.2, 3.0))))
        rows.append(_case(
            f"random_{draw + 1:04d}", coefficient, probability,
            k_prefix, capacity, 0.5, 3.0, omega,
        ))
    return rows


def _write(rows: list[dict], error: str | None = None) -> bool:
    frame = pd.DataFrame(rows)
    frame.to_csv(CSV_PATH, index=False, float_format="%.17g")
    passed = bool(error is None and len(frame) > 0 and frame["pass"].all())
    comparable = frame[np.isfinite(frame["abs_J_gap"])] if len(frame) else frame
    max_gap = float(comparable["abs_J_gap"].max()) if len(comparable) else float("nan")
    lines = [
        "# Sparse solver versus generic LP: Step 4.5.4-A",
        "",
        f"- Status: {'PASS' if passed else 'FAIL'}",
        f"- Tolerance: {TOL:.1e} (strict inequality)",
        f"- Cases: {len(frame)}",
        f"- Maximum |J_sparse-J_LP|: {max_gap:.17g}",
        f"- Maximum manuscript-domain positive increments: "
        f"{int(frame.loc[frame['manuscript_domain'], 'sparse_increments'].max()) if len(frame) and frame['manuscript_domain'].any() else 0}",
        f"- Maximum manuscript-domain positive service levels: "
        f"{int(frame.loc[frame['manuscript_domain'], 'sparse_positive_levels'].max()) if len(frame) and frame['manuscript_domain'].any() else 0}",
        f"- Status mismatches: {int((~frame['status_match']).sum()) if len(frame) else 0}",
        f"- Feasibility failures: {int((~frame['sparse_feasible']).sum()) if len(frame) else 0}",
    ]
    if error:
        lines.extend(["", "## Execution error", "", "~~~text", error.rstrip(), "~~~"])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return passed


def main() -> None:
    rows: list[dict] = []
    try:
        rows = _cases()
        passed = _write(rows)
    except Exception:
        passed = _write(rows, traceback.format_exc())
    print("PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
