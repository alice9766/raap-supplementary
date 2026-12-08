"""Step 2.1-C deterministic boundary audit for the V8-omega sparse solver.

This audit targets the regional candidate generator directly where a global
solver could select another region.  It also checks global sparse/generic-LP
objective parity and original feasibility.  It does not rerun economic-policy
experiments.
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))

from ecr_raap.exceedance import expected_exceedance  # noqa: E402
from ecr_raap.quota_solver_omega import (  # noqa: E402
    TOL,
    count_positive_service_levels,
    manuscript_domain,
    solve_quota_omega,
)
from ecr_raap.quota_solver_sla import (  # noqa: E402
    cumulative_capacity_coefficients,
    quota_from_upgrades,
    solve_quota_sla,
)
from ecr_raap.sparse_solver_omega import (  # noqa: E402
    _cached_vertices,
    _region_inequalities,
    _region_row_labels,
    _regional_sparse_vertex_records,
    solve_sparse_quota_omega,
)

ATOL = 1e-10
RTOL = 1e-10
CSV_PATH = PACKAGE_ROOT / "STEP_2_1_C_BOUNDARY_CASES.csv"
REPORT_PATH = PACKAGE_ROOT / "STEP_2_1_C_BOUNDARY_TEST_REPORT.md"
LOG_PATH = PACKAGE_ROOT / "STEP_2_1_C_TEST_LOG.txt"


def _tolerance(value: float) -> float:
    return ATOL + RTOL * max(1.0, abs(float(value)))


def _support(delta: np.ndarray) -> tuple[int, ...]:
    return tuple(int(i) for i in np.flatnonzero(np.asarray(delta) > TOL))


def _global_objective(
    c: np.ndarray,
    prob: np.ndarray,
    delta: np.ndarray,
    floor: float,
    capacity: float,
    omega: float,
) -> float:
    quota = quota_from_upgrades(np.asarray(delta, dtype=float), floor)
    return float(c @ quota - omega * expected_exceedance(prob, quota, capacity))


def _regional_objective(
    c: np.ndarray,
    prob: np.ndarray,
    delta: np.ndarray,
    floor: float,
    capacity: float,
    omega: float,
    q: int,
) -> float:
    n = c.size
    g = np.cumsum(c)
    k_base = float(floor * np.sum(c))
    w = np.zeros(n, dtype=float)
    region_constant = k_base
    for admitted in range(q + 1, n + 1):
        h = cumulative_capacity_coefficients(n, admitted)
        w += prob[admitted] * h
        region_constant -= omega * prob[admitted] * (admitted * floor - capacity)
    return float(region_constant + (g - omega * w) @ delta)


def _region_residual(delta: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return 0.0
    return float(np.max(a @ np.asarray(delta, dtype=float) - b))


def _original_feasibility(
    quota: np.ndarray,
    k_prefix: int,
    capacity: float,
    floor: float,
    cap: float,
) -> tuple[bool, float]:
    quota = np.asarray(quota, dtype=float)
    residuals = [
        float(np.max(np.diff(quota), initial=-np.inf)),
        float(floor - np.min(quota)),
        float(np.max(quota) - cap),
        float(np.sum(quota[:k_prefix]) - capacity),
    ]
    max_residual = max(residuals)
    return bool(max_residual <= 1e-8), max_residual


def _records(n: int, q: int, capacity: float, floor: float, cap: float):
    a, b = _region_inequalities(n, q, capacity, floor, cap)
    records = list(_regional_sparse_vertex_records(n, a, b, TOL))
    return a, b, _region_row_labels(n, q), records


def _row(
    case: str,
    layer: str,
    passed: bool,
    detail: str,
    *,
    triggered: bool = True,
    sparse_j: float | None = None,
    generic_j: float | None = None,
    gap: float | None = None,
    feasibility_residual: float | None = None,
    support_size: int | None = None,
    positive_levels: int | None = None,
    q_region: int | None = None,
) -> dict:
    return {
        "case": case,
        "test_layer": layer,
        "triggered": bool(triggered),
        "q_region": q_region,
        "sparse_J": sparse_j,
        "generic_LP_J": generic_j,
        "abs_J_gap": gap,
        "feasibility_residual": feasibility_residual,
        "support_size": support_size,
        "positive_service_levels": positive_levels,
        "pass": bool(triggered and passed),
        "detail": detail,
    }


def _solver_parity_case(
    case: str,
    c: np.ndarray,
    prob: np.ndarray,
    k_prefix: int,
    capacity: float,
    floor: float,
    cap: float,
    omega: float,
) -> dict:
    sparse = solve_sparse_quota_omega(
        c, k_prefix, capacity, floor, cap,
        admission_count_prob=prob, omega=omega,
    )
    generic = solve_quota_omega(
        c, k_prefix, capacity, floor, cap,
        admission_count_prob=prob, omega=omega,
    )
    if "quota" not in sparse or "quota" not in generic:
        same_status_family = (
            sparse["status"] in {"infeasible_floor", "lp_failed"}
            and generic["status"] in {"infeasible_floor", "lp_failed"}
        )
        return _row(
            case, "global_solver", same_status_family,
            f"sparse={sparse['status']}; generic={generic['status']}",
            sparse_j=math.nan, generic_j=math.nan, gap=0.0,
        )
    sparse_j = float(sparse["total_objective"])
    generic_j = float(generic["total_objective"])
    gap = abs(sparse_j - generic_j)
    quota = np.asarray(sparse["quota"], dtype=float)
    feasible, residual = _original_feasibility(
        quota, k_prefix, capacity, floor, cap
    )
    increments = int(sparse.get("n_upgrades", np.sum(np.asarray(sparse["delta"]) > TOL)))
    positive_levels = count_positive_service_levels(quota, TOL)
    domain_bound = (
        (not manuscript_domain(floor, TOL))
        or (increments <= 2 and positive_levels <= 3)
    )
    passed = gap <= _tolerance(generic_j) and feasible and domain_bound
    return _row(
        case, "global_solver", passed,
        f"sparse={sparse['status']}; generic={generic['status']}; "
        f"domain={manuscript_domain(floor, TOL)}",
        sparse_j=sparse_j, generic_j=generic_j, gap=gap,
        feasibility_residual=residual, support_size=increments,
        positive_levels=positive_levels,
    )


def _run_cases() -> list[dict]:
    rows: list[dict] = []

    # q=0: no S_0 upper row; only span and S_1>=C are present.
    a, b, labels, recs = _records(3, 0, 1.5, 0.5, 3.0)
    rows.append(_row(
        "q=0 row structure", "candidate_generator",
        labels == ("span", "S_1>=C") and len(recs) > 0
        and all(_region_residual(r["delta"], a, b) <= 1e-8 for r in recs),
        f"labels={labels}; candidates={len(recs)}", q_region=0,
    ))

    # q=n: no nonexistent S_{n+1} row; terminal two-support pattern is present.
    a, b, labels, recs = _records(3, 3, 6.5, 0.5, 3.0)
    target = np.array([1.25, 0.0, 1.25])
    terminal = [r for r in recs if np.allclose(r["delta"], target, atol=1e-10)]
    rows.append(_row(
        "q=n terminal span+capacity", "candidate_generator",
        labels == ("span", "S_3<=C") and len(terminal) >= 1
        and any(r["active_rows"] == (0, 1) for r in terminal),
        f"labels={labels}; target_matches={len(terminal)}", q_region=3,
        support_size=2,
    ))

    # D=0: only the floor schedule remains; status labels may differ by solver.
    rows.append(_solver_parity_case(
        "D=0 floor-only", np.array([2.0, -1.0, 0.5]),
        np.array([0.1, 0.2, 0.3, 0.4]), 2, 2.0, 0.5, 0.5, 1.0,
    ))

    # B_q<0: the regional upper boundary is impossible.
    a, b, labels, recs = _records(3, 2, 0.5, 0.5, 3.0)
    rows.append(_row(
        "B_q<0 empty region", "candidate_generator",
        (0.5 - 2 * 0.5) < 0 and len(recs) == 0,
        f"B_q={0.5 - 2 * 0.5}; labels={labels}; candidates={len(recs)}",
        q_region=2,
    ))

    # Empty one-support interval: q=1, m=1 cannot reach S_2>=C within the span.
    n, q, capacity, floor, cap, m = 3, 1, 4.0, 0.5, 3.0, 0
    a, b, labels, recs = _records(n, q, capacity, floor, cap)
    hq = cumulative_capacity_coefficients(n, q)[m]
    hq1 = cumulative_capacity_coefficients(n, q + 1)[m]
    D = cap - floor
    grid_feasible = [
        t for t in np.linspace(0.0, D, 10001)
        if hq * t <= capacity - q * floor + 1e-12
        and hq1 * t >= capacity - (q + 1) * floor - 1e-12
    ]
    support_m = [r for r in recs if _support(r["delta"]) == (m,)]
    rows.append(_row(
        "empty one-support interval", "candidate_generator",
        len(grid_feasible) == 0 and len(support_m) == 0,
        f"support={m}; generated={len(support_m)}", q_region=q,
    ))

    # Singular span+S_q system is skipped by the rank check.
    n, q, capacity, floor, cap = 3, 1, 2.0, 0.5, 3.0
    a, b, labels, recs = _records(n, q, capacity, floor, cap)
    matrix = a[np.ix_([0, 1], [0, 1])]
    singular_record = [
        r for r in recs
        if r["active_rows"] == (0, 1) and r["active_vars"] == (0, 1)
    ]
    rows.append(_row(
        "singular two-support pair", "candidate_generator",
        np.linalg.matrix_rank(matrix, tol=TOL) < 2 and len(singular_record) == 0,
        f"rank={np.linalg.matrix_rank(matrix, tol=TOL)}; generated={len(singular_record)}",
        q_region=q,
    ))

    # Zero-component two-row solve is downgraded to one-support.
    n, q, capacity, floor, cap = 3, 2, 3.5, 0.5, 3.0
    a, b, labels, recs = _records(n, q, capacity, floor, cap)
    downgraded = [
        r for r in recs
        if r["active_rows"] == (0, 1)
        and r["active_vars"] == (0, 2)
        and np.allclose(r["delta"], [2.5, 0.0, 0.0], atol=1e-10)
        and r["source"] == "one_support"
    ]
    rows.append(_row(
        "zero-component downgrade", "candidate_generator",
        len(downgraded) >= 1,
        f"downgraded_records={len(downgraded)}", q_region=q,
        support_size=1,
    ))

    # Negative regional coefficient: lower one-support endpoint must be present and dominate.
    n, q, capacity, floor, cap, m = 2, 1, 2.0, 0.5, 3.0, 1
    c = np.array([0.0, -1.0])
    prob = np.array([0.0, 0.0, 1.0])
    omega = 1.0
    a, b, labels, recs = _records(n, q, capacity, floor, cap)
    support_records = [r for r in recs if _support(r["delta"]) == (m,)]
    support_records.sort(key=lambda r: r["delta"][m])
    endpoints = [float(r["delta"][m]) for r in support_records]
    values = [
        _global_objective(c, prob, r["delta"], floor, capacity, omega)
        for r in support_records
    ]
    lower_wins = (
        len(endpoints) >= 2 and np.isclose(endpoints[0], 0.5)
        and np.isclose(endpoints[-1], 1.5)
        and values[0] > values[-1] + TOL
    )
    rows.append(_row(
        "negative coefficient lower endpoint", "candidate_generator",
        lower_wins,
        f"endpoints={endpoints}; objectives={values}", q_region=q,
    ))

    # Explicit span+S_q and span+S_{q+1} two-support branches.
    for case, capacity, active_rows, target in [
        ("two-support span+S_q", 4.5, (0, 1), np.array([1.5, 0.0, 1.0])),
        ("two-support span+S_q+1", 6.5, (0, 2), np.array([1.25, 0.0, 1.25])),
    ]:
        a, b, labels, recs = _records(3, 2, capacity, 0.5, 3.0)
        matched = [
            r for r in recs
            if r["active_rows"] == active_rows
            and np.allclose(r["delta"], target, atol=1e-10)
        ]
        rows.append(_row(
            case, "candidate_generator", len(matched) >= 1,
            f"active_rows={active_rows}; matches={len(matched)}",
            q_region=2, support_size=2,
        ))

    # Overlap S_{q+1}=C: candidate belongs to both closed regions and F=f_q in each.
    c = np.array([1.0, -0.2, 0.3])
    prob = np.array([0.1, 0.2, 0.3, 0.4])
    delta = np.array([0.0, 0.5, 0.0])
    floor, capacity, cap, omega = 0.5, 2.0, 3.0, 1.7
    memberships = []
    region_values = []
    for q in (1, 2):
        a, b, labels, recs = _records(3, q, capacity, floor, cap)
        memberships.append(_region_residual(delta, a, b) <= 1e-8)
        region_values.append(_regional_objective(c, prob, delta, floor, capacity, omega, q))
    global_value = _global_objective(c, prob, delta, floor, capacity, omega)
    rows.append(_row(
        "S_q+1=C overlap consistency", "candidate_generator",
        all(memberships)
        and all(abs(v - global_value) <= _tolerance(global_value) for v in region_values),
        f"memberships={memberships}; F={global_value}; f_regions={region_values}",
        q_region=1, support_size=1,
    ))

    # Duplicate boundary candidate is deduplicated by cached geometry without changing objective.
    vertices, regions = _cached_vertices(3, 1, 2.0, 0.5, 3.0, TOL)
    duplicate_count = int(np.sum(np.all(np.isclose(vertices, delta, atol=1e-10), axis=1)))
    rows.append(_row(
        "duplicate boundary deduplication", "candidate_generator",
        duplicate_count == 1,
        f"cached_matches={duplicate_count}; stored_region={regions[np.flatnonzero(np.all(np.isclose(vertices, delta, atol=1e-10), axis=1))[0]] if duplicate_count else 'none'}",
        q_region=1,
    ))

    # Multiple optima: candidate set contains several feasible equal-value points; parity is objective-based.
    c = np.zeros(3)
    prob = np.array([1.0, 0.0, 0.0, 0.0])
    a, b, labels, recs = _records(3, 3, 6.5, 0.5, 3.0)
    equal_values = {
        round(_global_objective(c, prob, r["delta"], 0.5, 6.5, 1.0), 14)
        for r in recs
    }
    parity = _solver_parity_case(
        "multiple optimum objective parity", c, prob, 1, 6.5, 0.5, 3.0, 1.0
    )
    parity["triggered"] = bool(len(recs) > 1 and len(equal_values) == 1)
    parity["pass"] = bool(parity["pass"] and parity["triggered"])
    parity["detail"] += f"; region_candidates={len(recs)}; distinct_values={len(equal_values)}"
    rows.append(parity)

    # Zero-probability admission states do not affect candidate geometry or LP parity.
    rows.append(_solver_parity_case(
        "pi_k=0 parity", np.array([0.7, -0.4, 1.2]),
        np.array([0.2, 0.0, 0.8, 0.0]), 1, 2.5, 0.5, 3.0, 2.0,
    ))

    # omega=0 is a separate identity gate through the frozen V7 exact branch.
    c = np.array([1.2, -0.1, 0.8, -0.3])
    sparse = solve_sparse_quota_omega(c, 2, 3.0, 0.5, 3.0, omega=0.0)
    generic = solve_quota_omega(c, 2, 3.0, 0.5, 3.0, omega=0.0)
    v7 = solve_quota_sla(c, 2, 3.0, 0.5, 3.0)
    sj = float(sparse["total_objective"])
    gj = float(generic["total_objective"])
    v7_total = float(c @ np.asarray(v7["quota"], dtype=float))
    identity = (
        sparse.get("solver") == "v7_exact_omega0"
        and generic.get("solver") == "v7_exact_omega0"
        and abs(sj - v7_total) <= _tolerance(v7_total)
        and abs(gj - v7_total) <= _tolerance(v7_total)
    )
    rows.append(_row(
        "omega=0 V7 identity branch", "identity_gate", identity,
        f"sparse_solver={sparse.get('solver')}; generic_solver={generic.get('solver')}",
        sparse_j=sj, generic_j=gj, gap=abs(sj - gj),
        support_size=int(sparse.get("n_upgrades", 0)),
        positive_levels=count_positive_service_levels(np.asarray(sparse["quota"]), TOL),
    ))

    # Generic path outside the manuscript domain: no two/three bound is asserted.
    rows.append(_solver_parity_case(
        "d_floor=0 generic-domain parity", np.array([0.5, -0.3, 0.9]),
        np.array([0.1, 0.2, 0.3, 0.4]), 1, 1.5, 0.0, 2.0, 1.0,
    ))

    return rows


def _write(rows: list[dict], error: str | None = None) -> bool:
    frame = pd.DataFrame(rows)
    frame.to_csv(CSV_PATH, index=False, float_format="%.17g")
    passed = bool(error is None and len(frame) > 0 and frame["pass"].all())
    lines = [
        "# Step 2.1-C Boundary-Test Report",
        "",
        f"- Status: {'PASS' if passed else 'FAIL'}",
        f"- Cases: {len(frame)}",
        f"- Triggered cases: {int(frame['triggered'].sum()) if len(frame) else 0}",
        f"- ATOL: {ATOL:.1e}",
        f"- RTOL: {RTOL:.1e}",
        "- Objective acceptance: |F_sparse-F_LP| <= ATOL + RTOL max(1,|F_LP|)",
        "- Positive-floor theorem condition: manuscript_domain = d_floor > TOL",
        "",
        "## Case results",
        "",
        "| Case | Layer | Triggered | Gap | Support | Positive levels | Status |",
        "|---|---|:---:|---:|---:|---:|:---:|",
    ]
    for _, row in frame.iterrows():
        gap = "" if pd.isna(row["abs_J_gap"]) else f"{row['abs_J_gap']:.3e}"
        support = "" if pd.isna(row["support_size"]) else str(int(row["support_size"]))
        levels = "" if pd.isna(row["positive_service_levels"]) else str(int(row["positive_service_levels"]))
        lines.append(
            f"| {row['case']} | {row['test_layer']} | "
            f"{'YES' if row['triggered'] else 'NO'} | {gap} | {support} | {levels} | "
            f"{'PASS' if row['pass'] else 'FAIL'} |"
        )
    if len(frame) and not frame["pass"].all():
        lines.extend(["", "## Failed details", ""])
        for _, row in frame[~frame["pass"]].iterrows():
            lines.append(f"- **{row['case']}**: {row['detail']}")
    if error:
        lines.extend(["", "## Execution error", "", "```text", error.rstrip(), "```"])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG_PATH.write_text(
        json.dumps({
            "status": "PASS" if passed else "FAIL",
            "cases": rows,
            "error": error,
        }, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return passed


def main() -> None:
    rows: list[dict] = []
    error = None
    try:
        rows = _run_cases()
    except Exception:
        error = traceback.format_exc()
    passed = _write(rows, error)
    print("PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
