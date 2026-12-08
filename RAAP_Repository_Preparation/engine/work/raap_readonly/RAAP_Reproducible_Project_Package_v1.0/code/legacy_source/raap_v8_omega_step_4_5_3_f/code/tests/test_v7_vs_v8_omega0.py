"""Gate 1: V8-omega at omega=0 must reproduce frozen V7.

Run from the code directory:

    python tests/test_v7_vs_v8_omega0.py

The script writes V7_vs_V8_omega0_validation.csv and validation_report.md at
the package root and exits nonzero on any discrepancy above 1e-10.
"""

from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
SRC = CODE_ROOT / "src"
sys.path.insert(0, str(SRC))

from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import sample_markets
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize import (
    select_on_holdout as select_on_holdout_v7,
    top_candidates as top_candidates_v7,
)
from ecr_raap.optimize_omega import (
    candidates_for_table_omega,
    estimate_coefficients_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.optimize_sla import (
    candidates_for_table_sla,
    estimate_coefficients_sla,
)
from ecr_raap.quota_solver_omega import solve_quota_omega
from ecr_raap.quota_solver_sla import solve_quota_sla
from ecr_raap.sla_admission import MARGIN_ONLY


TOL = 1e-10
CSV_PATH = PACKAGE_ROOT / "V7_vs_V8_omega0_validation.csv"
REPORT_PATH = PACKAGE_ROOT / "validation_report.md"


def _finite_delta(left: float, right: float) -> float:
    if math.isinf(left) and math.isinf(right) and left == right:
        return 0.0
    return abs(float(left) - float(right))


def _record(
    rows: list[dict],
    *,
    check: str,
    scenario: str,
    kappa: float | None,
    tiered: bool | None,
    n_items: int,
    max_quota_delta: float,
    max_objective_delta: float,
    max_revenue_delta: float = 0.0,
    max_exposure_delta: float = 0.0,
    max_capacity_delta: float = 0.0,
    metadata_match: bool = True,
) -> None:
    passed = bool(
        metadata_match
        and max_quota_delta <= TOL
        and max_objective_delta <= TOL
        and max_revenue_delta <= TOL
        and max_exposure_delta <= TOL
        and max_capacity_delta <= TOL
    )
    rows.append({
        "check": check,
        "scenario": scenario,
        "kappa": kappa,
        "tiered": tiered,
        "n_items": n_items,
        "max_abs_quota_delta": max_quota_delta,
        "max_abs_objective_delta": max_objective_delta,
        "max_abs_revenue_delta": max_revenue_delta,
        "max_abs_exposure_delta": max_exposure_delta,
        "max_abs_capacity_delta": max_capacity_delta,
        "metadata_match": metadata_match,
        "tolerance": TOL,
        "pass": passed,
    })
    if not passed:
        raise AssertionError(f"{check} failed for {scenario}, kappa={kappa}")


def _compare_tables(left, right, rows: list[dict], scenario: str, kappa: float) -> None:
    array_fields = (
        "reserve",
        "reserve_quantile",
        "revenue",
        "exposure",
        "admission",
        "admission_rate",
        "admitted_counts",
        "alpha_hat",
        "k_eps",
    )
    max_delta = 0.0
    metadata_match = True
    for field in array_fields:
        a = np.asarray(getattr(left, field))
        b = np.asarray(getattr(right, field))
        metadata_match &= a.shape == b.shape
        if a.shape == b.shape and a.size:
            max_delta = max(max_delta, float(np.max(np.abs(a.astype(float) - b.astype(float)))))
    metadata_match &= (
        left.m_calib == right.m_calib
        and left.eps_design == right.eps_design
        and left.k_method == right.k_method
        and left.ucb_conf == right.ucb_conf
    )
    _record(
        rows,
        check="coefficient_table",
        scenario=scenario,
        kappa=kappa,
        tiered=None,
        n_items=int(left.reserve.size),
        max_quota_delta=0.0,
        max_objective_delta=max_delta,
        metadata_match=metadata_match,
    )


def _compare_policy_lists(
    v7,
    v8,
    rows: list[dict],
    scenario: str,
    kappa: float,
    tiered: bool,
) -> None:
    metadata_match = len(v7) == len(v8)
    max_quota = 0.0
    max_objective = 0.0
    max_revenue = 0.0
    max_exposure = 0.0
    max_capacity = 0.0
    if metadata_match:
        for left, right in zip(v7, v8):
            metadata_match &= (
                left.policy_class == right.policy_class
                and left.kappa == right.kappa
                and left.reserve_quantile == right.reserve_quantile
                and _finite_delta(left.reserve, right.reserve) == 0.0
                and left.quota_levels == right.quota_levels
                and left.positive_upgrades == right.positive_upgrades
                and left.no_trade == right.no_trade
                and right.omega == 0.0
            )
            max_quota = max(
                max_quota,
                float(np.max(np.abs(np.asarray(left.quota) - np.asarray(right.quota)))),
            )
            max_objective = max(
                max_objective,
                _finite_delta(left.fit_objective, right.fit_objective),
            )
            max_revenue = max(
                max_revenue,
                _finite_delta(left.fit_revenue, right.fit_revenue),
            )
            max_exposure = max(
                max_exposure,
                _finite_delta(left.fit_exposure, right.fit_exposure),
            )
            max_capacity = max(
                max_capacity,
                _finite_delta(left.fit_capacity, right.fit_capacity),
            )
    _record(
        rows,
        check="candidate_list",
        scenario=scenario,
        kappa=kappa,
        tiered=tiered,
        n_items=len(v7),
        max_quota_delta=max_quota,
        max_objective_delta=max_objective,
        max_revenue_delta=max_revenue,
        max_exposure_delta=max_exposure,
        max_capacity_delta=max_capacity,
        metadata_match=metadata_match,
    )


def _solver_gate(rows: list[dict]) -> None:
    rng = np.random.default_rng(2026080601)
    n_buyer = 16
    capacity = 12.0
    floor = 0.5
    cap = 3.0
    max_quota = 0.0
    max_objective = 0.0
    metadata_match = True
    n_draws = 120
    for _ in range(n_draws):
        coefficient = rng.normal(size=n_buyer)
        k_prefix = int(rng.integers(0, n_buyer + 1))
        counts = rng.binomial(n_buyer, float(rng.uniform(0.05, 0.95)), size=300)
        v7 = solve_quota_sla(
            coefficient, k_prefix, capacity, floor, cap
        )
        v8 = solve_quota_omega(
            coefficient,
            k_prefix,
            capacity,
            floor,
            cap,
            admitted_counts=counts,
            omega=0.0,
        )
        metadata_match &= v7["status"] == v8["status"]
        if "quota" in v7:
            max_quota = max(
                max_quota,
                float(np.max(np.abs(v7["quota"] - v8["quota"]))),
            )
            max_objective = max(
                max_objective,
                abs(float(v7["objective"]) - float(v8["objective"])),
            )
            metadata_match &= (
                v7["n_upgrades"] == v8["n_upgrades"]
                and v7["n_levels"] == v8["n_levels"]
            )
    _record(
        rows,
        check="inner_solver",
        scenario="random_omega0",
        kappa=None,
        tiered=True,
        n_items=n_draws,
        max_quota_delta=max_quota,
        max_objective_delta=max_objective,
        metadata_match=metadata_match,
    )


def _pipeline_gate(rows: list[dict]) -> None:
    cfg = ModelConfig(
        n_buyers=8,
        capacity=6.0,
        quota_floor=0.5,
        quota_cap=2.0,
    )
    search = SearchConfig(
        kappa_min=0.0,
        kappa_max=1.0,
        kappa_points=3,
        reserve_points=11,
        reserve_quantile_upper=0.95,
        top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )
    kappas = (0.0, 0.5, 1.0)
    scenarios = (
        ("rho_neg", -0.4, 2026080611, 4.0),
        ("rho_zero", 0.0, 2026080612, 4.0),
        ("rho_pos", 0.4, 2026080613, 4.0),
    )

    for scenario, rho, seed, liability_price in scenarios:
        fit_samples = sample_markets(220, cfg, rho=rho, seed=seed)
        hold_samples = sample_markets(360, cfg, rho=rho, seed=seed + 1000)
        fit_by_kappa = {
            k: prepare_markets(fit_samples, cfg, k, gamma=2.0)
            for k in kappas
        }
        hold_by_kappa = {
            k: prepare_markets(hold_samples, cfg, k, gamma=2.0)
            for k in kappas
        }
        finalists_v7 = []
        finalists_v8 = []

        for kappa in kappas:
            table_v7 = estimate_coefficients_sla(
                fit_by_kappa[kappa], search, sla=MARGIN_ONLY
            )
            table_v8 = estimate_coefficients_omega(
                fit_by_kappa[kappa], search, sla=MARGIN_ONLY
            )
            _compare_tables(table_v7, table_v8, rows, scenario, kappa)

            for tiered in (False, True):
                label = "RAAP" if tiered else "reputation_uniform"
                candidates_v7 = candidates_for_table_sla(
                    table_v7,
                    kappa,
                    liability_price,
                    cfg,
                    tiered,
                    label,
                )
                candidates_v8 = candidates_for_table_omega(
                    table_v8,
                    kappa,
                    liability_price,
                    cfg,
                    tiered,
                    label,
                    omega=0.0,
                )
                _compare_policy_lists(
                    candidates_v7,
                    candidates_v8,
                    rows,
                    scenario,
                    kappa,
                    tiered,
                )

                if tiered:
                    top_v7 = top_candidates_v7(
                        candidates_v7, search.top_reserves_per_kappa
                    )
                    top_v8 = top_candidates_omega(
                        candidates_v8, search.top_reserves_per_kappa
                    )
                    selected_v7, _ = select_on_holdout_v7(
                        top_v7,
                        hold_by_kappa,
                        liability_price,
                        tolerance_fraction=0.0,
                    )
                    selected_v8, _ = select_on_holdout_omega(
                        top_v8,
                        hold_by_kappa,
                        liability_price,
                        omega=0.0,
                        cfg=cfg,
                        tolerance_fraction=0.0,
                    )
                    finalists_v7.append(selected_v7)
                    finalists_v8.append(selected_v8)

        final_v7, outcomes_v7 = select_on_holdout_v7(
            finalists_v7,
            hold_by_kappa,
            liability_price,
            tolerance_fraction=0.0,
        )
        final_v8, outcomes_v8 = select_on_holdout_omega(
            finalists_v8,
            hold_by_kappa,
            liability_price,
            omega=0.0,
            cfg=cfg,
            tolerance_fraction=0.0,
        )
        metadata_match = (
            final_v7.kappa == final_v8.kappa
            and final_v7.reserve == final_v8.reserve
            and final_v7.reserve_quantile == final_v8.reserve_quantile
            and final_v7.quota_levels == final_v8.quota_levels
            and final_v7.positive_upgrades == final_v8.positive_upgrades
            and final_v7.no_trade == final_v8.no_trade
        )
        _record(
            rows,
            check="fit_select_holdout",
            scenario=scenario,
            kappa=final_v7.kappa,
            tiered=True,
            n_items=int(outcomes_v7["objective"].size),
            max_quota_delta=float(
                np.max(np.abs(final_v7.quota - final_v8.quota))
            ),
            max_objective_delta=float(
                np.max(np.abs(
                    outcomes_v7["objective"] - outcomes_v8["objective"]
                ))
            ),
            max_revenue_delta=float(
                np.max(np.abs(
                    outcomes_v7["revenue"] - outcomes_v8["revenue"]
                ))
            ),
            max_exposure_delta=float(
                np.max(np.abs(
                    outcomes_v7["exposure"] - outcomes_v8["exposure"]
                ))
            ),
            max_capacity_delta=float(
                np.max(np.abs(
                    outcomes_v7["realized_quota"]
                    - outcomes_v8["realized_quota"]
                ))
            ),
            metadata_match=metadata_match,
        )


def _write_report(rows: list[dict], passed: bool, error: str | None = None) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(CSV_PATH, index=False, float_format="%.17g")
    maxima = {
        column: (float(frame[column].max()) if not frame.empty else float("nan"))
        for column in (
            "max_abs_quota_delta",
            "max_abs_objective_delta",
            "max_abs_revenue_delta",
            "max_abs_exposure_delta",
            "max_abs_capacity_delta",
        )
    }
    lines = [
        "# V7 vs V8-omega at omega=0: Gate 1",
        "",
        f"- Status: {'PASS' if passed else 'FAIL'}",
        f"- Tolerance: {TOL:.1e}",
        f"- Completed checks: {len(frame)}",
        f"- Compared items: {int(frame['n_items'].sum()) if not frame.empty else 0}",
        f"- Maximum quota delta: {maxima['max_abs_quota_delta']:.17g}",
        f"- Maximum objective delta: {maxima['max_abs_objective_delta']:.17g}",
        f"- Maximum revenue delta: {maxima['max_abs_revenue_delta']:.17g}",
        f"- Maximum exposure delta: {maxima['max_abs_exposure_delta']:.17g}",
        f"- Maximum capacity delta: {maxima['max_abs_capacity_delta']:.17g}",
    ]
    if error:
        lines.extend(["", "## Failure", "", "~~~text", error.rstrip(), "~~~"])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows: list[dict] = []
    try:
        _solver_gate(rows)
        _pipeline_gate(rows)
        _write_report(rows, passed=True)
    except Exception:
        failure = traceback.format_exc()
        rows.append({
            "check": "exception",
            "scenario": "gate_execution",
            "kappa": None,
            "tiered": None,
            "n_items": 0,
            "max_abs_quota_delta": float("inf"),
            "max_abs_objective_delta": float("inf"),
            "max_abs_revenue_delta": float("inf"),
            "max_abs_exposure_delta": float("inf"),
            "max_abs_capacity_delta": float("inf"),
            "metadata_match": False,
            "tolerance": TOL,
            "pass": False,
        })
        _write_report(rows, passed=False, error=failure)
        print("FAIL")
        raise SystemExit(1)
    print("PASS")


if __name__ == "__main__":
    main()
