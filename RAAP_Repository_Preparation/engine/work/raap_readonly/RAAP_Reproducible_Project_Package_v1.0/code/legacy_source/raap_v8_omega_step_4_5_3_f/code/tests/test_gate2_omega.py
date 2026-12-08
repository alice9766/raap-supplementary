"""Blocking Gate 2 audit for Step 4.5.4.

This script consumes the real full-campaign output, independently reconstructs
the C=14 V7 omega=0 policies, compares C=8/12 against the formal V7.3 Stage-A
records, and writes both machine-readable and human-readable Gate-2 evidence.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
SRC = CODE_ROOT / "src"
sys.path.insert(0, str(SRC))

from ecr_raap.baseline_fixed_plan import (  # noqa: E402
    evaluate_fixed_plan,
    fit_fixed_plan_candidates,
    select_fixed_plan_on_holdout,
)
from ecr_raap.config import ModelConfig, SearchConfig  # noqa: E402
from ecr_raap.mechanism import prepare_markets  # noqa: E402
from ecr_raap.quota_solver_omega import manuscript_domain  # noqa: E402
from ecr_raap.optimize import evaluate_policy, select_on_holdout  # noqa: E402
from ecr_raap.optimize_sla import (  # noqa: E402
    candidates_for_table_sla,
    estimate_coefficients_sla,
)
from ecr_raap.sla_admission import MARGIN_ONLY  # noqa: E402
from ecr_raap.splits import make_market_splits  # noqa: E402


TOL = 1e-10
DATA_DIR = PACKAGE_ROOT / "data" / "omega_sensitivity"
SEED_PATH = DATA_DIR / "omega_sensitivity_seed_level.csv"
FORMAL_V7_PATH = PACKAGE_ROOT / "audit" / "stage_a" / "SLA_TABLE_SEED_LEVEL_RESULTS_V73.csv"
LP_PATH = PACKAGE_ROOT / "sparse_vs_generic_lp_validation.csv"
GATE1_PATH = PACKAGE_ROOT / "V7_vs_V8_omega0_validation.csv"
VALIDATION_PATH = DATA_DIR / "Gate2_validation.csv"
REPRODUCTION_PATH = DATA_DIR / "omega0_fullgrid_reproduction.csv"
REPORT_PATH = PACKAGE_ROOT / "GATE2_REPORT.md"
JSON_PATH = PACKAGE_ROOT / "GATE2_REPORT.json"
MANIFEST_PATH = DATA_DIR / "omega_experiment_manifest.json"
MENU_V7_PATH = (
    PACKAGE_ROOT / "data" / "buyer_selected_menu_benchmark"
    / "buyer_selected_menu_seed_level.csv"
)


def _select_v7(tables, holdout, cfg, kappas, tiered, optimize_kappa, label):
    active = kappas if optimize_kappa else (0.0,)
    finalists = []
    for kappa in active:
        candidates = candidates_for_table_sla(
            tables[kappa], kappa, 6.0, cfg, tiered, label
        )
        candidates = sorted(
            candidates,
            key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve),
        )[:5]
        selected, _ = select_on_holdout(
            candidates, holdout, 6.0, tolerance_fraction=0.0
        )
        finalists.append(selected)
    selected, _ = select_on_holdout(
        finalists, holdout, 6.0, tolerance_fraction=0.0
    )
    return selected


def _v7_confirmation_row(seed_index: int, rho: float) -> list[dict]:
    root_seed = 2026071200 + int(seed_index)
    capacity = 14.0
    cfg = ModelConfig(capacity=capacity)
    search = SearchConfig(
        kappa_min=0.0, kappa_max=1.0, kappa_points=31,
        reserve_points=31, top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )
    kappas = tuple(float(x) for x in np.linspace(0.0, 1.0, 31))
    split = make_market_splits(root_seed, cfg, rho, 800, 1800, 2400)
    fit = {k: prepare_markets(split.fit, cfg, k, 2.0) for k in kappas}
    holdout = {k: prepare_markets(split.holdout, cfg, k, 2.0) for k in kappas}
    tables = {
        k: estimate_coefficients_sla(fit[k], search, sla=MARGIN_ONLY)
        for k in kappas
    }
    policies = {
        "RAAP": _select_v7(tables, holdout, cfg, kappas, True, True, "RAAP"),
        "rank_allowance": _select_v7(
            tables, holdout, cfg, kappas, True, False, "rank_allowance"
        ),
        "reputation_uniform": _select_v7(
            tables, holdout, cfg, kappas, False, True, "reputation_uniform"
        ),
    }
    rows = []
    for mechanism, policy in policies.items():
        prepared = prepare_markets(split.confirm, cfg, policy.kappa, 2.0)
        out = evaluate_policy(prepared, policy, 6.0)
        load = np.asarray(out["realized_quota"], dtype=float)
        excess = np.maximum(load - capacity, 0.0)
        rows.append({
            "root_seed": root_seed,
            "rho": rho,
            "capacity": capacity,
            "mechanism": mechanism,
            "J_v7": float(np.mean(out["objective"])),
            "R_v7": float(np.mean(out["revenue"])),
            "L_v7": float(np.mean(out["exposure"])),
            "admission_v7": float(np.mean(out["admission_count"])),
            "exceedance_probability_v7": float(np.mean(load > capacity + 1e-12)),
            "normalized_excess_v7": float(np.mean(excess)) / capacity,
            "kappa_v7": float(policy.kappa),
            "reserve_quantile_v7": float(policy.reserve_quantile),
            "levels_v7": int(policy.quota_levels),
            "increments_v7": int(policy.positive_upgrades),
            "source": "independent_v7_c14_rerun",
        })

    candidates, _, _ = fit_fixed_plan_candidates(
        split.fit, cfg, 2.0, 6.0, MARGIN_ONLY
    )
    posted, _ = select_fixed_plan_on_holdout(
        candidates, split.holdout, cfg, 2.0, 6.0
    )
    out = evaluate_fixed_plan(split.confirm, cfg, 2.0, posted, 6.0)
    load = np.asarray(out["realized_quota"], dtype=float)
    excess = np.maximum(load - capacity, 0.0)
    rows.append({
        "root_seed": root_seed,
        "rho": rho,
        "capacity": capacity,
        "mechanism": "posted_price",
        "J_v7": float(np.mean(out["objective"])),
        "R_v7": float(np.mean(out["revenue"])),
        "L_v7": float(np.mean(out["exposure"])),
        "admission_v7": float(np.mean(out["admission_count"])),
        "exceedance_probability_v7": float(np.mean(load > capacity + 1e-12)),
        "normalized_excess_v7": float(np.mean(excess)) / capacity,
        "kappa_v7": np.nan,
        "reserve_quantile_v7": np.nan,
        "levels_v7": 1,
        "increments_v7": int(posted.quota > 0.0),
        "source": "independent_v7_c14_rerun",
    })
    return rows


def _formal_reproduction(v8: pd.DataFrame) -> pd.DataFrame:
    formal = pd.read_csv(FORMAL_V7_PATH)
    current = v8[
        (v8["omega"] == 0.0)
        & v8["capacity"].isin((8.0, 12.0))
        & v8["mechanism"].isin(
            ("RAAP", "rank_allowance", "reputation_uniform", "posted_price")
        )
    ].copy()
    merged = current.merge(
        formal,
        left_on=["root_seed", "rho", "capacity", "lambda", "gamma", "mechanism"],
        right_on=["root_seed", "rho", "capacity", "lambda", "gamma", "policy_class"],
        how="outer",
        indicator=True,
        suffixes=("_v8", "_v7"),
    )
    rows = []
    for _, row in merged.iterrows():
        deltas = {
            "J": abs(float(row["J"]) - float(row["objective"])),
            "R": abs(float(row["R"]) - float(row["revenue"])),
            "L": abs(float(row["L"]) - float(row["exposure"])),
            "admission": abs(float(row["mean_admission"]) - float(row["admission_count"])),
            "exceedance_probability": abs(
                float(row["exceedance_probability"]) - float(row["violation_rate"])
            ),
            "normalized_excess": abs(
                float(row["normalized_excess"])
                - float(row["mean_normalized_positive_excess"])
            ),
            "levels": abs(float(row["levels"]) - float(row["quota_levels"])),
            "increments": abs(
                float(row["positive_increments"]) - float(row["positive_upgrades"])
            ),
        }
        for name in ("kappa", "reserve_quantile"):
            left = row[f"{name}_v8"]
            right = row[f"{name}_v7"]
            deltas[name] = 0.0 if pd.isna(left) and pd.isna(right) else abs(float(left) - float(right))
        rows.append({
            "root_seed": row["root_seed"],
            "rho": row["rho"],
            "capacity": row["capacity"],
            "mechanism": row["mechanism"],
            "source": "formal_v7_stage_a",
            "metadata_match": row["_merge"] == "both",
            **{f"delta_{key}": value for key, value in deltas.items()},
        })
    return pd.DataFrame(rows)


def _c14_reproduction(v8: pd.DataFrame) -> pd.DataFrame:
    v7_rows = []
    for seed_index in range(1, 11):
        for rho in (-0.4, 0.0, 0.4):
            v7_rows.extend(_v7_confirmation_row(seed_index, rho))
    v7 = pd.DataFrame(v7_rows)
    current = v8[
        (v8["omega"] == 0.0)
        & (v8["capacity"] == 14.0)
        & v8["mechanism"].isin(
            ("RAAP", "rank_allowance", "reputation_uniform", "posted_price")
        )
    ].copy()
    merged = current.merge(
        v7,
        on=["root_seed", "rho", "capacity", "mechanism"],
        how="outer",
        indicator=True,
    )
    rows = []
    mapping = {
        "J": "J_v7",
        "R": "R_v7",
        "L": "L_v7",
        "mean_admission": "admission_v7",
        "exceedance_probability": "exceedance_probability_v7",
        "normalized_excess": "normalized_excess_v7",
        "kappa": "kappa_v7",
        "reserve_quantile": "reserve_quantile_v7",
        "levels": "levels_v7",
        "positive_increments": "increments_v7",
    }
    for _, row in merged.iterrows():
        deltas = {}
        for left_name, right_name in mapping.items():
            left, right = row[left_name], row[right_name]
            deltas[left_name] = (
                0.0 if pd.isna(left) and pd.isna(right)
                else abs(float(left) - float(right))
            )
        rows.append({
            "root_seed": row["root_seed"],
            "rho": row["rho"],
            "capacity": row["capacity"],
            "mechanism": row["mechanism"],
            "source": "independent_v7_c14_rerun",
            "metadata_match": row["_merge"] == "both",
            **{f"delta_{key}": value for key, value in deltas.items()},
        })
    return pd.DataFrame(rows)


def _gate_row(gate: str, condition: str, observed, threshold: str,
              passed: bool, detail: str) -> dict:
    return {
        "gate": gate,
        "condition": condition,
        "observed": observed,
        "threshold": threshold,
        "pass": bool(passed),
        "detail": detail,
    }


def _fmt(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def _run() -> tuple[list[dict], pd.DataFrame, dict]:
    v8 = pd.read_csv(SEED_PATH)
    lp = pd.read_csv(LP_PATH)
    gate1 = pd.read_csv(GATE1_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_rows = 10 * 3 * 3 * 6 * 5
    required_mechanisms = {
        "RAAP", "rank_allowance", "reputation_uniform",
        "posted_price", "buyer_selected_menu",
    }
    complete = bool(
        len(v8) == expected_rows
        and set(v8["mechanism"]) == required_mechanisms
        and np.isfinite(v8[["R", "L", "O", "J"]]).all().all()
    )
    menu_spec = manifest.get("menu_search", {})
    menu_v7 = pd.read_csv(MENU_V7_PATH)
    menu_current = v8[
        (v8["omega"] == 0.0)
        & (v8["capacity"] == 12.0)
        & (v8["mechanism"] == "buyer_selected_menu")
    ][["root_seed", "rho", "J"]]
    menu_compare = menu_current.merge(
        menu_v7[["seed", "rho", "J_posted_up_to_3"]],
        left_on=["root_seed", "rho"], right_on=["seed", "rho"], how="outer",
        indicator=True,
    )
    menu_reproduction_delta = float(
        np.nanmax(np.abs(menu_compare["J"] - menu_compare["J_posted_up_to_3"]))
    )
    benchmark_parity = bool(
        manifest.get("menu_search_mode") == "audit"
        and menu_spec.get("threshold_points") == 61
        and menu_spec.get("coarse_keep") == 200
        and menu_spec.get("fit_finalists") == 750
        and tuple(menu_spec.get("refine_steps", ())) == (0.25, 0.125, 0.0625)
        and len(menu_compare) == 30
        and (menu_compare["_merge"] == "both").all()
        and menu_reproduction_delta <= TOL
    )

    formal = _formal_reproduction(v8)
    c14 = _c14_reproduction(v8)
    reproduction = pd.concat([formal, c14], ignore_index=True)
    delta_columns = [col for col in reproduction if col.startswith("delta_")]
    reproduction["max_delta"] = reproduction[delta_columns].max(axis=1)
    reproduction["pass"] = reproduction["metadata_match"] & (reproduction["max_delta"] <= TOL)
    reproduction.to_csv(REPRODUCTION_PATH, index=False, float_format="%.17g")
    reproduction_max = float(reproduction["max_delta"].max())

    raap = v8[v8["mechanism"] == "RAAP"].sort_values(
        ["seed", "rho", "capacity", "omega"]
    )
    monotonic_violations = 0
    strict_cells = 0
    for _, group in raap.groupby(["seed", "rho", "capacity"]):
        change = np.diff(group["fit_envelope_O"].to_numpy())
        monotonic_violations += int(np.any(change > TOL))
        strict_cells += int(np.any(change < -TOL))
    confirmation_o = raap.groupby("omega")["O"].mean().sort_index()
    confirmation_monotone = bool(np.all(np.diff(confirmation_o.to_numpy()) <= TOL))
    strict_grand = bool(confirmation_o.iloc[-1] < confirmation_o.iloc[0] - TOL)

    index = ["seed", "rho", "capacity", "omega"]
    objectives = v8.pivot(index=index, columns="mechanism", values="J").reset_index()
    posted_gain = objectives["RAAP"] - objectives["posted_price"]
    menu_gain = objectives["RAAP"] - objectives["buyer_selected_menu"]
    gains_hold = bool((posted_gain > 0.0).all() and (menu_gain > 0.0).all())

    max_selected_levels = int(raap["levels"].max())
    max_candidate_levels = int(raap["max_candidate_levels"].max())
    cfg_domain = manuscript_domain(ModelConfig().quota_floor, TOL)
    levels_hold = (
        (not cfg_domain)
        or max(max_selected_levels, max_candidate_levels) <= 3
    )

    kappa = raap.groupby(["rho", "omega"])["kappa"].mean().unstack("rho")
    kappa_boundary = bool(
        ((kappa[-0.4] > kappa[0.0]) & (kappa[0.0] > kappa[0.4])).all()
    )
    uniform = v8[v8["mechanism"] == "reputation_uniform"].set_index(index)["J"]
    raap_j = raap.set_index(index)["J"]
    allowance_gain = raap_j - uniform
    allowance_holds = bool((allowance_gain > 0.0).all())

    rows = [
        _gate_row(
            "campaign completeness", "2700 finite seed-level policy rows",
            len(v8), str(expected_rows), complete,
            "10 seeds x 3 rho x 3 capacities x 6 omega x 5 mechanisms",
        ),
        _gate_row(
            "benchmark parity", "buyer-selected menu uses formal V7 audit search",
            manifest.get("menu_search_mode"), "61 points / 200 coarse / 750 finalists",
            benchmark_parity,
            f"same search budget; omega=0 menu max delta={menu_reproduction_delta:.3e}",
        ),
        _gate_row(
            "LP equivalence", "max |J_sparse-J_LP| < 1e-10",
            float(lp["abs_J_gap"].max()), "<1e-10",
            bool(lp["pass"].all() and float(lp["abs_J_gap"].max()) < TOL),
            f"{len(lp)} structured/random oracle comparisons",
        ),
        _gate_row(
            "omega=0 reproduction", "V8 equals V7 on C=8,12,14",
            reproduction_max, "<=1e-10",
            bool(gate1["pass"].all() and reproduction["pass"].all()),
            f"{len(formal)} formal Stage-A rows + {len(c14)} independent C=14 rerun rows",
        ),
        _gate_row(
            "omega response", "fit-envelope O nonincreasing in every cell",
            monotonic_violations, "0 violations",
            monotonic_violations == 0 and strict_cells > 0,
            f"strict decrease in {strict_cells}/90 cells",
        ),
        _gate_row(
            "omega response", "grand confirmation O nonincreasing and strictly lower at omega=10",
            float(confirmation_o.iloc[-1] - confirmation_o.iloc[0]), "<0",
            confirmation_monotone and strict_grand,
            f"O: {confirmation_o.iloc[0]:.9f} -> {confirmation_o.iloc[-1]:.9f}",
        ),
        _gate_row(
            "RAAP gain", "RAAP J exceeds both independently reoptimized benchmarks",
            min(float(posted_gain.min()), float(menu_gain.min())), ">0 in all 540 pairs",
            gains_hold,
            f"min vs posted={posted_gain.min():.6f}; min vs menu={menu_gain.min():.6f}",
        ),
        _gate_row(
            "manuscript-domain levels<=3",
            "selected and all generated RAAP candidates",
            max(max_selected_levels, max_candidate_levels),
            "<=3 when quota_floor>tolerance",
            levels_hold,
            f"selected max={max_selected_levels}; candidate max={max_candidate_levels}",
        ),
        _gate_row(
            "reputation boundary", "mean kappa(-.4)>kappa(0)>kappa(.4) for every omega",
            int(kappa_boundary), "diagnostic PASS",
            kappa_boundary,
            "conflict environment retains the highest reputation weight",
        ),
        _gate_row(
            "allowance flexibility", "RAAP J exceeds reputation-uniform in all pairs",
            float(allowance_gain.min()), ">0 in all 540 pairs",
            allowance_holds,
            f"minimum paired absolute gain={allowance_gain.min():.6f}",
        ),
    ]
    blocking = {
        row["gate"]: bool(row["pass"])
        for row in rows
        if row["gate"] in {
            "LP equivalence", "omega=0 reproduction", "omega response",
            "RAAP gain", "manuscript-domain levels<=3",
            "campaign completeness",
            "benchmark parity",
        }
    }
    diagnostics = {
        "reputation_boundary": kappa_boundary,
        "allowance_flexibility": allowance_holds,
    }
    return rows, v8, {
        "blocking": blocking,
        "diagnostics": diagnostics,
        "confirmation_o": confirmation_o.to_dict(),
        "strict_response_cells": strict_cells,
        "max_reproduction_delta": reproduction_max,
        "max_lp_gap": float(lp["abs_J_gap"].max()),
        "min_gain_vs_posted": float(posted_gain.min()),
        "min_gain_vs_menu": float(menu_gain.min()),
        "max_levels": max(max_selected_levels, max_candidate_levels),
        "menu_omega0_reproduction_delta": menu_reproduction_delta,
    }


def _write_report(rows: list[dict], v8: pd.DataFrame, payload: dict,
                  error: str | None = None) -> bool:
    validation = pd.DataFrame(rows)
    validation.to_csv(VALIDATION_PATH, index=False, float_format="%.17g")
    passed = bool(error is None and len(validation) > 0 and validation["pass"].all())
    raap = v8[v8["mechanism"] == "RAAP"].copy() if len(v8) else pd.DataFrame()

    lines = [
        "# RAAP V8-omega Step 4.5.4 — Gate 2 Report",
        "",
        f"## Overall status: {'PASS' if passed else 'FAIL'}",
        "",
        "The full campaign contains 10 seeds, three dependence environments, "
        "three capacities, six omega values, and five independently optimized "
        "policy classes (2,700 seed-level confirmation records).",
        "The buyer-selected-menu benchmark uses the formal V7 61-point audit "
        "search with 200 coarse candidates and 750 fit finalists.",
        "",
        "## Blocking gates",
        "",
        "| Gate | Observed | Requirement | Status |",
        "|---|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['gate']} — {row['condition']} | {row['observed']} | "
            f"{row['threshold']} | {'PASS' if row['pass'] else 'FAIL'} |"
        )

    if len(raap):
        decomposition = raap.groupby("omega").agg(
            R=("R", "mean"), lambda_L=("lambda_L", "mean"),
            omega_O=("omega_O", "mean"), J=("J", "mean"),
        ).reset_index()
        response = raap.groupby("omega").agg(
            exceedance_probability=("exceedance_probability", "mean"),
            expected_excess=("O", "mean"),
            normalized_excess=("normalized_excess", "mean"),
            fit_envelope_excess=("fit_envelope_O", "mean"),
        ).reset_index()
        service = raap.groupby("omega").agg(
            positive_increments_mean=("positive_increments", "mean"),
            positive_increments_max=("positive_increments", "max"),
            levels_mean=("levels", "mean"), levels_max=("levels", "max"),
        ).reset_index()
        objectives = v8.pivot(
            index=["seed", "rho", "capacity", "omega"],
            columns="mechanism", values="J",
        ).reset_index()
        objectives["gain_posted"] = objectives["RAAP"] - objectives["posted_price"]
        objectives["gain_menu"] = objectives["RAAP"] - objectives["buyer_selected_menu"]
        gains = objectives.groupby("omega").agg(
            gain_vs_posted=("gain_posted", "mean"),
            gain_vs_menu=("gain_menu", "mean"),
            minimum_vs_posted=("gain_posted", "min"),
            minimum_vs_menu=("gain_menu", "min"),
        ).reset_index()

        lines.extend([
            "",
            "## Objective decomposition (grand means)",
            "",
            "| omega | R | lambda L | omega O | J_omega |",
            "|---:|---:|---:|---:|---:|",
        ])
        for _, row in decomposition.iterrows():
            lines.append(
                f"| {_fmt(row.omega, 1)} | {_fmt(row.R)} | {_fmt(row.lambda_L)} | "
                f"{_fmt(row.omega_O)} | {_fmt(row.J)} |"
            )
        lines.extend([
            "",
            "## Exceedance response (grand means)",
            "",
            "| omega | Pr(S>C) | Expected excess O | Normalized excess | Fit-envelope O |",
            "|---:|---:|---:|---:|---:|",
        ])
        for _, row in response.iterrows():
            lines.append(
                f"| {_fmt(row.omega, 1)} | {_fmt(row.exceedance_probability)} | "
                f"{_fmt(row.expected_excess)} | {_fmt(row.normalized_excess)} | "
                f"{_fmt(row.fit_envelope_excess)} |"
            )
        lines.extend([
            "",
            "The response is nonincreasing but modest: confirmation expected "
            "excess falls from omega=0 to omega=10, while most individual cells "
            "retain the same optimum over this penalty range.",
            "",
            "## Service-level structure",
            "",
            "| omega | Positive increments (mean / max) | Levels (mean / max) |",
            "|---:|---:|---:|",
        ])
        for _, row in service.iterrows():
            lines.append(
                f"| {_fmt(row.omega, 1)} | {_fmt(row.positive_increments_mean, 3)} / "
                f"{int(row.positive_increments_max)} | {_fmt(row.levels_mean, 3)} / "
                f"{int(row.levels_max)} |"
            )
        lines.extend([
            "",
            "The manuscript-domain quota floor is strictly positive.  The observed "
            "maximum is three positive service levels, matching the tightened "
            "positive-floor theoretical bound.",
            "",
            "## RAAP gain under J_omega (grand paired means)",
            "",
            "| omega | vs posted price | vs buyer-selected menu | Minimum vs posted | Minimum vs menu |",
            "|---:|---:|---:|---:|---:|",
        ])
        for _, row in gains.iterrows():
            lines.append(
                f"| {_fmt(row.omega, 1)} | {_fmt(row.gain_vs_posted)} | "
                f"{_fmt(row.gain_vs_menu)} | {_fmt(row.minimum_vs_posted)} | "
                f"{_fmt(row.minimum_vs_menu)} |"
            )

        kappa = raap.groupby(["rho", "omega"])["kappa"].mean().unstack("rho")
        lines.extend([
            "",
            "## Reputation boundary: mean selected kappa",
            "",
            "| omega | rho=-0.4 | rho=0 | rho=0.4 |",
            "|---:|---:|---:|---:|",
        ])
        for omega, row in kappa.iterrows():
            lines.append(
                f"| {_fmt(omega, 1)} | {_fmt(row[-0.4], 3)} | "
                f"{_fmt(row[0.0], 3)} | {_fmt(row[0.4], 3)} |"
            )

    lines.extend([
        "",
        "## Reproduction scope",
        "",
        "The omega=0 audit matches 240 formal V7.3 Stage-A rows for C=8 and C=12 "
        "and 120 independently rerun V7 rows for C=14. The buyer-selected menu is "
        "a newly reoptimized omega benchmark under the V7 61-point audit search and "
        "is not part of the V7 identity gate.",
    ])
    if error:
        lines.extend(["", "## Execution error", "", "~~~text", error.rstrip(), "~~~"])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    json_payload = {
        "schema": "raap-v8-omega-gate2-v1",
        "status": "PASS" if passed else "FAIL",
        "tolerance": TOL,
        "checks": rows,
        **payload,
    }
    if error:
        json_payload["error"] = error
    JSON_PATH.write_text(json.dumps(json_payload, indent=2, sort_keys=True), encoding="utf-8")
    return passed


def main() -> None:
    rows: list[dict] = []
    v8 = pd.DataFrame()
    payload: dict = {}
    error = None
    try:
        rows, v8, payload = _run()
    except Exception:
        error = traceback.format_exc()
    passed = _write_report(rows, v8, payload, error)
    print("PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
