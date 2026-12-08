from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


MECHANISMS = {"RAAP", "rank_allowance", "reputation_uniform", "posted_price"}


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    array = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    mean = float(array.mean())
    if len(array) < 2:
        return mean, float("nan"), float("nan")
    half = float(t.ppf(0.975, len(array) - 1) * array.std(ddof=1) / np.sqrt(len(array)))
    return mean, mean - half, mean + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    root = args.revision_root.resolve()
    output_dir = root / "results" / "c1"
    parent_all = pd.read_csv(output_dir / "c1_seed_policy_results.csv")
    parent = parent_all[parent_all["search_version"] == "refined61_switch"].copy()
    child = pd.read_csv(output_dir / "c1_refined121_seed_policy_results.csv")
    for data in (parent, child):
        data["rho"] = pd.to_numeric(data["rho"], errors="raise").astype(float).round(12)
        data["root_seed"] = pd.to_numeric(data["root_seed"], errors="raise").astype(int)
    config = json.loads((root / "configs" / "c1_adaptive_refinement_v1.json").read_text())

    if any("confirm" in column.lower() for column in child.columns):
        raise AssertionError("121-point results contain confirmation columns")
    key = ["rho", "root_seed", "mechanism"]
    if parent[key].duplicated().any() or child[key].duplicated().any():
        raise AssertionError("duplicate policy keys")
    if set(child["mechanism"]) != MECHANISMS:
        raise AssertionError("121-point policy family is incomplete")
    group_sizes = child.groupby(["rho", "root_seed"]).size()
    expected_groups = 30
    if not (group_sizes == 4).all():
        raise AssertionError("each 121-point root/environment group needs four policies")
    if not args.allow_partial and len(group_sizes) != expected_groups:
        raise AssertionError(f"expected {expected_groups} groups, found {len(group_sizes)}")

    paired = parent.merge(
        child,
        on=key,
        suffixes=("_61", "_121"),
        validate="one_to_one",
    )
    paired["absolute_change"] = paired["selection_J_121"] - paired["selection_J_61"]
    paired["relative_change_pct"] = (
        100.0 * paired["absolute_change"]
        / np.maximum(np.abs(paired["selection_J_61"]), 1e-12)
    )
    paired["fit_change"] = paired["fit_J_121"] - paired["fit_J_61"]
    paired["policy_changed"] = paired["policy_hash_61"] != paired["policy_hash_121"]
    nesting_min = float(paired["absolute_change"].min())
    same_seed = bool(
        (paired["fit_seed_61"] == paired["fit_seed_121"]).all()
        and (paired["selection_seed_61"] == paired["selection_seed_121"]).all()
    )
    same_samples = bool(
        (paired["fit_hash_61"] == paired["fit_hash_121"]).all()
        and (paired["selection_hash_61"] == paired["selection_hash_121"]).all()
    )
    seed_columns = [
        "rho", "root_seed", "mechanism", "selection_J_61", "selection_J_121",
        "absolute_change", "relative_change_pct", "fit_change", "policy_changed",
        "candidate_origin_121", "selection_violation_rate_61",
        "selection_violation_rate_121", "policy_hash_61", "policy_hash_121",
    ]
    paired[seed_columns].sort_values(["rho", "mechanism", "root_seed"]).to_csv(
        output_dir / "c1_121_search_precision_seed.csv", index=False,
        float_format="%.17g",
    )

    rows = []
    for (rho, mechanism), group in paired.groupby(["rho", "mechanism"], sort=True):
        abs_mean, abs_low, abs_high = mean_ci(group["absolute_change"])
        rel_mean, rel_low, rel_high = mean_ci(group["relative_change_pct"])
        rows.append({
            "rho": float(rho),
            "mechanism": mechanism,
            "roots": int(len(group)),
            "selection_J_61_mean": float(group["selection_J_61"].mean()),
            "selection_J_121_mean": float(group["selection_J_121"].mean()),
            "paired_change_mean": abs_mean,
            "paired_change_ci95_low": abs_low,
            "paired_change_ci95_high": abs_high,
            "paired_relative_change_pct_mean": rel_mean,
            "paired_relative_change_pct_ci95_low": rel_low,
            "paired_relative_change_pct_ci95_high": rel_high,
            "paired_relative_change_pct_min": float(group["relative_change_pct"].min()),
            "paired_relative_change_pct_max": float(group["relative_change_pct"].max()),
            "policy_changed_roots": int(group["policy_changed"].sum()),
            "selection_violation_rate_61_mean": float(
                group["selection_violation_rate_61"].mean()
            ),
            "selection_violation_rate_121_mean": float(
                group["selection_violation_rate_121"].mean()
            ),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(
        output_dir / "c1_121_search_precision_summary.csv", index=False,
        float_format="%.17g",
    )

    gaps = []
    for label, data in (("refined61_switch", parent), ("refined121_switch", child)):
        cube = data.pivot(index=["rho", "root_seed"], columns="mechanism", values="selection_J").reset_index()
        for benchmark in ("rank_allowance", "reputation_uniform", "posted_price"):
            for row in cube.itertuples(index=False):
                base = float(getattr(row, benchmark))
                gaps.append({
                    "rho": float(row.rho),
                    "root_seed": int(row.root_seed),
                    "search_version": label,
                    "comparison": f"RAAP_minus_{benchmark}",
                    "gap_relative_pct": 100.0 * (float(row.RAAP) - base) / max(abs(base), 1e-12),
                })
    gaps = pd.DataFrame(gaps)
    gap_pair = gaps[gaps["search_version"] == "refined61_switch"].merge(
        gaps[gaps["search_version"] == "refined121_switch"],
        on=["rho", "root_seed", "comparison"],
        suffixes=("_61", "_121"),
        validate="one_to_one",
    )
    gap_pair["gap_change_percentage_points"] = (
        gap_pair["gap_relative_pct_121"] - gap_pair["gap_relative_pct_61"]
    )
    gap_rows = []
    for (rho, comparison), group in gap_pair.groupby(["rho", "comparison"], sort=True):
        mean, low, high = mean_ci(group["gap_change_percentage_points"])
        gap_rows.append({
            "rho": float(rho),
            "comparison": comparison,
            "roots": int(len(group)),
            "gap_relative_pct_61_mean": float(group["gap_relative_pct_61"].mean()),
            "gap_relative_pct_121_mean": float(group["gap_relative_pct_121"].mean()),
            "gap_change_percentage_points_mean": mean,
            "gap_change_percentage_points_ci95_low": low,
            "gap_change_percentage_points_ci95_high": high,
        })
    pd.DataFrame(gap_rows).to_csv(
        output_dir / "c1_121_mechanism_gap_summary.csv", index=False,
        float_format="%.17g",
    )

    threshold = float(config["mean_selection_objective_improvement_trigger_fraction"])
    triggers = summary[
        summary["paired_relative_change_pct_mean"] > 100.0 * threshold
    ][["rho", "mechanism", "paired_relative_change_pct_mean"]]
    report = {
        "status": "PASS" if nesting_min >= -1e-9 and same_seed and same_samples else "FAIL",
        "complete_group_count": int(len(group_sizes)),
        "expected_group_count": expected_groups,
        "partial_run": bool(len(group_sizes) != expected_groups),
        "candidate_nesting_min_selection_change": nesting_min,
        "fit_selection_seed_identity_pass": same_seed,
        "fit_selection_sample_identity_pass": same_samples,
        "objective_identity_max_residual": float(max(
            child["fit_objective_identity_residual"].max(),
            child["selection_objective_identity_residual"].max(),
        )),
        "confirmation_columns_present": False,
        "adaptive_refinement_trigger_fraction": threshold,
        "refined241_triggered": bool(len(triggers) > 0),
        "trigger_cells": triggers.to_dict("records"),
    }
    with (output_dir / "c1_121_validation.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if report["status"] != "PASS":
        raise RuntimeError(report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
