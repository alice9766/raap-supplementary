from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


CLASS_ORDER = ("one_level", "up_to_two_levels", "full_raap")


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    array = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    mean = float(array.mean())
    if array.size < 2:
        return mean, float("nan"), float("nan")
    half = float(t.ppf(0.975, array.size - 1) * array.std(ddof=1) / np.sqrt(array.size))
    return mean, mean - half, mean + half


def _add_interval(row: dict, prefix: str, values: pd.Series) -> None:
    mean, low, high = mean_ci(values)
    row[f"{prefix}_mean"] = mean
    row[f"{prefix}_ci95_low"] = low
    row[f"{prefix}_ci95_high"] = high


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    root = args.revision_root.resolve()
    result_dir = root / "results" / "c3"
    data = pd.read_csv(result_dir / "c3_seed_policy_results.csv")
    parent = pd.read_csv(root / "results" / "c1" / "c1_refined121_seed_policy_results.csv")

    if any(
        token in column.lower()
        for column in data.columns
        for token in ("confirmation", "risk_seed", "sla_risk")
    ):
        raise AssertionError("C3 results contain forbidden confirmation or risk fields")
    data["rho"] = pd.to_numeric(data["rho"], errors="raise").astype(float).round(12)
    data["root_seed"] = pd.to_numeric(data["root_seed"], errors="raise").astype(int)
    key = ["rho", "root_seed", "mechanism"]
    if data[key].duplicated().any():
        raise AssertionError("duplicate C3 policy keys")
    if set(data["mechanism"]) != set(CLASS_ORDER):
        raise AssertionError("C3 policy family is incomplete")
    group_sizes = data.groupby(["rho", "root_seed"]).size()
    expected_groups = 30
    if not (group_sizes == 3).all():
        raise AssertionError("every C3 group must contain exactly three policy classes")
    if not args.allow_partial and len(group_sizes) != expected_groups:
        raise AssertionError(f"expected {expected_groups} C3 groups, found {len(group_sizes)}")

    cube = data.pivot(
        index=["rho", "root_seed"], columns="mechanism", values="selection_J"
    ).reset_index()
    cube["D21_absolute"] = cube["up_to_two_levels"] - cube["one_level"]
    cube["D32_absolute"] = cube["full_raap"] - cube["up_to_two_levels"]
    cube["D31_absolute"] = cube["full_raap"] - cube["one_level"]
    cube["D21_relative_pct"] = (
        100.0 * cube["D21_absolute"] / np.maximum(np.abs(cube["one_level"]), 1e-12)
    )
    cube["D32_relative_pct"] = (
        100.0 * cube["D32_absolute"]
        / np.maximum(np.abs(cube["up_to_two_levels"]), 1e-12)
    )
    cube["D31_relative_pct"] = (
        100.0 * cube["D31_absolute"] / np.maximum(np.abs(cube["one_level"]), 1e-12)
    )

    policy_fields = data.pivot(
        index=["rho", "root_seed"], columns="mechanism",
        values=["quota_levels", "selected_break_rank", "kappa", "reserve"],
    )
    policy_fields.columns = [f"{field}_{name}" for field, name in policy_fields.columns]
    seed_comparison = cube.merge(
        policy_fields.reset_index(), on=["rho", "root_seed"], validate="one_to_one"
    ).sort_values(["rho", "root_seed"])
    seed_comparison.to_csv(
        result_dir / "c3_seed_comparison.csv", index=False, float_format="%.17g"
    )

    rows = []
    for rho, group in seed_comparison.groupby("rho", sort=True):
        row = {
            "rho": float(rho),
            "roots": int(len(group)),
            "one_level_selection_J_mean": float(group["one_level"].mean()),
            "up_to_two_levels_selection_J_mean": float(group["up_to_two_levels"].mean()),
            "full_raap_selection_J_mean": float(group["full_raap"].mean()),
            "two_level_selected_strict_two_roots": int(
                (group["quota_levels_up_to_two_levels"] == 2).sum()
            ),
            "full_raap_selected_three_level_roots": int(
                (group["quota_levels_full_raap"] == 3).sum()
            ),
        }
        for metric in (
            "D21_absolute", "D21_relative_pct",
            "D32_absolute", "D32_relative_pct",
            "D31_absolute", "D31_relative_pct",
        ):
            _add_interval(row, metric, group[metric])
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(
        result_dir / "c3_two_level_summary.csv", index=False, float_format="%.17g"
    )

    parent = parent[parent["mechanism"].isin(["RAAP", "reputation_uniform"])].copy()
    parent["rho"] = pd.to_numeric(parent["rho"], errors="raise").astype(float).round(12)
    parent["root_seed"] = pd.to_numeric(parent["root_seed"], errors="raise").astype(int)
    parent_one = parent[parent["mechanism"] == "reputation_uniform"][[
        "rho", "root_seed", "fit_hash", "selection_hash", "selection_J"
    ]].rename(columns={"selection_J": "parent_one_J"})
    parent_full = parent[parent["mechanism"] == "RAAP"][[
        "rho", "root_seed", "selection_J"
    ]].rename(columns={"selection_J": "parent_full_J"})
    parent_pair = parent_one.merge(parent_full, on=["rho", "root_seed"], validate="one_to_one")
    c3_pairs = data[data["mechanism"].isin(["one_level", "full_raap"])][[
        "rho", "root_seed", "mechanism", "fit_hash", "selection_hash", "selection_J"
    ]]
    c3_cube = c3_pairs.pivot(
        index=["rho", "root_seed"], columns="mechanism", values="selection_J"
    ).reset_index()
    checks = parent_pair.merge(c3_cube, on=["rho", "root_seed"], validate="one_to_one")

    sample_identity = bool(
        data.merge(
            parent_one[["rho", "root_seed", "fit_hash", "selection_hash"]],
            on=["rho", "root_seed"], suffixes=("_c3", "_c1"), validate="many_to_one",
        )[["fit_hash_c3", "fit_hash_c1", "selection_hash_c3", "selection_hash_c1"]]
        .apply(lambda row: row.fit_hash_c3 == row.fit_hash_c1 and row.selection_hash_c3 == row.selection_hash_c1, axis=1)
        .all()
    )
    objective_identity_max = float(max(
        data["fit_objective_identity_residual"].max(),
        data["selection_objective_identity_residual"].max(),
    ))
    final_D21_min = float(seed_comparison["D21_absolute"].min())
    final_D32_min = float(seed_comparison["D32_absolute"].min())
    fixed_D21_min = float(data["fixed_coordinate_fit_D21_min"].min())
    fixed_D32_min = float(data["fixed_coordinate_fit_D32_min"].min())
    per_kappa_D21_min = float(data["per_kappa_selection_D21_min"].min())
    per_kappa_D32_min = float(data["per_kappa_selection_D32_min"].min())
    quota_class_pass = bool(
        (data.loc[data["mechanism"] == "one_level", "quota_levels"] <= 1).all()
        and (data.loc[data["mechanism"] == "up_to_two_levels", "quota_levels"] <= 2).all()
        and (data.loc[data["mechanism"] == "full_raap", "quota_levels"] <= 3).all()
    )
    parent_preservation = bool(
        (checks["one_level"] + 1e-9 >= checks["parent_one_J"]).all()
        and (checks["full_raap"] + 1e-9 >= checks["parent_full_J"]).all()
    )
    pass_checks = bool(
        sample_identity
        and objective_identity_max <= 1e-10
        and min(final_D21_min, final_D32_min) >= -1e-9
        and min(fixed_D21_min, fixed_D32_min) >= -2e-8
        and min(per_kappa_D21_min, per_kappa_D32_min) >= -1e-9
        and quota_class_pass
        and parent_preservation
    )
    report = {
        "status": "PASS" if pass_checks else "FAIL",
        "complete_group_count": int(len(group_sizes)),
        "expected_group_count": expected_groups,
        "partial_run": bool(len(group_sizes) != expected_groups),
        "fit_selection_sample_identity_pass": sample_identity,
        "objective_identity_max_residual": objective_identity_max,
        "fixed_coordinate_fit_D21_min": fixed_D21_min,
        "fixed_coordinate_fit_D32_min": fixed_D32_min,
        "per_kappa_selection_D21_min": per_kappa_D21_min,
        "per_kappa_selection_D32_min": per_kappa_D32_min,
        "global_selection_D21_min": final_D21_min,
        "global_selection_D32_min": final_D32_min,
        "quota_class_definition_pass": quota_class_pass,
        "c1_parent_preservation_pass": parent_preservation,
        "confirmation_or_risk_fields_present": False,
        "manuscript_modified": False,
    }
    (result_dir / "c3_validation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    if report["status"] != "PASS":
        raise RuntimeError(report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
