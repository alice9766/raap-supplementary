from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t


MECHANISMS = ("RAAP", "rank_allowance", "reputation_uniform", "posted_price")


def _mean_ci(values: pd.Series) -> tuple[float, float, float]:
    array = pd.to_numeric(values, errors="raise").to_numpy(dtype=float)
    mean = float(np.mean(array))
    if array.size < 2:
        return mean, float("nan"), float("nan")
    sem = float(np.std(array, ddof=1) / np.sqrt(array.size))
    critical = float(t.ppf(0.975, array.size - 1))
    return mean, mean - critical * sem, mean + critical * sem


def _quota_gap(left: str, right: str) -> float:
    a = np.asarray(json.loads(left), dtype=float)
    b = np.asarray(json.loads(right), dtype=float)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _coordinate_json(row: pd.Series) -> str:
    if row["mechanism"] == "posted_price":
        value = {
            "posted_price": float(row["posted_price"]),
            "posted_price_quantile": float(row["posted_price_quantile"]),
            "quota": json.loads(row["quota_vector"]),
        }
    else:
        value = {
            "kappa": float(row["kappa"]),
            "reserve": float(row["reserve"]),
            "reserve_quantile": float(row["reserve_quantile"]),
            "quota": json.loads(row["quota_vector"]),
        }
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _legacy_identity(results: pd.DataFrame, package_root: Path) -> tuple[pd.DataFrame, dict]:
    new = results[results["search_version"] == "legacy31"].copy()
    old_path = package_root / "data" / "verification" / "campaign_a_full_seed_policy.csv"
    old = pd.read_csv(old_path, usecols=[
        "rho", "capacity", "lam", "gamma", "omega", "root_seed", "mechanism",
        "kappa", "reserve", "reserve_quantile", "posted_price",
        "posted_price_quantile", "k_eps", "quota_levels", "quota_vector",
        "fit_hash", "holdout_hash", "fit_J", "holdout_J",
        "fit_violation_rate", "holdout_violation_rate",
    ])
    old = old[
        np.isclose(old["capacity"], 12.0)
        & np.isclose(old["lam"], 6.0)
        & np.isclose(old["gamma"], 2.0)
        & np.isclose(old["omega"], 1.0)
        & old["root_seed"].isin(new["root_seed"])
        & old["rho"].isin(new["rho"])
    ].copy()
    merge_key = ["rho", "root_seed", "mechanism"]
    old = old.rename(columns={
        column: f"{column}_approved" for column in old.columns if column not in merge_key
    })
    new = new.rename(columns={
        column: f"{column}_rerun" for column in new.columns if column not in merge_key
    })
    merged = old.merge(
        new,
        on=merge_key,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    rows = []
    numeric_pairs = (
        ("fit_J", "fit_J"),
        ("holdout_J", "selection_J"),
        ("fit_violation_rate", "fit_violation_rate"),
        ("holdout_violation_rate", "selection_violation_rate"),
        ("kappa", "kappa"),
        ("reserve", "reserve"),
        ("reserve_quantile", "reserve_quantile"),
        ("posted_price", "posted_price"),
        ("posted_price_quantile", "posted_price_quantile"),
        ("k_eps", "k_eps_fit"),
        ("quota_levels", "quota_levels"),
    )
    for old_name, new_name in numeric_pairs:
        left = pd.to_numeric(merged[f"{old_name}_approved"], errors="coerce")
        right = pd.to_numeric(merged[f"{new_name}_rerun"], errors="coerce")
        gap = (left - right).abs()
        rows.append({
            "field": f"{old_name}->{new_name}",
            "max_abs_diff": float(gap.max(skipna=True) if gap.notna().any() else 0.0),
            "nan_mismatch": int((left.isna() ^ right.isna()).sum()),
        })
    quota_gaps = [
        _quota_gap(a, b)
        for a, b in zip(merged["quota_vector_approved"], merged["quota_vector_rerun"])
        if isinstance(a, str) and isinstance(b, str)
    ]
    rows.append({
        "field": "quota_vector",
        "max_abs_diff": float(max(quota_gaps, default=0.0)),
        "nan_mismatch": 0,
    })
    for old_name, new_name in (("fit_hash", "fit_hash"), ("holdout_hash", "selection_hash")):
        mismatch = int((merged[f"{old_name}_approved"] != merged[f"{new_name}_rerun"]).sum())
        rows.append({"field": f"{old_name}->{new_name}", "max_abs_diff": 0.0,
                     "nan_mismatch": mismatch})
    detail = pd.DataFrame(rows)
    numeric_detail = detail[~detail["field"].str.contains("hash")]
    hash_detail = detail[detail["field"].str.contains("hash")]
    report = {
        "approved_rows": int(len(old)),
        "rerun_rows": int(len(new)),
        "left_only": int((merged["_merge"] == "left_only").sum()),
        "right_only": int((merged["_merge"] == "right_only").sum()),
        "max_numeric_gap": float(numeric_detail["max_abs_diff"].max()),
        "max_numeric_or_nan_mismatch_count": int(numeric_detail["nan_mismatch"].max()),
        "sample_hash_mismatch_count": int(hash_detail["nan_mismatch"].sum()),
        "sample_hash_match": bool(hash_detail["nan_mismatch"].sum() == 0),
        "sample_hash_interpretation": (
            "Content hashes are platform-sensitive because transformed floating arrays "
            "are regenerated through distribution quantile functions; numerical and "
            "policy identity are the portability gate."
        ),
    }
    report["pass"] = bool(
        report["left_only"] == 0
        and report["right_only"] == 0
        and report["max_numeric_gap"] <= 1e-9
        and report["max_numeric_or_nan_mismatch_count"] == 0
    )
    return detail, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    revision_root = args.revision_root.resolve()
    package_root = args.package_root.resolve()
    results_path = revision_root / "results" / "c1" / "c1_seed_policy_results.csv"
    output_dir = revision_root / "results" / "c1"
    frame = pd.read_csv(results_path)
    sys.path.insert(0, str(package_root / "code" / "src"))
    from ecr_raap.intervals import deterministic_seed

    expected_fit_seed = frame["root_seed"].map(
        lambda root: deterministic_seed(int(root), "fit")
    )
    expected_selection_seed = frame["root_seed"].map(
        lambda root: deterministic_seed(int(root), "holdout")
    )
    seed_identity_pass = bool(
        (frame["fit_seed"] == expected_fit_seed).all()
        and (frame["selection_seed"] == expected_selection_seed).all()
    )
    if not seed_identity_pass:
        raise AssertionError("fit or selection seed differs from the approved derivation")
    config = json.loads(
        (revision_root / "configs" / "c1_search_refinement_v1.json").read_text()
    )

    forbidden_columns = [column for column in frame if "confirm" in column.lower()]
    if forbidden_columns:
        raise AssertionError(f"C1 result contains confirmation columns: {forbidden_columns}")
    key = ["rho", "root_seed", "search_version", "mechanism"]
    if frame[key].duplicated().any():
        raise AssertionError("duplicate C1 result keys")
    if set(frame["mechanism"]) != set(MECHANISMS):
        raise AssertionError("policy-class set differs from the C1 protocol")
    if set(frame["search_version"]) != {"legacy31", "refined61_switch"}:
        raise AssertionError("search-version set differs from the C1 protocol")
    group_sizes = frame.groupby(["rho", "root_seed"]).size()
    if not (group_sizes == 8).all():
        raise AssertionError("each rho/root group must contain eight rows")
    expected_groups = len(config["root_seeds"]) * len(config["rho_values"])
    if not args.allow_partial and len(group_sizes) != expected_groups:
        raise AssertionError(
            f"expected {expected_groups} complete groups, found {len(group_sizes)}"
        )

    identity_detail, identity_report = _legacy_identity(frame, package_root)
    identity_detail.to_csv(output_dir / "c1_legacy_identity_fields.csv", index=False)

    old = frame[frame["search_version"] == "legacy31"].copy()
    new = frame[frame["search_version"] == "refined61_switch"].copy()
    paired = old.merge(
        new,
        on=["rho", "root_seed", "mechanism"],
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )
    paired["absolute_change"] = paired["selection_J_new"] - paired["selection_J_old"]
    paired["relative_change_pct"] = (
        100.0 * paired["absolute_change"]
        / np.maximum(np.abs(paired["selection_J_old"]), 1e-12)
    )
    paired["fit_change"] = paired["fit_J_new"] - paired["fit_J_old"]
    paired["old_policy_coordinates"] = paired.apply(
        lambda row: _coordinate_json(pd.Series({
            "mechanism": row["mechanism"],
            "kappa": row["kappa_old"],
            "reserve": row["reserve_old"],
            "reserve_quantile": row["reserve_quantile_old"],
            "posted_price": row["posted_price_old"],
            "posted_price_quantile": row["posted_price_quantile_old"],
            "quota_vector": row["quota_vector_old"],
        })), axis=1,
    )
    paired["new_policy_coordinates"] = paired.apply(
        lambda row: _coordinate_json(pd.Series({
            "mechanism": row["mechanism"],
            "kappa": row["kappa_new"],
            "reserve": row["reserve_new"],
            "reserve_quantile": row["reserve_quantile_new"],
            "posted_price": row["posted_price_new"],
            "posted_price_quantile": row["posted_price_quantile_new"],
            "quota_vector": row["quota_vector_new"],
        })), axis=1,
    )
    seed_columns = [
        "rho", "root_seed", "mechanism", "selection_J_old", "selection_J_new",
        "absolute_change", "relative_change_pct", "fit_change",
        "old_policy_coordinates", "new_policy_coordinates",
        "candidate_origin_new", "selection_violation_rate_old",
        "selection_violation_rate_new", "policy_hash_old", "policy_hash_new",
    ]
    paired[seed_columns].sort_values(["rho", "mechanism", "root_seed"]).to_csv(
        output_dir / "c1_search_precision_seed.csv", index=False, float_format="%.17g"
    )

    summary_rows = []
    for (rho, mechanism), group in paired.groupby(["rho", "mechanism"], sort=True):
        abs_mean, abs_low, abs_high = _mean_ci(group["absolute_change"])
        rel_mean, rel_low, rel_high = _mean_ci(group["relative_change_pct"])
        summary_rows.append({
            "rho": float(rho),
            "mechanism": mechanism,
            "roots": int(len(group)),
            "old_selection_J_mean": float(group["selection_J_old"].mean()),
            "refined_selection_J_mean": float(group["selection_J_new"].mean()),
            "paired_change_mean": abs_mean,
            "paired_change_ci95_low": abs_low,
            "paired_change_ci95_high": abs_high,
            "paired_relative_change_pct_mean": rel_mean,
            "paired_relative_change_pct_ci95_low": rel_low,
            "paired_relative_change_pct_ci95_high": rel_high,
            "paired_relative_change_pct_min": float(group["relative_change_pct"].min()),
            "paired_relative_change_pct_max": float(group["relative_change_pct"].max()),
            "old_selection_violation_rate_mean": float(
                group["selection_violation_rate_old"].mean()
            ),
            "refined_selection_violation_rate_mean": float(
                group["selection_violation_rate_new"].mean()
            ),
            "selected_policy_changed_roots": int(
                (group["policy_hash_old"] != group["policy_hash_new"]).sum()
            ),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        output_dir / "c1_search_precision_summary.csv", index=False,
        float_format="%.17g",
    )

    gap_rows = []
    for version, group in frame.groupby("search_version"):
        cube = group.pivot(
            index=["rho", "root_seed"], columns="mechanism", values="selection_J"
        ).reset_index()
        for benchmark in ("rank_allowance", "reputation_uniform", "posted_price"):
            for row in cube.itertuples(index=False):
                base = float(getattr(row, benchmark))
                gap_rows.append({
                    "rho": float(row.rho),
                    "root_seed": int(row.root_seed),
                    "search_version": version,
                    "comparison": f"RAAP_minus_{benchmark}",
                    "gap_absolute": float(row.RAAP) - base,
                    "gap_relative_pct": 100.0 * (float(row.RAAP) - base) / max(abs(base), 1e-12),
                })
    gaps = pd.DataFrame(gap_rows)
    gap_pair = gaps[gaps["search_version"] == "legacy31"].merge(
        gaps[gaps["search_version"] == "refined61_switch"],
        on=["rho", "root_seed", "comparison"],
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )
    gap_pair["gap_relative_pct_change"] = (
        gap_pair["gap_relative_pct_new"] - gap_pair["gap_relative_pct_old"]
    )
    gap_summary_rows = []
    for (rho, comparison), group in gap_pair.groupby(["rho", "comparison"], sort=True):
        mean, low, high = _mean_ci(group["gap_relative_pct_change"])
        gap_summary_rows.append({
            "rho": float(rho),
            "comparison": comparison,
            "roots": int(len(group)),
            "old_gap_relative_pct_mean": float(group["gap_relative_pct_old"].mean()),
            "refined_gap_relative_pct_mean": float(group["gap_relative_pct_new"].mean()),
            "gap_change_percentage_points_mean": mean,
            "gap_change_percentage_points_ci95_low": low,
            "gap_change_percentage_points_ci95_high": high,
        })
    pd.DataFrame(gap_summary_rows).to_csv(
        output_dir / "c1_mechanism_gap_summary.csv", index=False,
        float_format="%.17g",
    )

    tolerance = float(
        config["adaptive_refinement"]["mean_selection_objective_improvement_trigger_fraction"]
    )
    trigger_rows = summary[
        summary["paired_relative_change_pct_mean"] > 100.0 * tolerance
    ][["rho", "mechanism", "paired_relative_change_pct_mean"]]
    nondecrease_gap = float(paired["absolute_change"].min())
    nesting_pass = nondecrease_gap >= -1e-9
    objective_identity_max = float(max(
        frame["fit_objective_identity_residual"].max(),
        frame["selection_objective_identity_residual"].max(),
    ))
    report = {
        "status": "PASS" if identity_report["pass"] and nesting_pass and objective_identity_max <= 1e-10 else "FAIL",
        "complete_group_count": int(len(group_sizes)),
        "expected_group_count": int(expected_groups),
        "partial_run": bool(len(group_sizes) != expected_groups),
        "rows": int(len(frame)),
        "legacy_identity": identity_report,
        "candidate_nesting_min_selection_change": nondecrease_gap,
        "candidate_nesting_pass": nesting_pass,
        "objective_identity_max_residual": objective_identity_max,
        "fit_selection_seed_identity_pass": seed_identity_pass,
        "confirmation_columns_present": False,
        "adaptive_refinement_trigger_fraction": tolerance,
        "refined121_triggered": bool(len(trigger_rows) > 0),
        "trigger_cells": trigger_rows.to_dict("records"),
        "interpretation_rule": "coordinate changes alone do not trigger further refinement",
    }
    with (output_dir / "c1_validation.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if report["status"] != "PASS":
        raise RuntimeError(report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
