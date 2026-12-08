from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def interval(values: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    half = float(student_t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return mean, mean - half, mean + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.revision_root.resolve()
    result = root / "results" / "c2"
    budget = pd.read_csv(result / "c2_seed_budget_results.csv")
    diagnostics = pd.read_csv(result / "c2_candidate_cap_diagnostics.csv")
    final = budget[budget["budget_name"] == "first_expansion"].copy()

    rows = []
    for rho, group in final.groupby("rho", sort=True):
        gap_abs = group["raap_minus_menu_selection_J"].to_numpy(dtype=float)
        gap_pct = group["raap_minus_menu_selection_pct"].to_numpy(dtype=float)
        abs_mean, abs_low, abs_high = interval(gap_abs)
        pct_mean, pct_low, pct_high = interval(gap_pct)
        rows.append({
            "rho": rho,
            "n_roots": len(group),
            "mean_menu_selection_J": float(group["selection_J"].mean()),
            "mean_raap_selection_J": float(group["raap_selection_J"].mean()),
            "mean_raap_minus_menu_J": abs_mean,
            "raap_minus_menu_J_ci95_low": abs_low,
            "raap_minus_menu_J_ci95_high": abs_high,
            "mean_raap_minus_menu_pct": pct_mean,
            "raap_minus_menu_pct_ci95_low": pct_low,
            "raap_minus_menu_pct_ci95_high": pct_high,
            "mean_cumulative_candidates": float(group["cumulative_candidate_count"].mean()),
            "min_cumulative_candidates": int(group["cumulative_candidate_count"].min()),
            "max_cumulative_candidates": int(group["cumulative_candidate_count"].max()),
            "mean_selection_violation_rate": float(group["selection_violation_rate"].mean()),
            "selected_max_group_tiers": int(group["max_group_tiers"].max()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(result / "c2_final_summary.csv", index=False, float_format="%.17g")

    cap = diagnostics.groupby(["budget_name", "structure"], sort=True).agg(
        cells=("root_seed", "size"),
        adaptive_parent_cap_active_cells=("adaptive_parent_cap_active", "sum"),
        joint_partial_cap_active_cells=("joint_partial_cap_active", "sum"),
        joint_finalist_cap_active_cells=("joint_finalist_cap_active", "sum"),
        mean_finalist_count=("finalist_count", "mean"),
        max_finalist_count=("finalist_count", "max"),
    ).reset_index()
    cap.to_csv(result / "c2_cap_summary.csv", index=False, float_format="%.17g")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
