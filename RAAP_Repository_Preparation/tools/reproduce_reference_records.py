#!/usr/bin/env python3
"""Recompute Table 4 and reference commitment means from saved records.

This command reads archived replication-level results. It does not generate
markets, search for policies, or alter any archived input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


ENVIRONMENTS = {-0.4: "Conflict", 0.0: "Independent", 0.4: "Aligned"}
CLASSES = ("RAAP", "rank_allowance", "reputation_uniform", "posted_price", "up_to_two_levels")
SOURCE = Path("extensions/consistency/data/economic_results.csv")


def mean_interval(values):
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("A confidence interval requires at least two finite replications")
    mean = float(x.mean())
    half = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half, "replications": len(x)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / SOURCE
    output = (args.output or root / "generated/reference_records").resolve()
    if output == source.parent or source.parent in output.parents:
        raise ValueError("Choose an output directory outside archived input directories")
    data = pd.read_csv(source)
    required = {"task", "policy_class", "rho", "root_seed", "J", "sample_hash", "sample_seed", "sample_group_id", "mean_commitment"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {sorted(required-set(data.columns))}")
    headline = data[(data.task == "headline") & data.policy_class.isin(CLASSES)].copy()
    if headline.duplicated(["rho", "root_seed", "policy_class"]).any():
        raise ValueError("Duplicate reference policy slots")
    output.mkdir(parents=True, exist_ok=True)
    panel_a, panel_b, paired = [], [], []
    for rho, environment in ENVIRONMENTS.items():
        rows = headline[np.isclose(headline.rho, rho)]
        if set(rows.policy_class) != set(CLASSES):
            raise ValueError(f"Missing policy classes in {environment}")
        counts = rows.groupby("policy_class").size()
        if not (counts == 10).all():
            raise ValueError(f"Expected ten replications per policy class in {environment}")
        for field in ("sample_hash", "sample_seed", "sample_group_id"):
            if not (rows.groupby("root_seed")[field].nunique() == 1).all():
                raise ValueError(f"Paired policies do not share {field} in {environment}")
        values = rows.pivot(index="root_seed", columns="policy_class", values="J").sort_index()
        full = values.RAAP
        one = values.reputation_uniform
        two = values.up_to_two_levels
        for name, baseline in (
            ("Reputation weighting", "rank_allowance"),
            ("Allowance differentiation", "reputation_uniform"),
            ("Joint", "posted_price"),
        ):
            relative = 100.0 * (full - values[baseline]) / values[baseline]
            panel_a.append({"environment": environment, "rho": rho, "comparison": name,
                            "baseline": baseline, "unit": "percent", **mean_interval(relative)})
        for name, relative in (
            ("At most two levels relative to one level", 100.0 * (two - one) / one),
            ("Full RAAP relative to at most two levels", 100.0 * (full - two) / two),
        ):
            panel_b.append({"environment": environment, "rho": rho, "comparison": name,
                            "unit": "percent", **mean_interval(relative)})
        denominator = float((full - one).mean())
        if abs(denominator) < 1e-12:
            raise ValueError("Mean full differentiation gain is zero")
        share = 100.0 * float((two - one).mean()) / denominator
        panel_b.append({"environment": environment, "rho": rho,
                        "comparison": "Share of differentiation gain captured by at most two levels",
                        "unit": "percent", "mean": share, "ci_low": np.nan, "ci_high": np.nan,
                        "replications": len(values)})
        for seed, row in values.iterrows():
            paired.append({"environment": environment, "rho": rho, "root_seed": int(seed),
                           **row.to_dict(), "two_minus_one": float(row.up_to_two_levels-row.reputation_uniform),
                           "full_minus_one": float(row.RAAP-row.reputation_uniform)})
    commitment = []
    for task, locations in (
        ("headline", "Table D.5 Panel C (cap 3); Table D.7"),
        ("hard_cap", "Main Table 6"),
    ):
        rows = data[(data.task == task) & (data.policy_class == "RAAP") & np.isclose(data.rho, 0.0)]
        mean = float(rows.mean_commitment.mean())
        commitment.append({"task": task, "environment": "Independent", "policy_class": "RAAP",
                           "replications": len(rows), "mean_total_commitment": mean,
                           "display_two_decimals": f"{mean:.2f}", "paper_locations": locations})
    pd.DataFrame(panel_a).to_csv(output / "table4_panel_a.csv", index=False, float_format="%.17g")
    pd.DataFrame(panel_b).to_csv(output / "table4_panel_b.csv", index=False, float_format="%.17g")
    pd.DataFrame(paired).to_csv(output / "table4_paired_payoffs.csv", index=False, float_format="%.17g")
    pd.DataFrame(commitment).to_csv(output / "reference_commitment_means.csv", index=False, float_format="%.17g")
    metadata = {
        "input": str(SOURCE), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "method": "Saved-record aggregation; no market generation or policy search",
        "table4_intervals": "Pointwise two-sided 95% Student-t intervals over ten paired replications",
        "share_definition": "100 * mean(J_two - J_one) / mean(J_full - J_one); no interval reported",
        "relative_difference_definition": "Calculate 100*(J_policy-J_baseline)/J_baseline within each replication, then average",
        "commitment_means": commitment,
    }
    (output / "sources_and_methods.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Table 4 records and commitment means to {output}")
    for item in commitment:
        print(f"{item['task']}: n={item['replications']}, mean={item['mean_total_commitment']:.15g}, display={item['display_two_decimals']}")


if __name__ == "__main__":
    main()
