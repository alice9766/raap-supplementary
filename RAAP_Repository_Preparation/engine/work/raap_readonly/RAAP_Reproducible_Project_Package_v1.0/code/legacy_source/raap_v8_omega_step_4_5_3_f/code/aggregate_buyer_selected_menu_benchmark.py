"""Aggregate the reported buyer-selected posted-menu benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SEEDS = tuple(range(2026071201, 2026071211))
RHOS = (-0.4, 0.0, 0.4)


def mean_ci(values: pd.Series) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    half = float(student_t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return mean, mean - half, mean + half


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        "J_posted_up_to_3",
        "J_RAAP",
        "RAAP_vs_menu3_absolute",
        "RAAP_vs_menu3_pct",
        "confirm_violation_menu3",
        "confirm_violation_RAAP",
        "tiers_selected_menu3",
    )
    rows = []
    for rho, group in df.groupby("rho", sort=True):
        for metric in metrics:
            mean, lo, hi = mean_ci(group[metric])
            rows.append({
                "rho": rho,
                "metric": metric,
                "runs": len(group),
                "mean": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "minimum": float(group[metric].min()),
                "maximum": float(group[metric].max()),
            })
    return pd.DataFrame(rows)


def table_rows(agg: pd.DataFrame) -> pd.DataFrame:
    lookup = agg.set_index(["rho", "metric"])
    labels = {-0.4: "Conflict", 0.0: "Independence", 0.4: "Alignment"}
    rows = []
    for rho in RHOS:
        def cell(metric: str, digits: int = 2) -> str:
            r = lookup.loc[(rho, metric)]
            return (
                f"{r['mean']:.{digits}f} "
                f"[{r['ci95_low']:.{digits}f}, {r['ci95_high']:.{digits}f}]"
            )
        tiers = lookup.loc[(rho, "tiers_selected_menu3")]
        exceed = lookup.loc[(rho, "confirm_violation_menu3")]
        rows.append({
            "scenario": labels[rho],
            "J_menu": cell("J_posted_up_to_3"),
            "J_RAAP": cell("J_RAAP"),
            "delta_J_menu": cell("RAAP_vs_menu3_absolute"),
            "RAAP_gain_pct": cell("RAAP_vs_menu3_pct"),
            "effective_tiers": (
                f"{int(round(tiers['mean']))} (all runs)"
                if tiers["minimum"] == tiers["maximum"]
                else f"{tiers['minimum']:.0f}--{tiers['maximum']:.0f}"
            ),
            "confirmation_exceedance": f"{exceed['mean']:.3f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-dir", type=Path,
        default=ROOT / "data" / "buyer_selected_menu_runs",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data" / "buyer_selected_menu_benchmark",
    )
    args = parser.parse_args()
    files = sorted(
        p for p in args.runs_dir.glob("buyer_selected_menu_seed_*.csv")
        if not p.name.endswith("_policies.csv")
    )
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    seeds = tuple(sorted(df.seed.astype(int).unique()))
    if seeds != EXPECTED_SEEDS:
        raise AssertionError(f"expected seeds {EXPECTED_SEEDS}, found {seeds}")
    if len(df) != len(EXPECTED_SEEDS) * len(RHOS):
        raise AssertionError(f"expected 30 scenario rows, found {len(df)}")
    if set(df.search_mode) != {"audit"}:
        raise AssertionError("reported benchmark must use the 61-point audit search")
    if not np.all(df.design_violation_menu3 <= 0.04 + 1e-12):
        raise AssertionError("menu design tolerance failed")
    if not np.all(df.confirm_violation_menu3 <= 0.05 + 1e-12):
        raise AssertionError("menu confirmation tolerance failed")
    if not bool(df.nested_holdout_verified.all() and df.common_confirmation_verified.all()):
        raise AssertionError("protocol verification failed")
    if not np.all(df.RAAP_vs_menu3_absolute > 0.0):
        raise AssertionError("reported paired difference changed sign")

    agg = aggregate(df)
    table = table_rows(agg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "buyer_selected_menu_seed_level.csv", index=False)
    agg.to_csv(args.output_dir / "buyer_selected_menu_summary.csv", index=False)
    table.to_csv(args.output_dir / "buyer_selected_menu_table.csv", index=False)
    print(args.output_dir / "buyer_selected_menu_seed_level.csv")
    print(args.output_dir / "buyer_selected_menu_summary.csv")
    print(args.output_dir / "buyer_selected_menu_table.csv")


if __name__ == "__main__":
    main()

