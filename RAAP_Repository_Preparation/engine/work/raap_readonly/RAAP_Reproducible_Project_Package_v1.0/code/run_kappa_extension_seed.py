"""Extended-domain reputation-weight diagnostic for one complete root seed.

The script preserves the benchmark fit/select/freeze/confirm protocol and the
original 31-point grid on [0, 1].  It augments that grid with points from 1.05
through a finite upper bound (3 by default).  Baseline and extended policies
are selected from the same markets and evaluated on common confirmation
markets.  A separately optimized posted-price policy supplies the denominator
for the materiality ratio q_kappa.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.baseline_fixed_plan import (
    evaluate_fixed_plan,
    fit_fixed_plan_candidates,
    select_fixed_plan_on_holdout,
)
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize import evaluate_policy, select_on_holdout
from ecr_raap.optimize_sla import candidates_for_table_sla, estimate_coefficients_sla
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits


RHOS = (-0.4, 0.0, 0.4)


def kappa_grid(upper: float) -> tuple[list[float], list[float]]:
    baseline = [float(x) for x in np.linspace(0.0, 1.0, 31)]
    if upper <= 1.0:
        return baseline, baseline
    extension = [float(x) for x in np.arange(1.05, upper + 1e-9, 0.05)]
    return baseline, baseline + extension


def select_within_kappa(table, prepared_hold, cfg, kappa: float, lam: float):
    candidates = candidates_for_table_sla(table, kappa, lam, cfg, True, "RAAP")
    candidates = sorted(
        candidates,
        key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve),
    )[:5]
    policy, outcomes = select_on_holdout(
        candidates, {kappa: prepared_hold}, lam, tolerance_fraction=0.0
    )
    return policy, float(outcomes["objective"].mean())


def select_across_kappas(finalists, prepared_hold, lam: float):
    policy, outcomes = select_on_holdout(
        finalists, prepared_hold, lam, tolerance_fraction=0.0
    )
    return policy, float(outcomes["objective"].mean())


def run_seed(
    seed: int,
    upper: float,
    fit_markets: int,
    holdout_markets: int,
    confirmation_markets: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    capacity = 12.0
    lam = 6.0
    gamma = 2.0
    cfg = ModelConfig(capacity=capacity)
    baseline_grid, extended_grid = kappa_grid(upper)
    search = SearchConfig(
        kappa_min=0.0,
        kappa_max=upper,
        kappa_points=len(extended_grid),
        reserve_points=31,
        top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )

    summaries: list[dict] = []
    profiles: list[dict] = []

    for rho in RHOS:
        split = make_market_splits(
            seed,
            cfg,
            rho,
            fit_markets,
            holdout_markets,
            confirmation_markets,
        )
        fit_prepared = {
            k: prepare_markets(split.fit, cfg, k, gamma) for k in extended_grid
        }
        hold_prepared = {
            k: prepare_markets(split.holdout, cfg, k, gamma) for k in extended_grid
        }
        tables = {
            k: estimate_coefficients_sla(fit_prepared[k], search, sla=MARGIN_ONLY)
            for k in extended_grid
        }

        finalists = []
        for k in extended_grid:
            policy_k, holdout_j = select_within_kappa(
                tables[k], hold_prepared[k], cfg, k, lam
            )
            finalists.append(policy_k)
            confirm = evaluate_policy(
                prepare_markets(split.confirm, cfg, k, gamma), policy_k, lam
            )
            profiles.append(
                {
                    "rho": rho,
                    "capacity": capacity,
                    "lam": lam,
                    "gamma": gamma,
                    "seed": seed,
                    "kappa": k,
                    "holdout_J": holdout_j,
                    "confirmation_J": float(confirm["objective"].mean()),
                    "reserve_quantile": policy_k.reserve_quantile,
                    "quota_levels": policy_k.quota_levels,
                }
            )

        baseline_finalists = [p for p in finalists if p.kappa <= 1.0 + 1e-12]
        baseline_policy, baseline_holdout_j = select_across_kappas(
            baseline_finalists, hold_prepared, lam
        )
        extended_policy, extended_holdout_j = select_across_kappas(
            finalists, hold_prepared, lam
        )

        baseline_out = evaluate_policy(
            prepare_markets(split.confirm, cfg, baseline_policy.kappa, gamma),
            baseline_policy,
            lam,
        )
        extended_out = evaluate_policy(
            prepare_markets(split.confirm, cfg, extended_policy.kappa, gamma),
            extended_policy,
            lam,
        )
        j_baseline = float(baseline_out["objective"].mean())
        j_extended = float(extended_out["objective"].mean())

        fixed_candidates, _, _ = fit_fixed_plan_candidates(
            split.fit, cfg, gamma, lam, MARGIN_ONLY
        )
        posted_policy, _ = select_fixed_plan_on_holdout(
            fixed_candidates, split.holdout, cfg, gamma, lam
        )
        posted_out = evaluate_fixed_plan(split.confirm, cfg, gamma, posted_policy, lam)
        j_posted = float(np.mean(posted_out["objective"]))

        gain = j_extended - j_baseline
        headline = j_baseline - j_posted
        g_kappa = 100.0 * gain / max(abs(j_baseline), 1e-12)
        q_kappa = gain / headline if abs(headline) > 1e-12 else np.nan
        summaries.append(
            {
                "rho": rho,
                "capacity": capacity,
                "lam": lam,
                "gamma": gamma,
                "seed": seed,
                "fit_markets": fit_markets,
                "holdout_markets": holdout_markets,
                "confirmation_markets": confirmation_markets,
                "kappa_upper": upper,
                "kappa_baseline": baseline_policy.kappa,
                "kappa_extended": extended_policy.kappa,
                "extended_above_one": extended_policy.kappa > 1.0 + 1e-12,
                "extended_at_upper": abs(extended_policy.kappa - upper) < 1e-12,
                "reserve_q_baseline": baseline_policy.reserve_quantile,
                "reserve_q_extended": extended_policy.reserve_quantile,
                "levels_baseline": baseline_policy.quota_levels,
                "levels_extended": extended_policy.quota_levels,
                "holdout_J_baseline": baseline_holdout_j,
                "holdout_J_extended": extended_holdout_j,
                "J_baseline": j_baseline,
                "J_extended": j_extended,
                "J_posted": j_posted,
                "gain_absolute": gain,
                "g_kappa_pct": g_kappa,
                "q_kappa": q_kappa,
            }
        )
        print(
            f"seed={seed} rho={rho:+.1f} "
            f"k_base={baseline_policy.kappa:.3f} "
            f"k_ext={extended_policy.kappa:.3f} "
            f"gain={gain:.6f} g={g_kappa:.4f}% q={q_kappa:.4f}",
            flush=True,
        )

    return pd.DataFrame(summaries), pd.DataFrame(profiles)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--upper", type=float, default=3.0)
    parser.add_argument("--fit-markets", type=int, default=800)
    parser.add_argument("--holdout-markets", type=int, default=1800)
    parser.add_argument("--confirmation-markets", type=int, default=2400)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "kappa_extension_runs",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, profile = run_seed(
        args.seed,
        args.upper,
        args.fit_markets,
        args.holdout_markets,
        args.confirmation_markets,
    )
    summary_path = args.output_dir / f"kappa_extension_seed_{args.seed}.csv"
    profile_path = args.output_dir / f"kappa_extension_profile_seed_{args.seed}.csv"
    summary.to_csv(summary_path, index=False)
    profile.to_csv(profile_path, index=False)
    print(summary_path, flush=True)
    print(profile_path, flush=True)


if __name__ == "__main__":
    main()
