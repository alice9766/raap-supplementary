"""Curvature-misspecification comparison for one root seed.

Scenario: rho=-0.4, C=8, lambda=6. Policies are selected with strict
maximization under either the benchmark design curvature gamma=2 or the true
curvature gamma_true in {1,1.5,2,3,4}. Both selected policies are evaluated on
the same confirmation markets using gamma_true. The percentage difference is
100*(J_true_design-J_gamma2_design)/abs(J_true_design), so positive values favor
designing with the true curvature.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code' / 'src'))
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.splits import make_market_splits
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_sla import estimate_coefficients_sla, candidates_for_table_sla
from ecr_raap.optimize import select_on_holdout, evaluate_policy
from ecr_raap.sla_admission import MARGIN_ONLY

TRUE_GAMMAS = (1.0, 1.5, 2.0, 3.0, 4.0)


def select_raap(fit_samples, hold_samples, cfg, search, gamma, lam=6.0):
    kappas = [float(x) for x in np.linspace(search.kappa_min, search.kappa_max, search.kappa_points)]
    fit_p = {k: prepare_markets(fit_samples, cfg, k, gamma) for k in kappas}
    hold_p = {k: prepare_markets(hold_samples, cfg, k, gamma) for k in kappas}
    finalists = []
    for k in kappas:
        table = estimate_coefficients_sla(fit_p[k], search, sla=MARGIN_ONLY)
        candidates = candidates_for_table_sla(table, k, lam, cfg, True, 'RAAP')
        candidates = sorted(candidates, key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve))[:search.top_reserves_per_kappa]
        p, _ = select_on_holdout(candidates, hold_p, lam, tolerance_fraction=0.0)
        finalists.append(p)
    p, _ = select_on_holdout(finalists, hold_p, lam, tolerance_fraction=0.0)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'data' / 'curvature_misspec_runs')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = ModelConfig(capacity=8.0)
    search = SearchConfig(kappa_min=0.0, kappa_max=1.0, kappa_points=31,
                          reserve_points=31, top_reserves_per_kappa=5,
                          near_optimal_tolerance=0.0)
    rho, lam = -0.4, 6.0
    split = make_market_splits(args.seed, cfg, rho, 800, 1800, 2400)

    policies = {}
    for gamma in TRUE_GAMMAS:
        policies[gamma] = select_raap(split.fit, split.holdout, cfg, search, gamma, lam)
        print(f'seed={args.seed} selected gamma={gamma:g} kappa={policies[gamma].kappa:.4f} reserve_q={policies[gamma].reserve_quantile:.4f}', flush=True)

    benchmark_policy = policies[2.0]
    rows = []
    for gamma_true in TRUE_GAMMAS:
        prepared_true_bench = prepare_markets(split.confirm, cfg, benchmark_policy.kappa, gamma_true)
        out_bench = evaluate_policy(prepared_true_bench, benchmark_policy, lam)
        J_bench = float(out_bench['objective'].mean())

        true_policy = policies[gamma_true]
        prepared_true_opt = prepare_markets(split.confirm, cfg, true_policy.kappa, gamma_true)
        out_true = evaluate_policy(prepared_true_opt, true_policy, lam)
        J_true = float(out_true['objective'].mean())
        diff_pct = 100.0 * (J_true - J_bench) / max(abs(J_true), 1e-12)
        rows.append({
            'rho': rho, 'capacity': 8.0, 'lam': lam, 'seed': args.seed,
            'design_gamma': 2.0, 'true_gamma': gamma_true,
            'J_design_gamma2': J_bench, 'J_true_gamma_design': J_true,
            'objective_difference_pct': diff_pct,
            'kappa_design_gamma2': benchmark_policy.kappa,
            'kappa_true_gamma': true_policy.kappa,
            'reserve_q_design_gamma2': benchmark_policy.reserve_quantile,
            'reserve_q_true_gamma': true_policy.reserve_quantile,
            'fit_markets': 800, 'selection_markets': 1800, 'confirmation_markets': 2400,
            'kappa_grid_points': 31, 'selector': 'strict_maximizer',
        })
        print(f'seed={args.seed} true_gamma={gamma_true:g} diff={diff_pct:.4f}%', flush=True)

    out_path = args.output_dir / f'curvature_misspec_seed_{args.seed}.csv'
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(out_path, flush=True)

if __name__ == '__main__':
    main()
