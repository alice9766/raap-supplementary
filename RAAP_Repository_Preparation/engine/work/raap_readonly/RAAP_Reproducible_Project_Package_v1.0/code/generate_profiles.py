"""Regenerate the profiled outer-policy objective and allowance schedules."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.splits import make_market_splits
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_sla import estimate_coefficients_sla, candidates_for_table_sla
from ecr_raap.optimize import select_on_holdout, evaluate_policy
from ecr_raap.sla_admission import MARGIN_ONLY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT / "data")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--capacity", type=float, default=12.0)
    ap.add_argument("--lambda-value", type=float, default=6.0)
    ap.add_argument("--gamma", type=float, default=2.0)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    search = SearchConfig(kappa_min=0.0, kappa_max=1.0, kappa_points=31,
                          reserve_points=31, top_reserves_per_kappa=5,
                          near_optimal_tolerance=0.0)
    kappas = [float(x) for x in np.linspace(0.0, 1.0, 31)]
    rows_k, rows_r, rows_q = [], [], []
    for rho in (-0.4, 0.0, 0.4):
        for offset in range(args.seeds):
            seed = 2026071201 + offset
            cfg = ModelConfig(capacity=args.capacity)
            split = make_market_splits(seed, cfg, rho, 800, 1800, 2400)
            fit_p = {k: prepare_markets(split.fit, cfg, k, args.gamma) for k in kappas}
            hold_p = {k: prepare_markets(split.holdout, cfg, k, args.gamma) for k in kappas}
            tables = {k: estimate_coefficients_sla(fit_p[k], search, sla=MARGIN_ONLY) for k in kappas}
            best = {}
            for k in kappas:
                candidates = candidates_for_table_sla(tables[k], k, args.lambda_value, cfg, True, "RAAP")
                candidates = sorted(candidates, key=lambda p: (-p.fit_objective, p.reserve_quantile))[:5]
                best[k], _ = select_on_holdout(candidates, hold_p, args.lambda_value, tolerance_fraction=0.0)
                j = float(evaluate_policy(hold_p[k], best[k], args.lambda_value)["objective"].mean())
                rows_k.append({"rho": rho, "seed": seed, "kappa": k, "J": j})
            selected, _ = select_on_holdout(list(best.values()), hold_p, args.lambda_value, tolerance_fraction=0.0)
            candidates = candidates_for_table_sla(tables[selected.kappa], selected.kappa,
                                                  args.lambda_value, cfg, True, "RAAP")
            for p in candidates:
                j = float(evaluate_policy(hold_p[selected.kappa], p, args.lambda_value)["objective"].mean())
                rows_r.append({"rho": rho, "seed": seed,
                               "reserve_quantile": p.reserve_quantile, "J": j})
            for rank, quota in enumerate(selected.quota, 1):
                rows_q.append({"rho": rho, "seed": seed, "rank": rank,
                               "quota": float(quota), "kappa": selected.kappa,
                               "reserve_quantile": selected.reserve_quantile})
    pd.DataFrame(rows_k).to_csv(args.output / "profile_kappa.csv", index=False)
    pd.DataFrame(rows_r).to_csv(args.output / "profile_reserve.csv", index=False)
    pd.DataFrame(rows_q).to_csv(args.output / "allowance_profiles.csv", index=False)

if __name__ == "__main__":
    main()
