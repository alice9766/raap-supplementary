"""Campaign B1: exposure-curvature misspecification rerun at omega in {0,1}.

The locked experiment is rho=-0.4, C=8, lambda=6, design gamma=2,
true gamma in {1,1.5,2,3,4}, ten root seeds, strict selection, and the
original 800/1800/2400 fit-select-confirm split.  At each omega every policy
is independently fit, selected, frozen, and evaluated; omega=0 is the identity
gate and omega=1 is the manuscript successor asset.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SOURCE_ROOT = Path('/mnt/data/campaignA_source/raap_v8_omega_step_4_5_3_f')
sys.path.insert(0, str(SOURCE_ROOT / 'code' / 'src'))

from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.splits import make_market_splits
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_sla import estimate_coefficients_sla, candidates_for_table_sla, prefix_quota_sum
from ecr_raap.optimize import select_on_holdout as select_on_holdout_v7, evaluate_policy as evaluate_policy_v7
from ecr_raap.optimize_omega import (
    candidates_for_table_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY

TRUE_GAMMAS = (1.0, 1.5, 2.0, 3.0, 4.0)
ROOT_SEEDS = tuple(range(2026071201, 2026071211))
RHO = -0.4
CAPACITY = 8.0
LAMBDA = 6.0
DESIGN_GAMMA = 2.0
FIT_N = 800
HOLD_N = 1800
CONF_N = 2400


def _quota_json(quota: np.ndarray) -> str:
    return json.dumps([float(x) for x in np.asarray(quota, dtype=float)], separators=(',', ':'))


def _table_row(table: Any, reserve: float) -> int:
    idx = np.flatnonzero(table.reserve == float(reserve))
    if idx.size == 1:
        return int(idx[0])
    idx = np.flatnonzero(np.isclose(table.reserve, float(reserve), atol=0.0, rtol=1e-14))
    if idx.size != 1:
        raise RuntimeError(f'cannot map reserve {reserve} to one coefficient row')
    return int(idx[0])


def _select_legacy(tables, fit_p, hold_p, cfg, search, gamma):
    finalists = []
    for k in sorted(tables):
        cands = candidates_for_table_sla(tables[k], k, LAMBDA, cfg, True, 'RAAP')
        cands = sorted(cands, key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve))[:search.top_reserves_per_kappa]
        p, _ = select_on_holdout_v7(cands, hold_p, LAMBDA, tolerance_fraction=0.0)
        finalists.append(p)
    p, out = select_on_holdout_v7(finalists, hold_p, LAMBDA, tolerance_fraction=0.0)
    return p, out


def _select_omega(tables, fit_p, hold_p, cfg, search, omega):
    finalists = []
    for k in sorted(tables):
        cands = candidates_for_table_omega(tables[k], k, LAMBDA, cfg, True, 'RAAP', omega=float(omega))
        cands = top_candidates_omega(cands, search.top_reserves_per_kappa)
        p, _ = select_on_holdout_omega(
            cands, hold_p, LAMBDA, omega=float(omega), cfg=cfg,
            tolerance_fraction=0.0,
        )
        finalists.append(p)
    p, out = select_on_holdout_omega(
        finalists, hold_p, LAMBDA, omega=float(omega), cfg=cfg,
        tolerance_fraction=0.0,
    )
    return p, out


def _means(out: dict[str, np.ndarray]) -> dict[str, float]:
    result = {
        'R': float(np.mean(out['revenue'])),
        'L': float(np.mean(out['exposure'])),
        'J': float(np.mean(out['objective'])),
        'admission_count': float(np.mean(out['admission_count'])),
        'realized_quota': float(np.mean(out['realized_quota'])),
    }
    if 'exceedance' in out:
        result['O'] = float(np.mean(out['exceedance']))
        result['omega_O'] = float(np.mean(out['omega_exceedance']))
        result['exceedance_probability'] = float(np.mean(out['exceedance_indicator']))
    else:
        result['O'] = float(np.mean(np.maximum(out['realized_quota'] - CAPACITY, 0.0)))
        result['omega_O'] = 0.0
        result['exceedance_probability'] = float(np.mean(out['realized_quota'] > CAPACITY))
    result['lambda_L'] = LAMBDA * result['L']
    result['normalized_expected_excess'] = result['O'] / CAPACITY
    result['objective_identity_residual'] = abs(result['J'] - (result['R'] - result['lambda_L'] - result['omega_O']))
    return result


def _policy_meta(policy, table, hold_out: dict[str, np.ndarray]) -> dict[str, Any]:
    row = _table_row(table, policy.reserve)
    return {
        'kappa': float(policy.kappa),
        'reserve': float(policy.reserve),
        'reserve_quantile': float(policy.reserve_quantile),
        'quota_vector': _quota_json(policy.quota),
        'd1': float(np.asarray(policy.quota)[0]),
        'dn': float(np.asarray(policy.quota)[-1]),
        'quota_levels': int(policy.quota_levels),
        'positive_increments': int(policy.positive_upgrades),
        'k_eps': int(table.k_eps[row]),
        'fit_J': float(policy.fit_objective),
        'fit_R': float(policy.fit_revenue),
        'fit_L': float(policy.fit_exposure),
        'fit_O': float(getattr(policy, 'fit_exceedance', 0.0)),
        'holdout_J': float(np.mean(hold_out['objective'])),
        'holdout_R': float(np.mean(hold_out['revenue'])),
        'holdout_L': float(np.mean(hold_out['exposure'])),
        'holdout_O': float(np.mean(hold_out.get('exceedance', np.maximum(hold_out['realized_quota'] - CAPACITY, 0.0)))),
        'prefix_sum': float(prefix_quota_sum(policy.quota, int(table.k_eps[row]))),
        'feasibility_residual': max(0.0, float(prefix_quota_sum(policy.quota, int(table.k_eps[row])) - CAPACITY)),
    }


def run_seed(root_seed: int, omega: float, output_dir: str) -> str:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'curvature_misspec_seed_{root_seed}_omega{omega:g}.csv'
    parity_path = out_dir / f'curvature_policy_identity_seed_{root_seed}.csv'
    if out_path.exists() and (omega != 0.0 or parity_path.exists()):
        return str(out_path)

    cfg = ModelConfig(capacity=CAPACITY)
    search = SearchConfig(
        kappa_min=0.0, kappa_max=1.0, kappa_points=31,
        reserve_points=31, top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )
    split = make_market_splits(root_seed, cfg, RHO, FIT_N, HOLD_N, CONF_N)
    kappas = [float(x) for x in np.linspace(search.kappa_min, search.kappa_max, search.kappa_points)]

    policies: dict[float, Any] = {}
    policy_meta: dict[float, dict[str, Any]] = {}
    legacy_parity_rows: list[dict[str, Any]] = []

    for gamma in TRUE_GAMMAS:
        fit_p = {k: prepare_markets(split.fit, cfg, k, gamma) for k in kappas}
        hold_p = {k: prepare_markets(split.holdout, cfg, k, gamma) for k in kappas}
        tables = {k: estimate_coefficients_sla(fit_p[k], search, sla=MARGIN_ONLY) for k in kappas}

        if float(omega) == 0.0:
            legacy_p, legacy_hold = _select_legacy(tables, fit_p, hold_p, cfg, search, gamma)
            omega_p, omega_hold = _select_omega(tables, fit_p, hold_p, cfg, search, 0.0)
            legacy_parity_rows.append({
                'root_seed': root_seed,
                'gamma': gamma,
                'kappa_abs_diff': abs(float(legacy_p.kappa) - float(omega_p.kappa)),
                'reserve_abs_diff': abs(float(legacy_p.reserve) - float(omega_p.reserve)),
                'reserve_quantile_abs_diff': abs(float(legacy_p.reserve_quantile) - float(omega_p.reserve_quantile)),
                'quota_max_abs_diff': float(np.max(np.abs(np.asarray(legacy_p.quota) - np.asarray(omega_p.quota)))),
                'fit_J_abs_diff': abs(float(legacy_p.fit_objective) - float(omega_p.fit_objective)),
                'fit_R_abs_diff': abs(float(legacy_p.fit_revenue) - float(omega_p.fit_revenue)),
                'fit_L_abs_diff': abs(float(legacy_p.fit_exposure) - float(omega_p.fit_exposure)),
                'holdout_J_abs_diff': abs(float(np.mean(legacy_hold['objective'])) - float(np.mean(omega_hold['objective']))),
                'quota_levels_match': int(legacy_p.quota_levels == omega_p.quota_levels),
                'positive_increments_match': int(legacy_p.positive_upgrades == omega_p.positive_upgrades),
            })
            p, hold_out = omega_p, omega_hold
        else:
            p, hold_out = _select_omega(tables, fit_p, hold_p, cfg, search, float(omega))

        policies[gamma] = p
        policy_meta[gamma] = _policy_meta(p, tables[p.kappa], hold_out)

    if legacy_parity_rows:
        pd.DataFrame(legacy_parity_rows).to_csv(parity_path, index=False, float_format='%.17g')

    benchmark_policy = policies[DESIGN_GAMMA]
    rows = []
    for gamma_true in TRUE_GAMMAS:
        p_bench = benchmark_policy
        p_true = policies[gamma_true]
        prepared_bench = prepare_markets(split.confirm, cfg, p_bench.kappa, gamma_true)
        prepared_true = prepare_markets(split.confirm, cfg, p_true.kappa, gamma_true)
        out_bench = evaluate_policy_omega(prepared_bench, p_bench, LAMBDA, omega=float(omega), cfg=cfg)
        out_true = evaluate_policy_omega(prepared_true, p_true, LAMBDA, omega=float(omega), cfg=cfg)
        mb = _means(out_bench)
        mt = _means(out_true)
        diff = mt['J'] - mb['J']
        denom = abs(mt['J'])
        if denom <= 1e-12:
            raise RuntimeError(f'nonpositive/near-zero denominator root={root_seed}, gamma={gamma_true}, J={mt["J"]}')
        pct = 100.0 * diff / denom
        bmeta = policy_meta[DESIGN_GAMMA]
        tmeta = policy_meta[gamma_true]
        row = {
            'rho': RHO, 'capacity': CAPACITY, 'lam': LAMBDA, 'omega': float(omega),
            'seed': root_seed, 'root_seed': root_seed,
            'design_gamma': DESIGN_GAMMA, 'true_gamma': gamma_true,
            'J_design_gamma2': mb['J'], 'J_true_gamma_design': mt['J'],
            'objective_unit_difference': diff,
            'objective_difference_pct': pct,
            'R_design_gamma2': mb['R'], 'R_true_gamma_design': mt['R'],
            'L_design_gamma2': mb['L'], 'L_true_gamma_design': mt['L'],
            'lambda_L_design_gamma2': mb['lambda_L'], 'lambda_L_true_gamma_design': mt['lambda_L'],
            'O_design_gamma2': mb['O'], 'O_true_gamma_design': mt['O'],
            'omega_O_design_gamma2': mb['omega_O'], 'omega_O_true_gamma_design': mt['omega_O'],
            'exceedance_probability_design_gamma2': mb['exceedance_probability'],
            'exceedance_probability_true_gamma_design': mt['exceedance_probability'],
            'normalized_expected_excess_design_gamma2': mb['normalized_expected_excess'],
            'normalized_expected_excess_true_gamma_design': mt['normalized_expected_excess'],
            'objective_identity_residual_design_gamma2': mb['objective_identity_residual'],
            'objective_identity_residual_true_gamma_design': mt['objective_identity_residual'],
            'kappa_design_gamma2': bmeta['kappa'], 'kappa_true_gamma': tmeta['kappa'],
            'reserve_design_gamma2': bmeta['reserve'], 'reserve_true_gamma': tmeta['reserve'],
            'reserve_q_design_gamma2': bmeta['reserve_quantile'], 'reserve_q_true_gamma': tmeta['reserve_quantile'],
            'quota_design_gamma2': bmeta['quota_vector'], 'quota_true_gamma': tmeta['quota_vector'],
            'k_eps_design_gamma2': bmeta['k_eps'], 'k_eps_true_gamma': tmeta['k_eps'],
            'quota_levels_design_gamma2': bmeta['quota_levels'], 'quota_levels_true_gamma': tmeta['quota_levels'],
            'positive_increments_design_gamma2': bmeta['positive_increments'],
            'positive_increments_true_gamma': tmeta['positive_increments'],
            'fit_J_design_gamma2': bmeta['fit_J'], 'fit_J_true_gamma': tmeta['fit_J'],
            'holdout_J_design_gamma2': bmeta['holdout_J'], 'holdout_J_true_gamma': tmeta['holdout_J'],
            'feasibility_residual_design_gamma2': bmeta['feasibility_residual'],
            'feasibility_residual_true_gamma': tmeta['feasibility_residual'],
            'fit_hash': split.fit_hash, 'holdout_hash': split.holdout_hash, 'confirm_hash': split.confirm_hash,
            'fit_markets': FIT_N, 'selection_markets': HOLD_N, 'confirmation_markets': CONF_N,
            'kappa_grid_points': 31, 'reserve_grid_points': 31, 'top_reserves_per_kappa': 5,
            'selector': 'strict_maximizer', 'tolerance_fraction': 0.0,
        }
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(out_path, index=False, float_format='%.17g')
    return str(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--omega', type=float, choices=[0.0, 1.0], required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=5)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_seed, seed, args.omega, str(args.output_dir)): seed for seed in ROOT_SEEDS}
        for fut in as_completed(futures):
            seed = futures[fut]
            try:
                path = fut.result()
                tasks.append(path)
                print(f'done omega={args.omega:g} root={seed}: {path}', flush=True)
            except Exception as exc:
                print(f'FAILED omega={args.omega:g} root={seed}: {exc!r}', flush=True)
                raise

    files = sorted(args.output_dir.glob(f'curvature_misspec_seed_*_omega{args.omega:g}.csv'))
    if len(files) != len(ROOT_SEEDS):
        raise RuntimeError(f'expected {len(ROOT_SEEDS)} files, found {len(files)}')
    frame = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    frame = frame.sort_values(['root_seed', 'true_gamma']).reset_index(drop=True)
    out = args.output_dir.parent / f'curvature_misspecification_omega{args.omega:g}.csv'
    frame.to_csv(out, index=False, float_format='%.17g')
    print(out, flush=True)


if __name__ == '__main__':
    main()
