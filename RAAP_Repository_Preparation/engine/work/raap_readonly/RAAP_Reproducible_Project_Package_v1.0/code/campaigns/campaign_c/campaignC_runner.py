"""Campaign C: service-tolerance sensitivity rerun under omega in {0,1}.

The successor pipeline first reproduces the frozen omega=0 epsilon-sensitivity
asset and then reruns the identical design at omega=1. Source-semantic audit
shows that this historical Appendix E.8 panel uses the 0.5% near-optimal
operational selector across kappa, strict within-kappa reserve selection, a
20% design buffer (eps_design = 0.8 * eps_report), and the frozen posted-price
numerical-equivalence rule.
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

SOURCE_ROOT = Path('/mnt/data/campaignB2_source/raap_v8_omega_step_4_5_3_f')
sys.path.insert(0, str(SOURCE_ROOT / 'code' / 'src'))

from ecr_raap.baselines_omega import (
    evaluate_fixed_plan_omega,
    fit_fixed_plan_candidates_omega_grid,
    select_fixed_plan_on_holdout_omega,
)
from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import sample_markets
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import (
    OmegaPolicy,
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import SLAConfig
from ecr_raap.splits import make_market_splits

RHOS = (-0.4, 0.4)
EPS_GRID = (0.01, 0.025, 0.05, 0.1)
OMEGAS = (0.0, 1.0)
ROOT_SEEDS = tuple(range(2026071201, 2026071211))
CAPACITY = 8.0
LAMBDA = 6.0
GAMMA = 2.0
FIT_N, HOLD_N, CONF_N, LEGACY_CONF_N = 800, 1800, 2400, 2500
KAPPAS = tuple(float(x) for x in np.linspace(0.0, 1.0, 16))
SEARCH = SearchConfig(
    kappa_min=0.0,
    kappa_max=1.0,
    kappa_points=16,
    reserve_points=31,
    top_reserves_per_kappa=5,
    near_optimal_tolerance=0.005,
)
OUTER_TOL = 0.005
WITHIN_KAPPA_TOL = 0.0


def _sla(eps_report: float) -> SLAConfig:
    return SLAConfig(
        eps_report=float(eps_report),
        eps_design=float(0.8 * eps_report),
        k_method='point_alpha',
        ucb_conf=None,
    )


def _quota_json(q: np.ndarray | list[float]) -> str:
    return json.dumps([float(x) for x in np.asarray(q, dtype=float)], separators=(',', ':'))


def _copy_policy(p: OmegaPolicy, policy_class: str) -> OmegaPolicy:
    return OmegaPolicy(
        policy_class=policy_class,
        kappa=p.kappa,
        reserve=p.reserve,
        reserve_quantile=p.reserve_quantile,
        quota=np.asarray(p.quota, dtype=float).copy(),
        fit_objective=p.fit_objective,
        fit_revenue=p.fit_revenue,
        fit_exposure=p.fit_exposure,
        fit_capacity=p.fit_capacity,
        quota_levels=p.quota_levels,
        positive_upgrades=p.positive_upgrades,
        no_trade=p.no_trade,
        fit_exceedance=p.fit_exceedance,
        fit_exceedance_probability=p.fit_exceedance_probability,
        omega=p.omega,
        capacity_limit=p.capacity_limit,
    )


def _table_row(table: Any, reserve: float) -> int | None:
    if not np.isfinite(reserve):
        return None
    idx = np.flatnonzero(table.reserve == float(reserve))
    if idx.size:
        return int(idx[0])
    idx = np.flatnonzero(np.isclose(table.reserve, float(reserve), atol=0.0, rtol=1e-14))
    if idx.size != 1:
        raise RuntimeError(f'cannot map reserve={reserve} to one coefficient row')
    return int(idx[0])


def _select_operational_across_kappa(candidates, hold_p, cfg, omega: float):
    scored = []
    for policy in list(candidates):
        out = evaluate_policy_omega(hold_p[policy.kappa], policy, LAMBDA, omega=omega, cfg=cfg)
        scored.append((policy, out, float(np.mean(out['objective']))))
    best = max(item[2] for item in scored)
    scale = max(1.0, abs(best))
    eligible = [item for item in scored if item[2] >= best - OUTER_TOL * scale]
    eligible.sort(key=lambda item: (
        item[0].kappa,
        -float(np.mean(item[1]['admission_count'])),
        item[0].quota_levels,
        item[0].reserve_quantile,
    ))
    return eligible[0][0], eligible[0][1], best, len(eligible)


def _select_rank_classes(tables, hold_p, cfg, omega: float):
    raap_by_kappa: list[OmegaPolicy] = []
    uniform_by_kappa: list[OmegaPolicy] = []
    rank: OmegaPolicy | None = None
    rank_hold: dict[str, np.ndarray] | None = None

    for k in KAPPAS:
        rc = candidates_for_table_omega(tables[k], k, LAMBDA, cfg, True, 'RAAP', omega=omega)
        rp, rout = select_on_holdout_omega(
            top_candidates_omega(rc, SEARCH.top_reserves_per_kappa),
            hold_p,
            LAMBDA,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=WITHIN_KAPPA_TOL,
        )
        raap_by_kappa.append(rp)
        if k == 0.0:
            rank = _copy_policy(rp, 'rank_allowance')
            rank_hold = rout

        uc = candidates_for_table_omega(tables[k], k, LAMBDA, cfg, False, 'reputation_uniform', omega=omega)
        up, _ = select_on_holdout_omega(
            top_candidates_omega(uc, SEARCH.top_reserves_per_kappa),
            hold_p,
            LAMBDA,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=WITHIN_KAPPA_TOL,
        )
        uniform_by_kappa.append(up)

    raap, raap_hold, raap_best, raap_elig = _select_operational_across_kappa(raap_by_kappa, hold_p, cfg, omega)
    uniform, uniform_hold, uni_best, uni_elig = _select_operational_across_kappa(uniform_by_kappa, hold_p, cfg, omega)
    strict_raap, strict_raap_hold = select_on_holdout_omega(
        raap_by_kappa, hold_p, LAMBDA, omega=omega, cfg=cfg, tolerance_fraction=0.0
    )
    strict_uniform, strict_uniform_hold = select_on_holdout_omega(
        uniform_by_kappa, hold_p, LAMBDA, omega=omega, cfg=cfg, tolerance_fraction=0.0
    )
    assert rank is not None and rank_hold is not None
    selected = {'RAAP': raap, 'rank_allowance': rank, 'reputation_uniform': uniform}
    holds = {'RAAP': raap_hold, 'rank_allowance': rank_hold, 'reputation_uniform': uniform_hold}
    strict = {'RAAP': strict_raap, 'reputation_uniform': strict_uniform}
    strict_holds = {'RAAP': strict_raap_hold, 'reputation_uniform': strict_uniform_hold}
    selector_meta = {
        'RAAP': {'best_holdout_J': raap_best, 'eligible_count': raap_elig},
        'reputation_uniform': {'best_holdout_J': uni_best, 'eligible_count': uni_elig},
    }
    return selected, holds, strict, strict_holds, selector_meta


def _stats(out: dict[str, np.ndarray], cfg: ModelConfig, omega: float, prefix: str) -> dict[str, float]:
    R = np.asarray(out['revenue'], dtype=float)
    L = np.asarray(out['exposure'], dtype=float)
    J = np.asarray(out['objective'], dtype=float)
    S = np.asarray(out['realized_quota'], dtype=float)
    O = np.asarray(out.get('exceedance', np.maximum(S - cfg.capacity, 0.0)), dtype=float)
    I = np.asarray(out.get('exceedance_indicator', S > cfg.capacity), dtype=float)
    N = np.asarray(out['admission_count'], dtype=float)
    return {
        f'{prefix}_R': float(R.mean()),
        f'{prefix}_L': float(L.mean()),
        f'{prefix}_lambda_L': float(LAMBDA * L.mean()),
        f'{prefix}_O': float(O.mean()),
        f'{prefix}_omega_O': float(omega * O.mean()),
        f'{prefix}_J': float(J.mean()),
        f'{prefix}_admission_count': float(N.mean()),
        f'{prefix}_violation_rate': float(I.mean()),
        f'{prefix}_violation_ucb': float(clopper_pearson_upper(int(I.sum()), len(I))),
        f'{prefix}_max_S_over_C': float(S.max() / cfg.capacity),
        f'{prefix}_mean_S_over_C': float(S.mean() / cfg.capacity),
        f'{prefix}_mean_excess_over_C': float(O.mean() / cfg.capacity),
        f'{prefix}_identity_residual': float(np.max(np.abs(J - (R - LAMBDA * L - omega * O)))),
    }


def _rank_meta(policy: OmegaPolicy, table, cfg: ModelConfig) -> dict[str, Any]:
    row = _table_row(table, policy.reserve)
    k_eps = 0 if row is None else int(table.k_eps[row])
    q = np.asarray(policy.quota, dtype=float)
    return {
        'kappa': float(policy.kappa),
        'reserve': float(policy.reserve),
        'reserve_quantile': float(policy.reserve_quantile),
        'posted_price': np.nan,
        'posted_price_quantile': np.nan,
        'k_eps': k_eps,
        'quota_levels': int(policy.quota_levels),
        'positive_increments': int(policy.positive_upgrades),
        'quota_vector': _quota_json(q),
        'd1': float(q[0]),
        'dn': float(q[-1]),
        'floor_share': float(np.mean(np.isclose(q, cfg.quota_floor, atol=1e-10, rtol=0.0))),
        'prefix_load': float(q[:k_eps].sum()),
        'no_trade': bool(policy.no_trade),
    }


def _posted_meta(policy, cfg: ModelConfig) -> dict[str, Any]:
    q = float(policy.quota)
    return {
        'kappa': np.nan,
        'reserve': np.nan,
        'reserve_quantile': np.nan,
        'posted_price': float(policy.price),
        'posted_price_quantile': float(policy.price_quantile),
        'k_eps': int(policy.k_eps_fit),
        'quota_levels': 1,
        'positive_increments': int(q > cfg.quota_floor + 1e-9),
        'quota_vector': _quota_json([q]),
        'd1': q,
        'dn': q,
        'floor_share': float(np.isclose(q, cfg.quota_floor, atol=1e-10, rtol=0.0)),
        'prefix_load': float(policy.k_eps_fit * q),
        'no_trade': bool(policy.no_trade),
    }


def _checkpoint(output_dir: Path, root_seed: int, rho: float) -> Path:
    tag = 'm0p4' if rho < 0 else 'p0p4'
    return output_dir / 'runs' / f'epsilon_sensitivity_root_{root_seed}_rho_{tag}.csv'


def run_group(root_seed: int, rho: float, output_dir: str) -> str:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    out_dir = Path(output_dir)
    cp = _checkpoint(out_dir, root_seed, rho)
    expected_rows = len(EPS_GRID) * len(OMEGAS) * 4
    if cp.exists():
        existing = pd.read_csv(cp)
        if len(existing) == expected_rows and set(existing['omega']) == set(OMEGAS):
            return str(cp)

    cfg = ModelConfig(capacity=CAPACITY)
    split = make_market_splits(root_seed, cfg, rho, FIT_N, HOLD_N, CONF_N)
    legacy_confirm = sample_markets(LEGACY_CONF_N, cfg, rho, deterministic_seed(root_seed, 'confirm'))
    fit_p = {k: prepare_markets(split.fit, cfg, k, GAMMA) for k in KAPPAS}
    hold_p = {k: prepare_markets(split.holdout, cfg, k, GAMMA) for k in KAPPAS}
    conf_p = {k: prepare_markets(split.confirm, cfg, k, GAMMA) for k in KAPPAS}
    legacy_p = {k: prepare_markets(legacy_confirm, cfg, k, GAMMA) for k in KAPPAS}

    rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for eps_report in EPS_GRID:
        sla = _sla(eps_report)
        tables = {k: estimate_coefficients_omega(fit_p[k], SEARCH, sla=sla) for k in KAPPAS}
        posted_candidates, _, _ = fit_fixed_plan_candidates_omega_grid(
            split.fit, cfg, GAMMA, LAMBDA, sla, OMEGAS
        )

        for omega in OMEGAS:
            selected, holds, strict, strict_holds, selector_meta = _select_rank_classes(tables, hold_p, cfg, omega)
            posted, posted_hold = select_fixed_plan_on_holdout_omega(
                posted_candidates[omega], split.holdout, cfg, GAMMA, LAMBDA, omega
            )

            for mechanism, policy in selected.items():
                fit_out = evaluate_policy_omega(fit_p[policy.kappa], policy, LAMBDA, omega=omega, cfg=cfg)
                conf_out = evaluate_policy_omega(conf_p[policy.kappa], policy, LAMBDA, omega=omega, cfg=cfg)
                legacy_out = evaluate_policy_omega(legacy_p[policy.kappa], policy, LAMBDA, omega=omega, cfg=cfg)
                row: dict[str, Any] = {
                    'rho': float(rho), 'capacity': CAPACITY, 'lam': LAMBDA,
                    'seed': int(root_seed), 'root_seed': int(root_seed),
                    'mechanism': mechanism, 'gamma': GAMMA,
                    'eps': float(eps_report), 'eps_report': float(eps_report),
                    'eps_design': float(sla.eps_design), 'k_method': sla.k_method,
                    'omega': float(omega), 'quota_cap': cfg.quota_cap, 'mode': 'full',
                    'selector': 'near_optimal_operational_0p5pct_across_kappa',
                    'within_kappa_tolerance_fraction': WITHIN_KAPPA_TOL,
                    'outer_tolerance_fraction': OUTER_TOL,
                    'fit_hash': split.fit_hash, 'holdout_hash': split.holdout_hash,
                    'confirm_hash': split.confirm_hash,
                }
                row.update(_rank_meta(policy, tables[policy.kappa], cfg))
                row.update(_stats(fit_out, cfg, omega, 'fit'))
                row.update(_stats(holds[mechanism], cfg, omega, 'holdout'))
                row.update(_stats(conf_out, cfg, omega, 'confirmation'))
                row.update(_stats(legacy_out, cfg, omega, 'legacy_confirmation'))
                for x in ['R','L','lambda_L','O','omega_O','J','admission_count','violation_rate','violation_ucb','max_S_over_C','mean_S_over_C','mean_excess_over_C']:
                    row[x] = row[f'confirmation_{x}']
                row['objective'] = row['J']; row['revenue'] = row['R']; row['exposure'] = row['L']
                rows.append(row)

            posted_fit = evaluate_fixed_plan_omega(split.fit, cfg, GAMMA, posted, LAMBDA, omega)
            posted_conf = evaluate_fixed_plan_omega(split.confirm, cfg, GAMMA, posted, LAMBDA, omega)
            posted_legacy = evaluate_fixed_plan_omega(legacy_confirm, cfg, GAMMA, posted, LAMBDA, omega)
            prow: dict[str, Any] = {
                'rho': float(rho), 'capacity': CAPACITY, 'lam': LAMBDA,
                'seed': int(root_seed), 'root_seed': int(root_seed),
                'mechanism': 'posted_price', 'gamma': GAMMA,
                'eps': float(eps_report), 'eps_report': float(eps_report),
                'eps_design': float(sla.eps_design), 'k_method': sla.k_method,
                'omega': float(omega), 'quota_cap': cfg.quota_cap, 'mode': 'full',
                'selector': 'posted_numerical_equivalence_1e-6',
                'within_kappa_tolerance_fraction': np.nan,
                'outer_tolerance_fraction': np.nan,
                'fit_hash': split.fit_hash, 'holdout_hash': split.holdout_hash,
                'confirm_hash': split.confirm_hash,
            }
            prow.update(_posted_meta(posted, cfg))
            prow.update(_stats(posted_fit, cfg, omega, 'fit'))
            prow.update(_stats(posted_hold, cfg, omega, 'holdout'))
            prow.update(_stats(posted_conf, cfg, omega, 'confirmation'))
            prow.update(_stats(posted_legacy, cfg, omega, 'legacy_confirmation'))
            for x in ['R','L','lambda_L','O','omega_O','J','admission_count','violation_rate','violation_ucb','max_S_over_C','mean_S_over_C','mean_excess_over_C']:
                prow[x] = prow[f'confirmation_{x}']
            prow['objective'] = prow['J']; prow['revenue'] = prow['R']; prow['exposure'] = prow['L']
            rows.append(prow)

            for mechanism in ('RAAP', 'reputation_uniform'):
                sp = strict[mechanism]
                npol = selected[mechanism]
                audit_rows.append({
                    'rho': rho, 'root_seed': root_seed, 'eps_report': eps_report,
                    'eps_design': sla.eps_design, 'omega': omega, 'mechanism': mechanism,
                    'strict_kappa': sp.kappa,
                    'strict_reserve_quantile': sp.reserve_quantile,
                    'strict_quota_vector': _quota_json(sp.quota),
                    'strict_holdout_J': float(np.mean(strict_holds[mechanism]['objective'])),
                    'near_kappa': npol.kappa,
                    'near_reserve_quantile': npol.reserve_quantile,
                    'near_quota_vector': _quota_json(npol.quota),
                    'near_holdout_J': float(np.mean(holds[mechanism]['objective'])),
                    'best_holdout_J': selector_meta[mechanism]['best_holdout_J'],
                    'eligible_count': selector_meta[mechanism]['eligible_count'],
                })

    cp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(['omega','eps','mechanism']).to_csv(cp, index=False, float_format='%.17g')
    pd.DataFrame(audit_rows).to_csv(cp.with_name(cp.stem + '_selector_audit.csv'), index=False, float_format='%.17g')
    return str(cp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--only-root', type=int)
    ap.add_argument('--only-rho', type=float)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(root, rho) for root in ROOT_SEEDS for rho in RHOS]
    if args.only_root is not None:
        tasks = [x for x in tasks if x[0] == args.only_root]
    if args.only_rho is not None:
        tasks = [x for x in tasks if np.isclose(x[1], args.only_rho)]
    paths: list[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(run_group, root, rho, str(args.output_dir)): (root, rho) for root, rho in tasks}
        for fut in as_completed(future_map):
            root, rho = future_map[fut]
            try:
                p = fut.result(); paths.append(p)
                print(f'done root={root} rho={rho:+.1f}: {p}', flush=True)
            except Exception as exc:
                print(f'FAILED root={root} rho={rho:+.1f}: {exc!r}', flush=True)
                raise
    if args.only_root is not None or args.only_rho is not None:
        return
    expected = [_checkpoint(args.output_dir, root, rho) for root, rho in tasks]
    if not all(p.exists() for p in expected):
        raise RuntimeError('missing checkpoints')
    frame = pd.concat([pd.read_csv(p) for p in expected], ignore_index=True)
    frame = frame.sort_values(['omega','rho','eps','root_seed','mechanism']).reset_index(drop=True)
    if len(frame) != 640:
        raise RuntimeError(f'expected 640 rows, got {len(frame)}')
    frame.to_csv(args.output_dir.parent / 'CAMPAIGN_C_FULL_SEED_POLICY.csv', index=False, float_format='%.17g')
    audits = []
    for p in expected:
        apath = p.with_name(p.stem + '_selector_audit.csv')
        audits.append(pd.read_csv(apath))
    pd.concat(audits, ignore_index=True).sort_values(['omega','rho','eps_report','root_seed','mechanism']).to_csv(
        args.output_dir.parent / 'CAMPAIGN_C_SELECTOR_AUDIT.csv', index=False, float_format='%.17g'
    )
    print(args.output_dir.parent / 'CAMPAIGN_C_FULL_SEED_POLICY.csv', flush=True)


if __name__ == '__main__':
    main()
