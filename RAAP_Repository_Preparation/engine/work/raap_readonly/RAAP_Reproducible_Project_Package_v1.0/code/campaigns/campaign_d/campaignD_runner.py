from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

SRC = Path('/mnt/data/campaignB2_source/raap_v8_omega_step_4_5_3_f')
V7 = Path('/mnt/data/v7_source')
CAMPAIGN_A = Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_A_ASSET_BUILD')
sys.path.insert(0, str(SRC / 'code' / 'src'))

from ecr_raap.baselines_omega import (
    evaluate_fixed_plan_omega,
    fit_fixed_plan_candidates_omega_grid,
    select_fixed_plan_on_holdout_omega,
)
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import (
    OmegaPolicy,
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits

ROOTS10 = tuple(range(2026071201, 2026071211))
ROOTS20 = tuple(range(2026071201, 2026071221))
RHOS = (-0.4, 0.0, 0.4)
OMEGAS = (0.0, 1.0)
LAM = 6.0
GAMMA = 2.0
FIT_N, HOLD_N, CONF_N = 800, 1800, 2400
K31 = tuple(float(x) for x in np.linspace(0.0, 1.0, 31))
K61 = tuple(float(x) for x in np.linspace(0.0, 1.0, 61))
KEXT = tuple(list(K31) + [float(x) for x in np.arange(1.05, 3.0 + 1e-9, 0.05)])
SEARCH31 = SearchConfig(kappa_min=0.0, kappa_max=1.0, kappa_points=31, reserve_points=31, top_reserves_per_kappa=5, near_optimal_tolerance=0.0)
SEARCH61 = SearchConfig(kappa_min=0.0, kappa_max=1.0, kappa_points=61, reserve_points=31, top_reserves_per_kappa=5, near_optimal_tolerance=0.0)
SEARCHEXT = SearchConfig(kappa_min=0.0, kappa_max=3.0, kappa_points=len(KEXT), reserve_points=31, top_reserves_per_kappa=5, near_optimal_tolerance=0.0)


def t_interval(values: Iterable[float], confidence: float = 0.95) -> tuple[float, float, float]:
    x = np.asarray(list(values), dtype=float)
    mean = float(np.mean(x))
    if x.size <= 1 or np.allclose(x, x[0]):
        return mean, mean, mean
    se = float(np.std(x, ddof=1) / np.sqrt(x.size))
    crit = float(student_t.ppf((1 + confidence) / 2, x.size - 1))
    return mean, mean - crit * se, mean + crit * se


def quota_json(policy) -> str:
    return json.dumps(np.asarray(policy.quota, dtype=float).tolist(), separators=(',', ':'))


def policy_record(policy, holdout, confirm, cfg, lam, omega) -> dict:
    q = np.asarray(policy.quota, dtype=float)
    R = np.asarray(confirm['revenue'], dtype=float)
    L = np.asarray(confirm['exposure'], dtype=float)
    O = np.asarray(confirm['exceedance'], dtype=float)
    J = np.asarray(confirm['objective'], dtype=float)
    S = np.asarray(confirm['realized_quota'], dtype=float)
    return {
        'kappa': float(policy.kappa),
        'reserve': float(policy.reserve),
        'reserve_quantile': float(policy.reserve_quantile),
        'quota_vector': quota_json(policy),
        'quota_levels': int(policy.quota_levels),
        'positive_increments': int(policy.positive_upgrades),
        'holdout_J': float(np.mean(holdout['objective'])),
        'holdout_admission': float(np.mean(holdout['admission_count'])),
        'confirmation_R': float(np.mean(R)),
        'confirmation_L': float(np.mean(L)),
        'confirmation_O': float(np.mean(O)),
        'confirmation_omega_O': float(omega * np.mean(O)),
        'confirmation_J': float(np.mean(J)),
        'confirmation_admission': float(np.mean(confirm['admission_count'])),
        'confirmation_exceedance_probability': float(np.mean(S > cfg.capacity)),
        'confirmation_identity_residual': float(np.max(np.abs(J - (R - lam * L - omega * O)))),
    }


def select_from_scored(scored, tolerance_fraction: float):
    best = max(x[2] for x in scored)
    scale = max(1.0, abs(best))
    eligible = [x for x in scored if x[2] >= best - tolerance_fraction * scale]
    eligible.sort(key=lambda x: (
        x[0].kappa,
        -x[3],
        x[0].quota_levels,
        x[0].reserve_quantile,
    ))
    return eligible[0]


def _d1_task(task):
    seed, rho = int(task[0]), float(task[1])
    cfg_base = ModelConfig(capacity=12.0)
    split = make_market_splits(seed, cfg_base, rho, FIT_N, HOLD_N, CONF_N)
    fitp = {k: prepare_markets(split.fit, cfg_base, k, GAMMA) for k in K31}
    holdp = {k: prepare_markets(split.holdout, cfg_base, k, GAMMA) for k in K31}
    confp = {k: prepare_markets(split.confirm, cfg_base, k, GAMMA) for k in K31}
    tables = {k: estimate_coefficients_omega(fitp[k], SEARCH31, sla=MARGIN_ONLY) for k in K31}
    rows = []
    for cap in (8.0, 12.0):
        cfg = ModelConfig(capacity=cap)
        for omega in OMEGAS:
            all_scored = []
            for k in K31:
                candidates = top_candidates_omega(
                    candidates_for_table_omega(tables[k], k, LAM, cfg, True, 'RAAP', omega=omega),
                    5,
                )
                for p in candidates:
                    h = evaluate_policy_omega(holdp[k], p, LAM, omega=omega, cfg=cfg)
                    all_scored.append((p, h, float(np.mean(h['objective'])), float(np.mean(h['admission_count']))))
            p, h, _, _ = select_from_scored(all_scored, 0.005)
            c = evaluate_policy_omega(confp[p.kappa], p, LAM, omega=omega, cfg=cfg)
            rec = {'audit': 'D1_near_optimal_selector', 'rho': rho, 'capacity': cap, 'lam': LAM, 'gamma': GAMMA, 'omega': omega, 'seed': seed, 'root_seed': seed, 'selector_tolerance_fraction': 0.005}
            rec.update(policy_record(p, h, c, cfg, LAM, omega))
            rows.append(rec)
    return rows


def run_d1(out: Path, workers: int):
    tasks = [(s, r) for s in ROOTS10 for r in RHOS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_d1_task, t): t for t in tasks}
        for f in as_completed(futs):
            t = futs[f]
            rows.extend(f.result())
            print(f'D1 done seed={t[0]} rho={t[1]:+.1f}', flush=True)
    seed = pd.DataFrame(rows).sort_values(['omega', 'rho', 'capacity', 'root_seed'])
    seed.to_csv(out / 'CAMPAIGN_D1_NEAR_OPTIMAL_OMEGA_SEED_LEVEL.csv', index=False, float_format='%.17g')
    summary = []
    for (omega, rho, cap), g in seed.groupby(['omega', 'rho', 'capacity'], sort=True):
        summary.append({
            'omega': omega, 'rho': rho, 'capacity': cap, 'runs': g.root_seed.nunique(),
            'median_kappa': float(g.kappa.median()),
            'mean_kappa': float(g.kappa.mean()),
            'zero_weight_frequency': float(np.mean(np.isclose(g.kappa, 0.0))),
            'differentiated_allowance_frequency': float(np.mean(g.quota_levels > 1)),
            'median_levels': float(g.quota_levels.median()),
            'max_identity_residual': float(g.confirmation_identity_residual.max()),
        })
    summary = pd.DataFrame(summary).sort_values(['omega', 'rho', 'capacity'])
    summary.to_csv(out / 'CAMPAIGN_D1_NEAR_OPTIMAL_OMEGA_SUMMARY.csv', index=False, float_format='%.17g')
    old = pd.read_csv(SRC / 'data' / 'selection_stability_summary.csv')
    new0 = summary[np.isclose(summary.omega, 0.0)].copy()
    merged = old.merge(new0, on=['rho', 'capacity'], suffixes=('_legacy', '_reconstructed'), validate='one_to_one')
    checks = []
    for _, row in merged.iterrows():
        checks.append({
            'rho': row.rho, 'capacity': row.capacity,
            'legacy_median_kappa': row.median_kappa_legacy,
            'reconstructed_median_kappa': row.median_kappa_reconstructed,
            'legacy_zero_weight_frequency': row.zero_weight_frequency_legacy,
            'reconstructed_zero_weight_frequency': row.zero_weight_frequency_reconstructed,
            'legacy_differentiated_allowance_frequency': row.differentiated_allowance_frequency_legacy,
            'reconstructed_differentiated_allowance_frequency': row.differentiated_allowance_frequency_reconstructed,
            'legacy_median_levels': row.median_levels_legacy,
            'reconstructed_median_levels': row.median_levels_reconstructed,
            'median_kappa_abs_diff': abs(row.median_kappa_legacy - row.median_kappa_reconstructed),
            'other_fields_exact': bool(
                row.runs_legacy == row.runs_reconstructed
                and np.isclose(row.zero_weight_frequency_legacy, row.zero_weight_frequency_reconstructed)
                and np.isclose(row.differentiated_allowance_frequency_legacy, row.differentiated_allowance_frequency_reconstructed)
                and np.isclose(row.median_levels_legacy, row.median_levels_reconstructed)
            ),
        })
    audit = pd.DataFrame(checks)
    audit.to_csv(out / 'CAMPAIGN_D1_OMEGA0_SUMMARY_IDENTITY_AUDIT.csv', index=False)
    return seed, summary, audit


def _select_strict_for_kappa(table, hold_prepared, cfg, kappa, lam, omega, label='RAAP'):
    candidates = top_candidates_omega(
        candidates_for_table_omega(table, kappa, lam, cfg, True, label, omega=omega), 5
    )
    return select_on_holdout_omega(candidates, {kappa: hold_prepared}, lam, omega=omega, cfg=cfg, tolerance_fraction=0.0)


def _d2_task(seed: int):
    rho, cap, gamma = 0.4, 12.0, 2.0
    cfg = ModelConfig(capacity=cap)
    split = make_market_splits(seed, cfg, rho, FIT_N, HOLD_N, CONF_N)
    fitp = {k: prepare_markets(split.fit, cfg, k, gamma) for k in K61}
    holdp = {k: prepare_markets(split.holdout, cfg, k, gamma) for k in K61}
    confp = {k: prepare_markets(split.confirm, cfg, k, gamma) for k in K61}
    tables = {k: estimate_coefficients_omega(fitp[k], SEARCH61, sla=MARGIN_ONLY) for k in K61}
    rows = []
    for omega in OMEGAS:
        for lam in (4.0, 6.0, 8.0, 10.0):
            finalists = []
            holdouts = {}
            for k in K61:
                p, h = _select_strict_for_kappa(tables[k], holdp[k], cfg, k, lam, omega, 'RAAP')
                finalists.append(p)
                holdouts[k] = h
            rank = finalists[0]
            rank_h = holdouts[0.0]
            rank_c = evaluate_policy_omega(confp[0.0], rank, lam, omega=omega, cfg=cfg)
            jrank = float(np.mean(rank_c['objective']))
            for grid, kappas in ((31, K61[::2]), (61, K61)):
                subset = [p for p in finalists if any(abs(p.kappa - kk) <= 1e-14 for kk in kappas)]
                scored = [(p, holdouts[p.kappa], float(np.mean(holdouts[p.kappa]['objective'])), float(np.mean(holdouts[p.kappa]['admission_count']))) for p in subset]
                raap, raap_h, _, _ = select_from_scored(scored, 0.0)
                raap_c = evaluate_policy_omega(confp[raap.kappa], raap, lam, omega=omega, cfg=cfg)
                j = float(np.mean(raap_c['objective']))
                delta = 100.0 * (j - jrank) / abs(jrank)
                rec = {
                    'audit': 'D2_alignment_boundary', 'rho': rho, 'capacity': cap, 'lam': lam, 'gamma': gamma,
                    'omega': omega, 'seed': seed, 'root_seed': seed, 'kappa_grid_points': grid,
                    'fit_markets': FIT_N, 'holdout_markets': HOLD_N, 'confirmation_markets': CONF_N,
                    'kappa_RAAP': float(raap.kappa), 'reserve_q_RAAP': float(raap.reserve_quantile),
                    'quota_RAAP': quota_json(raap), 'levels_RAAP': int(raap.quota_levels), 'increments_RAAP': int(raap.positive_upgrades),
                    'J_RAAP': j, 'R_RAAP': float(np.mean(raap_c['revenue'])), 'L_RAAP': float(np.mean(raap_c['exposure'])),
                    'O_RAAP': float(np.mean(raap_c['exceedance'])), 'omega_O_RAAP': float(omega * np.mean(raap_c['exceedance'])),
                    'J_RANK': jrank, 'R_RANK': float(np.mean(rank_c['revenue'])), 'L_RANK': float(np.mean(rank_c['exposure'])),
                    'O_RANK': float(np.mean(rank_c['exceedance'])), 'omega_O_RANK': float(omega * np.mean(rank_c['exceedance'])),
                    'delta_rep': delta,
                    'objective_identity_residual': float(max(
                        np.max(np.abs(np.asarray(raap_c['objective']) - (np.asarray(raap_c['revenue']) - lam*np.asarray(raap_c['exposure']) - omega*np.asarray(raap_c['exceedance'])))),
                        np.max(np.abs(np.asarray(rank_c['objective']) - (np.asarray(rank_c['revenue']) - lam*np.asarray(rank_c['exposure']) - omega*np.asarray(rank_c['exceedance'])))),
                    )),
                }
                rows.append(rec)
    return rows


def run_d2(out: Path, workers: int):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_d2_task, s): s for s in ROOTS20}
        for f in as_completed(futs):
            s = futs[f]
            rows.extend(f.result())
            print(f'D2 done seed={s}', flush=True)
    seed = pd.DataFrame(rows).sort_values(['omega', 'lam', 'kappa_grid_points', 'root_seed'])
    seed.to_csv(out / 'CAMPAIGN_D2_ALIGNMENT_BOUNDARY_OMEGA_SEED_LEVEL.csv', index=False, float_format='%.17g')
    old = pd.read_csv(SRC / 'data' / 'alignment_boundary_validation.csv')
    new0 = seed[np.isclose(seed.omega, 0.0)].copy()
    key = ['rho', 'capacity', 'lam', 'gamma', 'seed', 'kappa_grid_points']
    m = old.merge(new0, on=key, how='outer', suffixes=('_legacy', '_new'), indicator=True, validate='one_to_one')
    fields = ['fit_markets', 'holdout_markets', 'confirmation_markets', 'kappa_RAAP', 'reserve_q_RAAP', 'J_RAAP', 'J_RANK', 'delta_rep']
    rec = []
    for field in fields:
        a = pd.to_numeric(m[field + '_legacy'], errors='coerce')
        b = pd.to_numeric(m[field + '_new'], errors='coerce')
        rec.append({'field': field, 'max_abs_diff': float((a-b).abs().max(skipna=True) or 0), 'nan_mismatch': int((a.isna() ^ b.isna()).sum())})
    audit = pd.DataFrame(rec)
    audit.to_csv(out / 'CAMPAIGN_D2_OMEGA0_IDENTITY_AUDIT.csv', index=False)
    summary = []
    d1 = seed[np.isclose(seed.omega, 1.0)]
    for lam, g61 in d1[d1.kappa_grid_points == 61].groupby('lam', sort=True):
        g31 = d1[(d1.lam == lam) & (d1.kappa_grid_points == 31)].set_index('root_seed')
        g61i = g61.set_index('root_seed')
        mean, low, high = t_interval(g61.delta_rep)
        summary.append({
            'omega': 1.0, 'lambda': lam, 'kappa_mean': float(g61.kappa_RAAP.mean()),
            'delta_rep_mean_pct': mean, 'delta_rep_ci_low_pct': low, 'delta_rep_ci_high_pct': high,
            'positive_kappa_runs': int(np.sum(g61.kappa_RAAP > 0)),
            'positive_delta_rep_runs': int(np.sum(g61.delta_rep > 0)),
            'max_grid_change_pp': float((g61i.delta_rep - g31.delta_rep).abs().max()),
            'max_identity_residual': float(g61.objective_identity_residual.max()),
        })
    summary = pd.DataFrame(summary).sort_values('lambda')
    summary.to_csv(out / 'CAMPAIGN_D2_ALIGNMENT_BOUNDARY_OMEGA1_SUMMARY.csv', index=False, float_format='%.17g')
    return seed, summary, audit, m


def _d3_task(task):
    seed, rho = int(task[0]), float(task[1])
    cap, lam, gamma = 12.0, 6.0, 2.0
    cfg = ModelConfig(capacity=cap)
    split = make_market_splits(seed, cfg, rho, FIT_N, HOLD_N, CONF_N)
    fitp = {k: prepare_markets(split.fit, cfg, k, gamma) for k in KEXT}
    holdp = {k: prepare_markets(split.holdout, cfg, k, gamma) for k in KEXT}
    confp = {k: prepare_markets(split.confirm, cfg, k, gamma) for k in KEXT}
    tables = {k: estimate_coefficients_omega(fitp[k], SEARCHEXT, sla=MARGIN_ONLY) for k in KEXT}
    posted_candidates, _, _ = fit_fixed_plan_candidates_omega_grid(split.fit, cfg, gamma, lam, MARGIN_ONLY, OMEGAS)
    summaries = []
    profiles = []
    for omega in OMEGAS:
        finalists = []
        holdouts = {}
        for k in KEXT:
            p, h = _select_strict_for_kappa(tables[k], holdp[k], cfg, k, lam, omega, 'RAAP')
            finalists.append(p); holdouts[k] = h
            c = evaluate_policy_omega(confp[k], p, lam, omega=omega, cfg=cfg)
            profiles.append({
                'rho': rho, 'capacity': cap, 'lam': lam, 'gamma': gamma, 'omega': omega,
                'seed': seed, 'root_seed': seed, 'kappa': k,
                'holdout_J': float(np.mean(h['objective'])), 'confirmation_J': float(np.mean(c['objective'])),
                'confirmation_R': float(np.mean(c['revenue'])), 'confirmation_L': float(np.mean(c['exposure'])),
                'confirmation_O': float(np.mean(c['exceedance'])), 'reserve_quantile': float(p.reserve_quantile),
                'quota_levels': int(p.quota_levels), 'positive_increments': int(p.positive_upgrades),
                'objective_identity_residual': float(np.max(np.abs(np.asarray(c['objective']) - (np.asarray(c['revenue']) - lam*np.asarray(c['exposure']) - omega*np.asarray(c['exceedance']))))),
            })
        baseline = [p for p in finalists if p.kappa <= 1.0 + 1e-12]
        bscored = [(p, holdouts[p.kappa], float(np.mean(holdouts[p.kappa]['objective'])), float(np.mean(holdouts[p.kappa]['admission_count']))) for p in baseline]
        escored = [(p, holdouts[p.kappa], float(np.mean(holdouts[p.kappa]['objective'])), float(np.mean(holdouts[p.kappa]['admission_count']))) for p in finalists]
        bp, bh, bhold, _ = select_from_scored(bscored, 0.0)
        ep, eh, ehold, _ = select_from_scored(escored, 0.0)
        bc = evaluate_policy_omega(confp[bp.kappa], bp, lam, omega=omega, cfg=cfg)
        ec = evaluate_policy_omega(confp[ep.kappa], ep, lam, omega=omega, cfg=cfg)
        pp, ph = select_fixed_plan_on_holdout_omega(posted_candidates[omega], split.holdout, cfg, gamma, lam, omega)
        pc = evaluate_fixed_plan_omega(split.confirm, cfg, gamma, pp, lam, omega)
        jb, je, jp = float(np.mean(bc['objective'])), float(np.mean(ec['objective'])), float(np.mean(pc['objective']))
        gain = je - jb; headline = jb - jp
        summaries.append({
            'rho': rho, 'capacity': cap, 'lam': lam, 'gamma': gamma, 'omega': omega, 'seed': seed, 'root_seed': seed,
            'fit_markets': FIT_N, 'holdout_markets': HOLD_N, 'confirmation_markets': CONF_N,
            'kappa_upper': 3.0, 'kappa_baseline': float(bp.kappa), 'kappa_extended': float(ep.kappa),
            'extended_above_one': bool(ep.kappa > 1.0 + 1e-12), 'extended_at_upper': bool(abs(ep.kappa - 3.0) < 1e-12),
            'reserve_q_baseline': float(bp.reserve_quantile), 'reserve_q_extended': float(ep.reserve_quantile),
            'levels_baseline': int(bp.quota_levels), 'levels_extended': int(ep.quota_levels),
            'increments_baseline': int(bp.positive_upgrades), 'increments_extended': int(ep.positive_upgrades),
            'quota_baseline': quota_json(bp), 'quota_extended': quota_json(ep),
            'holdout_J_baseline': float(bhold), 'holdout_J_extended': float(ehold),
            'J_baseline': jb, 'J_extended': je, 'J_posted': jp,
            'R_baseline': float(np.mean(bc['revenue'])), 'L_baseline': float(np.mean(bc['exposure'])), 'O_baseline': float(np.mean(bc['exceedance'])),
            'R_extended': float(np.mean(ec['revenue'])), 'L_extended': float(np.mean(ec['exposure'])), 'O_extended': float(np.mean(ec['exceedance'])),
            'gain_absolute': gain, 'g_kappa_pct': 100.0 * gain / max(abs(jb), 1e-12),
            'q_kappa': gain / headline if abs(headline) > 1e-12 else np.nan,
            'objective_identity_residual': float(max(
                np.max(np.abs(np.asarray(bc['objective']) - (np.asarray(bc['revenue']) - lam*np.asarray(bc['exposure']) - omega*np.asarray(bc['exceedance'])))),
                np.max(np.abs(np.asarray(ec['objective']) - (np.asarray(ec['revenue']) - lam*np.asarray(ec['exposure']) - omega*np.asarray(ec['exceedance'])))),
            )),
        })
    return summaries, profiles


def run_d3(out: Path, workers: int):
    tasks = [(s, r) for s in ROOTS10 for r in RHOS]
    summaries, profiles = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_d3_task, t): t for t in tasks}
        for f in as_completed(futs):
            t = futs[f]
            s, p = f.result(); summaries.extend(s); profiles.extend(p)
            print(f'D3 done seed={t[0]} rho={t[1]:+.1f}', flush=True)
    summary_seed = pd.DataFrame(summaries).sort_values(['omega', 'rho', 'root_seed'])
    profile = pd.DataFrame(profiles).sort_values(['omega', 'rho', 'root_seed', 'kappa'])
    summary_seed.to_csv(out / 'CAMPAIGN_D3_EXTENDED_KAPPA_OMEGA_SEED_LEVEL.csv', index=False, float_format='%.17g')
    profile.to_csv(out / 'CAMPAIGN_D3_EXTENDED_KAPPA_OMEGA_PROFILES.csv', index=False, float_format='%.17g')
    old_s = pd.read_csv(SRC / 'data' / 'kappa_extension_summary.csv')
    old_p = pd.read_csv(SRC / 'data' / 'kappa_extension_profiles.csv')
    new0s = summary_seed[np.isclose(summary_seed.omega, 0.0)].copy()
    new0p = profile[np.isclose(profile.omega, 0.0)].copy()
    ks = ['rho', 'capacity', 'lam', 'gamma', 'seed']
    ms = old_s.merge(new0s, on=ks, how='outer', suffixes=('_legacy', '_new'), indicator=True, validate='one_to_one')
    fields_s = ['fit_markets','holdout_markets','confirmation_markets','kappa_upper','kappa_baseline','kappa_extended','extended_above_one','extended_at_upper','reserve_q_baseline','reserve_q_extended','levels_baseline','levels_extended','holdout_J_baseline','holdout_J_extended','J_baseline','J_extended','J_posted','gain_absolute','g_kappa_pct','q_kappa']
    recs=[]
    for field in fields_s:
        a=ms[field+'_legacy']; b=ms[field+'_new']
        if a.dtype==bool or b.dtype==bool:
            gap=float(np.max(a.astype(int)!=b.astype(int)))
        else:
            gap=float((pd.to_numeric(a,errors='coerce')-pd.to_numeric(b,errors='coerce')).abs().max(skipna=True) or 0)
        recs.append({'dataset':'summary','field':field,'max_abs_diff':gap,'nan_mismatch':int((a.isna()^b.isna()).sum())})
    kp=['rho','capacity','lam','gamma','seed','kappa']
    mp=old_p.merge(new0p,on=kp,how='outer',suffixes=('_legacy','_new'),indicator=True,validate='one_to_one')
    for field in ['holdout_J','confirmation_J','reserve_quantile','quota_levels']:
        a=pd.to_numeric(mp[field+'_legacy'],errors='coerce'); b=pd.to_numeric(mp[field+'_new'],errors='coerce')
        recs.append({'dataset':'profile','field':field,'max_abs_diff':float((a-b).abs().max(skipna=True) or 0),'nan_mismatch':int((a.isna()^b.isna()).sum())})
    audit=pd.DataFrame(recs); audit.to_csv(out/'CAMPAIGN_D3_OMEGA0_IDENTITY_AUDIT.csv',index=False)
    final=[]
    d1=summary_seed[np.isclose(summary_seed.omega,1.0)]
    names={-0.4:'Conflict',0.0:'Independence',0.4:'Alignment'}
    for rho,g in d1.groupby('rho',sort=True):
        gm,gl,gh=t_interval(g.g_kappa_pct); qm,ql,qh=t_interval(100*g.q_kappa)
        final.append({'scenario':names[float(rho)],'rho':rho,'baseline_kappa_mean':float(g.kappa_baseline.mean()),'extended_kappa_mean':float(g.kappa_extended.mean()),'extended_above_one_runs':int(g.extended_above_one.sum()),'extended_at_upper_runs':int(g.extended_at_upper.sum()),'gain_over_raap_mean_pct':gm,'gain_over_raap_ci_low_pct':gl,'gain_over_raap_ci_high_pct':gh,'gain_as_headline_share_mean_pct':qm,'gain_as_headline_share_ci_low_pct':ql,'gain_as_headline_share_ci_high_pct':qh,'reserve_change_runs':int(np.sum(~np.isclose(g.reserve_q_baseline,g.reserve_q_extended))),'levels_change_runs':int(np.sum(g.levels_baseline!=g.levels_extended)),'max_identity_residual':float(g.objective_identity_residual.max())})
    final=pd.DataFrame(final)
    final.to_csv(out/'CAMPAIGN_D3_EXTENDED_KAPPA_OMEGA1_SUMMARY.csv',index=False,float_format='%.17g')
    # Campaign A cross parity for baseline and posted.
    ca=pd.read_csv(CAMPAIGN_A/'data'/'campaign_a_full_seed_policy.csv')
    ca=ca[(np.isclose(ca.omega,1.0))&(np.isclose(ca.capacity,12))&(np.isclose(ca.lam,6))]
    pairs=[]
    for mech, jcol in [('RAAP','J_baseline'),('posted_price','J_posted')]:
        ca_m=ca[ca.mechanism==mech][['rho','root_seed','J','kappa','reserve_quantile']].copy()
        m=d1.merge(ca_m,on=['rho','root_seed'],suffixes=('_d3','_ca'))
        pairs.append({'mechanism':mech,'rows':len(m),'max_J_gap':float((m[jcol]-m.J).abs().max()),'max_kappa_gap':float((m.kappa_baseline-m.kappa).abs().max()) if mech=='RAAP' else np.nan,'max_reserve_q_gap':float((m.reserve_q_baseline-m.reserve_quantile).abs().max()) if mech=='RAAP' else np.nan})
    pd.DataFrame(pairs).to_csv(out/'CAMPAIGN_D3_CAMPAIGN_A_CROSS_PARITY.csv',index=False)
    return summary_seed, profile, final, audit


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--part',choices=['D1','D2','D3','ALL'],default='ALL'); a=ap.parse_args(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    report={}
    if a.part in ('D1','ALL'):
        d1s,d1m,d1a=run_d1(out,a.workers); report['D1']={'seed_rows':len(d1s),'summary_rows':len(d1m),'legacy_summary_mismatch_rows':int(np.sum(d1a.median_kappa_abs_diff>0.005)),'max_identity_residual':float(d1s.confirmation_identity_residual.max())}
    if a.part in ('D2','ALL'):
        d2s,d2m,d2a,d2merge=run_d2(out,a.workers); report['D2']={'seed_rows':len(d2s),'summary_rows':len(d2m),'identity_max_gap':float(d2a.max_abs_diff.max()),'identity_left_only':int((d2merge._merge=='left_only').sum()),'identity_right_only':int((d2merge._merge=='right_only').sum()),'max_identity_residual':float(d2s.objective_identity_residual.max())}
    if a.part in ('D3','ALL'):
        d3s,d3p,d3m,d3a=run_d3(out,max(1,min(a.workers,3))); report['D3']={'summary_seed_rows':len(d3s),'profile_rows':len(d3p),'table_rows':len(d3m),'identity_max_gap':float(d3a.max_abs_diff.max()),'max_identity_residual':float(d3s.objective_identity_residual.max())}
    with open(out/'CAMPAIGN_D_RUN_REPORT.json','w') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
