from __future__ import annotations

import argparse, json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/mnt/data/step7_2c_work/raap_v8_omega_step_4_5_3_f')
sys.path.insert(0, str(ROOT / 'code' / 'src'))

from ecr_raap.baselines_omega import (
    fit_fixed_plan_candidates_omega_grid,
    select_fixed_plan_on_holdout_omega,
    evaluate_fixed_plan_omega,
)
from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import MarketSamples, exposure_per_unit
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import per_market_payment_coefficients, prepare_markets
from ecr_raap.optimize_omega import (
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits

SIGMAS = (0.0, 0.2, 0.4, 0.8)
KAPPAS = tuple(float(x) for x in np.linspace(0.0, 1.0, 31))
RHO = -0.4
C = 12.0
LAM = 6.0
OMEGA = 1.0
GAMMA = 2.0
FIT = 800
HOLD = 1800
CONF = 2400


def observed_sample(samples: MarketSamples, sigma: float, innovation: np.ndarray, cfg: ModelConfig) -> MarketSamples:
    if sigma == 0.0:
        return samples
    e = np.asarray(samples.reliability, float)
    proxy = e * np.exp(float(sigma) * innovation - 0.5 * float(sigma) ** 2)
    return replace(samples, reliability=np.clip(proxy, cfg.reliability_floor, 1.0))


def sorted_realized_exposure(observed: MarketSamples, outcomes: np.ndarray, kappa: float) -> np.ndarray:
    scores = np.asarray(observed.reliability, float) ** float(kappa) * np.asarray(observed.valuation, float)
    order = np.argsort(-scores, axis=1, kind='stable')
    return np.take_along_axis(np.asarray(outcomes, float), order, axis=1)


def outcome_calibrated_table(prepared, table, sorted_outcomes):
    exposure = np.empty_like(table.exposure)
    for row, reserve in enumerate(table.reserve):
        admitted = prepared.sorted_scores >= float(reserve)
        exposure[row] = (sorted_outcomes * admitted).mean(axis=0)
    return replace(table, exposure=exposure)


def incident_outcomes(samples: MarketSamples, cfg: ModelConfig, gamma: float, seed: int) -> np.ndarray:
    probability = exposure_per_unit(samples.reliability, cfg, gamma)
    return (np.random.default_rng(seed).random(probability.shape) < probability).astype(float)


def evaluate_with_realized_outcomes_omega(prepared, sorted_outcomes: np.ndarray, policy, lam: float, omega: float, capacity: float):
    if policy.no_trade:
        z = np.zeros(prepared.markets)
        return {
            'revenue': z.copy(), 'exposure': z.copy(), 'objective': z.copy(),
            'admission_count': z.copy(), 'realized_quota': z.copy(),
            'exceedance': z.copy(), 'exceedance_indicator': z.copy(),
        }
    admitted = prepared.sorted_scores >= float(policy.reserve)
    quota = np.asarray(policy.quota, float)
    revenue = per_market_payment_coefficients(prepared, policy.reserve) @ quota
    exposure = (sorted_outcomes * admitted) @ quota
    realized = admitted @ quota
    excess = np.maximum(realized - float(capacity), 0.0)
    objective = revenue - float(lam) * exposure - float(omega) * excess
    return {
        'revenue': revenue, 'exposure': exposure, 'objective': objective,
        'admission_count': admitted.sum(axis=1).astype(float),
        'realized_quota': realized, 'exceedance': excess,
        'exceedance_indicator': (realized > float(capacity)).astype(float),
    }


def select_on_outcomes_strict(candidates, prepared, sorted_outcomes, lam: float, omega: float, capacity: float):
    scored=[]
    for policy in candidates:
        out=evaluate_with_realized_outcomes_omega(prepared[policy.kappa], sorted_outcomes[policy.kappa], policy, lam, omega, capacity)
        scored.append((policy,out,float(out['objective'].mean())))
    best=max(item[2] for item in scored)
    eligible=[item for item in scored if item[2] >= best]  # frozen strict zero tolerance
    eligible.sort(key=lambda item:(item[0].kappa,-float(item[1]['admission_count'].mean()),item[0].quota_levels,item[0].reserve_quantile))
    return eligible[0][0], eligible[0][1]


def select_proxy(tables, hold_prepared, cfg, optimize_kappa: bool, tiered: bool, label: str):
    active=KAPPAS if optimize_kappa else (0.0,)
    finalists=[]
    holdouts={}
    for k in active:
        cs=candidates_for_table_omega(tables[k],k,LAM,cfg,tiered,label,omega=OMEGA)
        top=top_candidates_omega(cs,5)
        p,out=select_on_holdout_omega(top,hold_prepared,LAM,omega=OMEGA,cfg=cfg,tolerance_fraction=0.0)
        finalists.append(p); holdouts[id(p)]=out
    selected, selected_out=select_on_holdout_omega(finalists,hold_prepared,LAM,omega=OMEGA,cfg=cfg,tolerance_fraction=0.0)
    return selected, selected_out


def select_incident(tables, hold_prepared, hold_sorted_incidents, cfg, optimize_kappa: bool, label: str):
    active=KAPPAS if optimize_kappa else (0.0,)
    finalists=[]
    for k in active:
        cs=candidates_for_table_omega(tables[k],k,LAM,cfg,True,label,omega=OMEGA)
        top=top_candidates_omega(cs,5)
        p,_=select_on_outcomes_strict(top,hold_prepared,hold_sorted_incidents,LAM,OMEGA,C)
        finalists.append(p)
    return select_on_outcomes_strict(finalists,hold_prepared,hold_sorted_incidents,LAM,OMEGA,C)[0]


def settle_latent(policy, latent: MarketSamples, observed: MarketSamples, cfg: ModelConfig):
    prepared=prepare_markets(observed,cfg,policy.kappa,GAMMA)
    scores=np.asarray(observed.reliability,float)**policy.kappa*np.asarray(observed.valuation,float)
    order=np.argsort(-scores,axis=1,kind='stable')
    latent_e=np.take_along_axis(np.asarray(latent.reliability,float),order,axis=1)
    true_exposure=exposure_per_unit(latent_e,cfg,GAMMA)
    admitted=prepared.sorted_scores>=float(policy.reserve)
    quota=np.asarray(policy.quota,float)
    revenue=per_market_payment_coefficients(prepared,policy.reserve)@quota
    exposure=(true_exposure*admitted)@quota
    load=admitted@quota
    excess=np.maximum(load-C,0.0)
    objective=revenue-LAM*exposure-OMEGA*excess
    return {
        'revenue': revenue, 'exposure': exposure, 'realized_quota': load,
        'exceedance': excess, 'objective': objective,
        'exceedance_indicator': (load>C).astype(float),
        'admission_count': admitted.sum(axis=1).astype(float),
    }


def policy_row(root_seed:int, sigma:float, information_set:str, mechanism:str, policy, out:dict):
    R=float(np.mean(out['revenue'])); L=float(np.mean(out['exposure'])); O=float(np.mean(out['exceedance'])); J=float(np.mean(out['objective']))
    indicator=np.asarray(out['exceedance_indicator'],float)
    q=np.asarray(policy.quota,float)
    return {
        'root_seed':root_seed,'rho':RHO,'capacity':C,'lambda':LAM,'omega':OMEGA,'gamma':GAMMA,
        'sigma_score':sigma,'information_set':information_set,'mechanism':mechanism,
        'fit_markets':FIT,'selection_markets':HOLD,'confirmation_markets':CONF,
        'kappa':float(policy.kappa),'reserve':float(policy.reserve),'reserve_quantile':float(policy.reserve_quantile),
        'quota_vector':json.dumps(q.tolist()),'positive_increments':int(policy.positive_upgrades),'positive_service_levels':int(policy.quota_levels),
        'confirmation_R':R,'confirmation_L':L,'confirmation_lambda_L':LAM*L,'confirmation_O':O,
        'confirmation_omega_O':OMEGA*O,'confirmation_J':J,
        'confirmation_exceedance_probability':float(indicator.mean()),
        'confirmation_normalized_excess':O/C,
        'confirmation_pointwise_ucb':float(clopper_pearson_upper(int(indicator.sum()),len(indicator),0.95)),
        'objective_identity_residual':abs(J-(R-LAM*L-OMEGA*O)),
    }


def fixed_row(root_seed:int,sigma:float,policy,out:dict):
    R=float(np.mean(out['revenue'])); L=float(np.mean(out['exposure'])); O=float(np.mean(out['exceedance'])); J=float(np.mean(out['objective']))
    indicator=np.asarray(out['exceedance_indicator'],float)
    return {
        'root_seed':root_seed,'rho':RHO,'capacity':C,'lambda':LAM,'omega':OMEGA,'gamma':GAMMA,
        'sigma_score':sigma,'information_set':'score_proxy','mechanism':'posted_price',
        'fit_markets':FIT,'selection_markets':HOLD,'confirmation_markets':CONF,
        'kappa':0.0,'reserve':float(policy.price),'reserve_quantile':float(policy.price_quantile),
        'quota_vector':json.dumps([float(policy.quota)]),'positive_increments':int(float(policy.quota)>0),'positive_service_levels':1,
        'confirmation_R':R,'confirmation_L':L,'confirmation_lambda_L':LAM*L,'confirmation_O':O,
        'confirmation_omega_O':OMEGA*O,'confirmation_J':J,
        'confirmation_exceedance_probability':float(indicator.mean()),
        'confirmation_normalized_excess':O/C,
        'confirmation_pointwise_ucb':float(clopper_pearson_upper(int(indicator.sum()),len(indicator),0.95)),
        'objective_identity_residual':abs(J-(R-LAM*L-OMEGA*O)),
    }


def run_seed(root_seed:int):
    cfg=ModelConfig(capacity=C)
    search=SearchConfig(kappa_min=0,kappa_max=1,kappa_points=31,reserve_points=31,top_reserves_per_kappa=5,near_optimal_tolerance=0.0)
    split=make_market_splits(root_seed,cfg,RHO,FIT,HOLD,CONF)
    zfit=np.random.default_rng(deterministic_seed(root_seed,'score-noise-fit')).standard_normal(split.fit.reliability.shape)
    zhold=np.random.default_rng(deterministic_seed(root_seed,'score-noise-holdout')).standard_normal(split.holdout.reliability.shape)
    zconf=np.random.default_rng(deterministic_seed(root_seed,'score-noise-confirm')).standard_normal(split.confirm.reliability.shape)
    incidents_fit=incident_outcomes(split.fit,cfg,GAMMA,deterministic_seed(root_seed,'incident-fit'))
    incidents_hold=incident_outcomes(split.holdout,cfg,GAMMA,deterministic_seed(root_seed,'incident-holdout'))
    # Posted candidates are independent of score noise; fit once per seed.
    fixed_by_omega,_,_=fit_fixed_plan_candidates_omega_grid(split.fit,cfg,GAMMA,LAM,MARGIN_ONLY,(OMEGA,))
    posted, _ = select_fixed_plan_on_holdout_omega(fixed_by_omega[OMEGA],split.holdout,cfg,GAMMA,LAM,OMEGA)
    posted_conf=evaluate_fixed_plan_omega(split.confirm,cfg,GAMMA,posted,LAM,OMEGA)

    rows=[]
    for sigma in SIGMAS:
        fit=observed_sample(split.fit,sigma,zfit,cfg); hold=observed_sample(split.holdout,sigma,zhold,cfg); conf=observed_sample(split.confirm,sigma,zconf,cfg)
        fit_p={k:prepare_markets(fit,cfg,k,GAMMA) for k in KAPPAS}
        hold_p={k:prepare_markets(hold,cfg,k,GAMMA) for k in KAPPAS}
        tables={k:estimate_coefficients_omega(fit_p[k],search,sla=MARGIN_ONLY) for k in KAPPAS}

        raap,_=select_proxy(tables,hold_p,cfg,True,True,'RAAP')
        rank,_=select_proxy(tables,hold_p,cfg,False,True,'rank_allowance')
        repu,_=select_proxy(tables,hold_p,cfg,True,False,'reputation_uniform')

        fit_inc={k:sorted_realized_exposure(fit,incidents_fit,k) for k in KAPPAS}
        hold_inc={k:sorted_realized_exposure(hold,incidents_hold,k) for k in KAPPAS}
        cal_tables={k:outcome_calibrated_table(fit_p[k],tables[k],fit_inc[k]) for k in KAPPAS}
        iraap=select_incident(cal_tables,hold_p,hold_inc,cfg,True,'RAAP_outcome_calibrated')
        irank=select_incident(cal_tables,hold_p,hold_inc,cfg,False,'rank_allowance_outcome_calibrated')

        for info,name,p in [
            ('score_proxy','RAAP',raap),('score_proxy','rank_allowance',rank),('score_proxy','reputation_uniform',repu),
            ('incident_informed','RAAP',iraap),('incident_informed','rank_allowance',irank),
        ]:
            rows.append(policy_row(root_seed,sigma,info,name,p,settle_latent(p,split.confirm,conf,cfg)))
        rows.append(fixed_row(root_seed,sigma,posted,posted_conf))
        print(f'root={root_seed} sigma={sigma:.1f} k_proxy={raap.kappa:.3f} k_inc={iraap.kappa:.3f}',flush=True)
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root-seed',type=int,required=True); ap.add_argument('--output-dir',type=Path,required=True)
    a=ap.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    d=run_seed(a.root_seed); p=a.output_dir/f'step6_1_omega1_seed_{a.root_seed}.csv'; d.to_csv(p,index=False); print(p)

if __name__=='__main__': main()
