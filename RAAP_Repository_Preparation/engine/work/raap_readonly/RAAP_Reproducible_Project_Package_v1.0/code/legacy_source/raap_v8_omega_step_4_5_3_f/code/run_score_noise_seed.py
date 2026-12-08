"""Run one complete score-quality seed under the manuscript protocol.

Protocol:
- rho=-0.4, C=12, lambda=6, gamma=2
- 800 fit, 1800 holdout, 2400 confirmation markets
- strict objective maximization (no near-optimal selector)
- common latent markets and common Gaussian measurement innovations across
  sigma in {0, .2, .4, .8}; only the scale changes.
- observed scores drive mechanism operation; latent reliability settles exposure.
"""
from __future__ import annotations
from dataclasses import replace
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))
from ecr_raap.baseline_fixed_plan import evaluate_fixed_plan, fit_fixed_plan_candidates, select_fixed_plan_on_holdout
from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import exposure_per_unit
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import prepare_markets, per_market_payment_coefficients
from ecr_raap.optimize import evaluate_policy, select_on_holdout
from ecr_raap.optimize_sla import candidates_for_table_sla, estimate_coefficients_sla
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits

SIGMAS=(0.0,0.2,0.4,0.8)


def observed_sample(samples, sigma: float, z: np.ndarray, cfg: ModelConfig):
    if sigma == 0:
        return samples
    e=np.asarray(samples.reliability,float)
    proxy=e*np.exp(float(sigma)*z-0.5*float(sigma)**2)
    return replace(samples,reliability=np.clip(proxy,cfg.reliability_floor,1.0))


def select_rank_policy(tables, prepared_hold, cfg, kappas, lam, tiered, optimize_kappa, label):
    active=kappas if optimize_kappa else [0.0]
    finalists=[]
    for k in active:
        cs=candidates_for_table_sla(tables[k],k,lam,cfg,tiered,label)
        cs=sorted(cs,key=lambda p:(-p.fit_objective,p.reserve_quantile,p.reserve))[:5]
        p,_=select_on_holdout(cs,prepared_hold,lam,tolerance_fraction=0.0)
        finalists.append(p)
    selected,_=select_on_holdout(finalists,prepared_hold,lam,tolerance_fraction=0.0)
    return selected


def settle_rank(policy,true_samples,obs_samples,cfg,gamma,lam):
    prepared=prepare_markets(obs_samples,cfg,policy.kappa,gamma)
    score=np.asarray(obs_samples.reliability)**policy.kappa*np.asarray(obs_samples.valuation)
    order=np.argsort(-score,axis=1,kind='stable')
    true_e=np.take_along_axis(np.asarray(true_samples.reliability),order,axis=1)
    true_exposure=exposure_per_unit(true_e,cfg,gamma)
    admitted=prepared.sorted_scores>=policy.reserve
    quota=np.asarray(policy.quota,float)
    revenue=per_market_payment_coefficients(prepared,policy.reserve)@quota
    exposure=(true_exposure*admitted)@quota
    realized=admitted@quota
    return revenue-lam*exposure,revenue,exposure,realized


def run_seed(seed:int):
    rho=-0.4; capacity=12.0; lam=6.0; gamma=2.0
    cfg=ModelConfig(capacity=capacity)
    search=SearchConfig(kappa_min=0,kappa_max=1,kappa_points=31,reserve_points=31,
                        top_reserves_per_kappa=5,near_optimal_tolerance=0.0)
    kappas=[float(x) for x in np.linspace(0,1,31)]
    split=make_market_splits(seed,cfg,rho,800,1800,2400)
    # Common innovations across sigma, independently tagged across splits.
    zfit=np.random.default_rng(deterministic_seed(seed,'score-noise-fit')).standard_normal(split.fit.reliability.shape)
    zhold=np.random.default_rng(deterministic_seed(seed,'score-noise-holdout')).standard_normal(split.holdout.reliability.shape)
    zconf=np.random.default_rng(deterministic_seed(seed,'score-noise-confirm')).standard_normal(split.confirm.reliability.shape)
    rows=[]
    for sigma in SIGMAS:
        fit=observed_sample(split.fit,sigma,zfit,cfg)
        hold=observed_sample(split.holdout,sigma,zhold,cfg)
        conf=observed_sample(split.confirm,sigma,zconf,cfg)
        fit_p={k:prepare_markets(fit,cfg,k,gamma) for k in kappas}
        hold_p={k:prepare_markets(hold,cfg,k,gamma) for k in kappas}
        tables={k:estimate_coefficients_sla(fit_p[k],search,sla=MARGIN_ONLY) for k in kappas}
        raap=select_rank_policy(tables,hold_p,cfg,kappas,lam,True,True,'RAAP')
        rank=select_rank_policy(tables,hold_p,cfg,kappas,lam,True,False,'rank_allowance')
        repu=select_rank_policy(tables,hold_p,cfg,kappas,lam,False,True,'reputation_uniform')
        out={}
        for name,p in [('RAAP',raap),('RANK',rank),('REP_UNIFORM',repu)]:
            J,R,L,S=settle_rank(p,split.confirm,conf,cfg,gamma,lam)
            out[name]=(float(J.mean()),float(R.mean()),float(L.mean()),float(np.mean(S>capacity)),
                       float(clopper_pearson_upper(int(np.sum(S>capacity)),len(S),0.95)))
        fixed,_,_=fit_fixed_plan_candidates(fit,cfg,gamma,lam,MARGIN_ONLY)
        posted,_=select_fixed_plan_on_holdout(fixed,hold,cfg,gamma,lam)
        # Posted-price operation does not use the public score; exposure is settled on latent reliability.
        po=evaluate_fixed_plan(split.confirm,cfg,gamma,posted,lam)
        pS=np.asarray(po['realized_quota'],float)
        row={'rho':rho,'capacity':capacity,'lam':lam,'gamma':gamma,'sigma':sigma,'seed':seed,
             'fit_markets':800,'holdout_markets':1800,'confirmation_markets':2400,
             'kappa_RAAP':raap.kappa,'reserve_q_RAAP':raap.reserve_quantile,
             'kappa_REP_UNIFORM':repu.kappa,'reserve_q_RANK':rank.reserve_quantile,
             'J_RAAP':out['RAAP'][0],'R_RAAP':out['RAAP'][1],'L_RAAP':out['RAAP'][2],
             'J_RANK':out['RANK'][0],'J_REP_UNIFORM':out['REP_UNIFORM'][0],
             'J_POSTED':float(np.mean(po['objective'])),
             'violation_RAAP':out['RAAP'][3],'violation_ucb_RAAP':out['RAAP'][4],
             'violation_RANK':out['RANK'][3],'violation_REP_UNIFORM':out['REP_UNIFORM'][3],
             'violation_POSTED':float(np.mean(pS>capacity))}
        rows.append(row)
        print(f'seed={seed} sigma={sigma:.1f} kappa={raap.kappa:.3f} J={row["J_RAAP"]:.4f}',flush=True)
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--output-dir',type=Path,default=ROOT/'data'/'score_noise_runs')
    a=ap.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    d=run_seed(a.seed)
    path=a.output_dir/f'score_noise_seed_{a.seed}.csv'; d.to_csv(path,index=False)
    print(path,flush=True)
if __name__=='__main__': main()
