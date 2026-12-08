"""Targeted high-alignment boundary validation for one root seed.

Runs rho=.4, C=12, lambda in {4,6,8,10}, gamma=2 under the strict selector,
2400 confirmation markets, and a 61-point kappa grid. The nested 31-point
subgrid is evaluated from the same coefficient tables to isolate grid effects.
Only RAAP and the kappa=0 rank-allowance restriction are needed for delta_rep.
"""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'/'src'))
from ecr_raap.config import ModelConfig,SearchConfig
from ecr_raap.splits import make_market_splits
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_sla import estimate_coefficients_sla,candidates_for_table_sla
from ecr_raap.optimize import select_on_holdout,evaluate_policy
from ecr_raap.sla_admission import MARGIN_ONLY

LAMBDAS=(4.0,6.0,8.0,10.0)

def select(tables,hold_p,cfg,kappas,lam,optimize,label):
    active=kappas if optimize else [0.0]; finalists=[]
    for k in active:
        cs=candidates_for_table_sla(tables[k],k,lam,cfg,True,label)
        cs=sorted(cs,key=lambda p:(-p.fit_objective,p.reserve_quantile,p.reserve))[:5]
        p,_=select_on_holdout(cs,hold_p,lam,tolerance_fraction=0.0); finalists.append(p)
    p,_=select_on_holdout(finalists,hold_p,lam,tolerance_fraction=0.0); return p

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--output-dir',type=Path,default=ROOT/'data'/'alignment_boundary_runs')
    a=ap.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    cfg=ModelConfig(capacity=12.0); rho=.4; gamma=2.0
    search=SearchConfig(kappa_min=0,kappa_max=1,kappa_points=61,reserve_points=31,top_reserves_per_kappa=5,near_optimal_tolerance=0.0)
    k61=[float(x) for x in np.linspace(0,1,61)]; k31=k61[::2]
    split=make_market_splits(a.seed,cfg,rho,800,1800,2400)
    fit_p={k:prepare_markets(split.fit,cfg,k,gamma) for k in k61}; hold_p={k:prepare_markets(split.holdout,cfg,k,gamma) for k in k61}
    tables={k:estimate_coefficients_sla(fit_p[k],search,sla=MARGIN_ONLY) for k in k61}
    rows=[]
    for lam in LAMBDAS:
        rank=select(tables,hold_p,cfg,k61,lam,False,'rank_allowance')
        rank_out=evaluate_policy(prepare_markets(split.confirm,cfg,0.0,gamma),rank,lam)
        Jrank=float(rank_out['objective'].mean())
        for grid,kappas in [(31,k31),(61,k61)]:
            raap=select(tables,hold_p,cfg,kappas,lam,True,'RAAP')
            out=evaluate_policy(prepare_markets(split.confirm,cfg,raap.kappa,gamma),raap,lam)
            J=float(out['objective'].mean()); delta=100*(J-Jrank)/abs(Jrank)
            rows.append({'rho':rho,'capacity':12.0,'lam':lam,'gamma':gamma,'seed':a.seed,
                         'kappa_grid_points':grid,'fit_markets':800,'holdout_markets':1800,'confirmation_markets':2400,
                         'kappa_RAAP':raap.kappa,'reserve_q_RAAP':raap.reserve_quantile,
                         'J_RAAP':J,'J_RANK':Jrank,'delta_rep':delta})
            print(f'seed={a.seed} lambda={lam:g} grid={grid} kappa={raap.kappa:.4f} delta={delta:.4f}',flush=True)
    p=a.output_dir/f'alignment_boundary_seed_{a.seed}.csv'; pd.DataFrame(rows).to_csv(p,index=False); print(p,flush=True)
if __name__=='__main__': main()
