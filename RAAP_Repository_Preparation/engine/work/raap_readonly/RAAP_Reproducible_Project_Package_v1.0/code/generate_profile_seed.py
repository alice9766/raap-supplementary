from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'/'src'))
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.splits import make_market_splits
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_sla import estimate_coefficients_sla, candidates_for_table_sla
from ecr_raap.optimize import select_on_holdout, evaluate_policy
from ecr_raap.sla_admission import MARGIN_ONLY

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--output',type=Path,default=ROOT/'data'); ap.add_argument('--capacity',type=float,default=12.0); ap.add_argument('--lambda-value',type=float,default=6.0); ap.add_argument('--gamma',type=float,default=2.0); a=ap.parse_args()
 search=SearchConfig(kappa_min=0.0,kappa_max=1.0,kappa_points=31,reserve_points=31,top_reserves_per_kappa=5,near_optimal_tolerance=0.0)
 kappas=[float(x) for x in np.linspace(0,1,31)]; rk=[]; rr=[]; rq=[]
 for rho in (-0.4,0.0,0.4):
  cfg=ModelConfig(capacity=a.capacity); split=make_market_splits(a.seed,cfg,rho,800,1800,2400)
  fit_p={k:prepare_markets(split.fit,cfg,k,a.gamma) for k in kappas}; hold_p={k:prepare_markets(split.holdout,cfg,k,a.gamma) for k in kappas}
  tables={k:estimate_coefficients_sla(fit_p[k],search,sla=MARGIN_ONLY) for k in kappas}; best={}
  for k in kappas:
   cand=candidates_for_table_sla(tables[k],k,a.lambda_value,cfg,True,'RAAP'); cand=sorted(cand,key=lambda p:(-p.fit_objective,p.reserve_quantile))[:5]
   best[k],_=select_on_holdout(cand,hold_p,a.lambda_value,tolerance_fraction=0.0)
   j=float(evaluate_policy(hold_p[k],best[k],a.lambda_value)['objective'].mean()); rk.append({'rho':rho,'seed':a.seed,'kappa':k,'J':j})
  selected,_=select_on_holdout(list(best.values()),hold_p,a.lambda_value,tolerance_fraction=0.0)
  cand=candidates_for_table_sla(tables[selected.kappa],selected.kappa,a.lambda_value,cfg,True,'RAAP')
  for p in cand:
   j=float(evaluate_policy(hold_p[selected.kappa],p,a.lambda_value)['objective'].mean()); rr.append({'rho':rho,'seed':a.seed,'reserve_quantile':p.reserve_quantile,'J':j})
  for rank,quota in enumerate(selected.quota,1): rq.append({'rho':rho,'seed':a.seed,'rank':rank,'quota':float(quota),'kappa':selected.kappa,'reserve_quantile':selected.reserve_quantile})
  print(f'seed={a.seed} rho={rho:+.1f} done',flush=True)
 for fn,new in [('profile_kappa.csv',pd.DataFrame(rk)),('profile_reserve.csv',pd.DataFrame(rr)),('allowance_profiles.csv',pd.DataFrame(rq))]:
  p=a.output/fn; old=pd.read_csv(p) if p.exists() else pd.DataFrame(); old=old[old.seed!=a.seed] if len(old) and 'seed' in old else old; pd.concat([old,new],ignore_index=True).sort_values(['rho','seed']).to_csv(p,index=False)
 print(f'seed={a.seed} saved',flush=True)
if __name__=='__main__': main()
