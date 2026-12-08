from __future__ import annotations
import os, sys, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
SOURCE_ROOT=Path('/mnt/data/campaignB2_source/raap_v8_omega_step_4_5_3_f')
sys.path.insert(0,str(SOURCE_ROOT/'code'/'src'))
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.splits import make_market_splits
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import estimate_coefficients_omega,candidates_for_table_omega,top_candidates_omega,select_on_holdout_omega,evaluate_policy_omega
from ecr_raap.sla_admission import MARGIN_ONLY
RHOS=(-0.4,0.4); GAMMAS=(1.,2.,3.); ROOTS=tuple(range(2026071201,2026071211)); KAPPAS=tuple(float(x) for x in np.linspace(0,1,16))
CAPACITY=8.; LAM=6.; OMEGA=0.; FIT_N=800; HOLD_N=1800; CONF_N=2400
SEARCH=SearchConfig(kappa_min=0,kappa_max=1,kappa_points=16,reserve_points=31,top_reserves_per_kappa=5,near_optimal_tolerance=0.005)

def group(root,rho,outdir):
 os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
 cfg=ModelConfig(capacity=CAPACITY)
 split=make_market_splits(root,cfg,rho,FIT_N,HOLD_N,CONF_N)
 rows=[]
 for gamma in GAMMAS:
  fit={k:prepare_markets(split.fit,cfg,k,gamma) for k in KAPPAS}
  hold={k:prepare_markets(split.holdout,cfg,k,gamma) for k in KAPPAS}
  tables={k:estimate_coefficients_omega(fit[k],SEARCH,sla=MARGIN_ONLY) for k in KAPPAS}
  for mech,diff in [('RAAP',True),('reputation_uniform',False)]:
   for k in KAPPAS:
    c=candidates_for_table_omega(tables[k],k,LAM,cfg,diff,mech,omega=OMEGA)
    p,o=select_on_holdout_omega(top_candidates_omega(c,5),hold,LAM,omega=OMEGA,cfg=cfg,tolerance_fraction=0.0)
    rows.append(dict(root_seed=root,rho=rho,gamma_override=gamma,mechanism=mech,kappa=k,
      holdout_J=float(np.mean(o['objective'])), holdout_R=float(np.mean(o['revenue'])), holdout_L=float(np.mean(o['exposure'])),
      holdout_admission=float(np.mean(o['admission_count'])), reserve_quantile=float(p.reserve_quantile), quota_levels=int(p.quota_levels),
      positive_increments=int(p.positive_upgrades), quota_vector=json.dumps([float(x) for x in p.quota],separators=(',',':')),
      fit_objective=float(p.fit_objective)))
 tag='m0p4' if rho<0 else 'p0p4'; out=Path(outdir)/f'profiles_{root}_{tag}.csv'; pd.DataFrame(rows).to_csv(out,index=False); return str(out)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--workers',type=int,default=8); a=ap.parse_args(); Path(a.out).mkdir(parents=True,exist_ok=True)
 tasks=[(r,h) for r in ROOTS for h in RHOS]
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  fs={ex.submit(group,r,h,a.out):(r,h) for r,h in tasks}
  for f in as_completed(fs): print('DONE',fs[f],f.result(),flush=True)
 files=sorted(Path(a.out).glob('profiles_*.csv')); d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True); d.to_csv(Path(a.out)/'all_profiles.csv',index=False); print('ROWS',len(d))
if __name__=='__main__': main()
