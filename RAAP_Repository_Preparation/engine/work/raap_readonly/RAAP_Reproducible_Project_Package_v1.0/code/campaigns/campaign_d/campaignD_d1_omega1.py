from __future__ import annotations
import sys, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
SRC=Path('/mnt/data/campaignB2_source/raap_v8_omega_step_4_5_3_f')
STEP7A=Path('/mnt/data/step7a_extract/ECR_RAAP_V8_OMEGA_STEP7_2_A_FIGURES_2_5_PASS/data')
sys.path.insert(0,str(SRC/'code'/'src'))
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.splits import make_market_splits
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import estimate_coefficients_omega,candidates_for_table_omega,top_candidates_omega,select_on_holdout_omega,evaluate_policy_omega
from ecr_raap.sla_admission import MARGIN_ONLY
ROOTS=tuple(range(2026071201,2026071211)); RHOS=(-0.4,0.,0.4); KAPPAS=tuple(float(x) for x in np.linspace(0,1,31)); LAM=6.; GAMMA=2.; OMEGA=1.
SEARCH=SearchConfig(kappa_min=0,kappa_max=1,kappa_points=31,reserve_points=31,top_reserves_per_kappa=5,near_optimal_tolerance=0.0)
PROFILE=pd.read_csv(STEP7A/'profile_kappa_omega.csv')

def select_scored(scored,tol):
 best=max(x[2] for x in scored); scale=max(1.,abs(best)); elig=[x for x in scored if x[2]>=best-tol*scale]; elig.sort(key=lambda x:(x[0].kappa,-x[3],x[0].quota_levels,x[0].reserve_quantile)); return elig[0]

def rec(policy,hold,conf,cfg,seed,rho,cap):
 R=np.asarray(conf['revenue'],float);L=np.asarray(conf['exposure'],float);O=np.asarray(conf['exceedance'],float);J=np.asarray(conf['objective'],float)
 return {'audit':'D1_near_optimal_selector','rho':rho,'capacity':cap,'lam':LAM,'gamma':GAMMA,'omega':OMEGA,'seed':seed,'root_seed':seed,'selector_tolerance_fraction':.005,'kappa':policy.kappa,'reserve':policy.reserve,'reserve_quantile':policy.reserve_quantile,'quota_vector':json.dumps(np.asarray(policy.quota,float).tolist()),'quota_levels':policy.quota_levels,'positive_increments':policy.positive_upgrades,'holdout_J':float(np.mean(hold['objective'])),'holdout_admission':float(np.mean(hold['admission_count'])),'confirmation_R':float(R.mean()),'confirmation_L':float(L.mean()),'confirmation_O':float(O.mean()),'confirmation_omega_O':float(O.mean()),'confirmation_J':float(J.mean()),'confirmation_admission':float(np.mean(conf['admission_count'])),'confirmation_exceedance_probability':float(np.mean(np.asarray(conf['realized_quota'])>cap)),'confirmation_identity_residual':float(np.max(np.abs(J-(R-LAM*L-O))))}

def task(t):
 seed,rho=t; cfg0=ModelConfig(capacity=12); split=make_market_splits(seed,cfg0,rho,800,1800,2400)
 fitp={k:prepare_markets(split.fit,cfg0,k,GAMMA) for k in KAPPAS}; holdp={k:prepare_markets(split.holdout,cfg0,k,GAMMA) for k in KAPPAS}; confp={k:prepare_markets(split.confirm,cfg0,k,GAMMA) for k in KAPPAS}; tables={k:estimate_coefficients_omega(fitp[k],SEARCH,sla=MARGIN_ONLY) for k in KAPPAS}
 rows=[]
 # C=8 full near-optimal selector
 cfg8=ModelConfig(capacity=8); scored=[]
 for k in KAPPAS:
  for p in top_candidates_omega(candidates_for_table_omega(tables[k],k,LAM,cfg8,True,'RAAP',omega=OMEGA),5):
   h=evaluate_policy_omega(holdp[k],p,LAM,omega=OMEGA,cfg=cfg8); scored.append((p,h,float(np.mean(h['objective'])),float(np.mean(h['admission_count']))))
 p,h,_,_=select_scored(scored,.005); c=evaluate_policy_omega(confp[p.kappa],p,LAM,omega=OMEGA,cfg=cfg8); rows.append(rec(p,h,c,cfg8,seed,rho,8.))
 # C=12 near-optimal kappa from independently frozen profile; strict within-kappa policy
 g=PROFILE[(PROFILE.root_seed==seed)&np.isclose(PROFILE.rho,rho)&np.isclose(PROFILE.omega,1.)]
 best=float(g.J.max()); elig=g[g.J>=best-.005*max(1.,abs(best))].sort_values('kappa'); k_raw=float(elig.iloc[0].kappa); k=min(KAPPAS,key=lambda z:abs(z-k_raw))
 cfg12=ModelConfig(capacity=12); cs=top_candidates_omega(candidates_for_table_omega(tables[k],k,LAM,cfg12,True,'RAAP',omega=OMEGA),5); p,h=select_on_holdout_omega(cs,{k:holdp[k]},LAM,omega=OMEGA,cfg=cfg12,tolerance_fraction=0.0); c=evaluate_policy_omega(confp[k],p,LAM,omega=OMEGA,cfg=cfg12); rows.append(rec(p,h,c,cfg12,seed,rho,12.))
 return rows

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--workers',type=int,default=4);a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
 paths=[]; rows=[]
 tasks=[]
 for t in [(s,r) for s in ROOTS for r in RHOS]:
  fp=a.out/f'd1_omega1_{t[0]}_{t[1]:+.1f}.csv'
  if not fp.exists(): tasks.append(t)
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  fs={ex.submit(task,t):t for t in tasks}
  for f in as_completed(fs):
   t=fs[f]; rr=f.result(); pd.DataFrame(rr).to_csv(a.out/f'd1_omega1_{t[0]}_{t[1]:+.1f}.csv',index=False); print('done',t,flush=True)
 files=sorted(a.out.glob('d1_omega1_*.csv')); rows=[pd.read_csv(x) for x in files]
 d=pd.concat(rows,ignore_index=True).sort_values(['rho','capacity','root_seed']); d.to_csv(a.out/'CAMPAIGN_D1_NEAR_OPTIMAL_OMEGA1_SEED_LEVEL.csv',index=False,float_format='%.17g')
 print('rows',len(d),flush=True)
if __name__=='__main__':main()
