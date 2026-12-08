from __future__ import annotations

import argparse, json, hashlib, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

SRC = Path('/mnt/data/campaignA_source/raap_v8_omega_step_4_5_3_f')
LOCK = Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D0_SCOPE_LOCK')
sys.path.insert(0, str(SRC/'code'/'src'))

from ecr_raap.baselines_omega import fit_fixed_plan_candidates_omega_grid, select_fixed_plan_on_holdout_omega, evaluate_fixed_plan_omega
from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import sample_markets
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import OmegaPolicy, estimate_coefficients_omega, candidates_for_table_omega, top_candidates_omega, select_on_holdout_omega, evaluate_policy_omega
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits

FIT_N, HOLD_N, CONF_N, LEGACY_CONF_N = 800, 1800, 2400, 2500
GAMMA = 2.0
OMEGAS = (0.0, 1.0)
ROOTS = tuple(range(2026071201, 2026071211))
KAPPAS = tuple(float(x) for x in np.linspace(0,1,31))
SEARCH = SearchConfig(kappa_min=0,kappa_max=1,kappa_points=31,reserve_points=31,top_reserves_per_kappa=5,near_optimal_tolerance=0.0)


def tag(rho): return f"{'m' if rho<0 else 'p'}{abs(rho):.1f}".replace('.','p')
def checkpoint(out,root,rho): return out/'runs'/f'root_{root}_rho_{tag(rho)}.csv'

def hash_sample(samples):
    h=hashlib.sha256(); h.update(np.asarray(samples.reliability,dtype=float).tobytes()); h.update(np.asarray(samples.valuation,dtype=float).tobytes()); return h.hexdigest()

def row_index(table,reserve):
    if not np.isfinite(reserve): return None
    idx=np.flatnonzero(table.reserve==float(reserve))
    if idx.size: return int(idx[0])
    idx=np.flatnonzero(np.isclose(table.reserve,float(reserve),rtol=1e-14,atol=0))
    if idx.size!=1: raise RuntimeError(f'reserve mapping failed {reserve}')
    return int(idx[0])

def omega_policy_copy(p, policy_class):
    return OmegaPolicy(policy_class=policy_class,kappa=p.kappa,reserve=p.reserve,reserve_quantile=p.reserve_quantile,quota=np.asarray(p.quota,float).copy(),fit_objective=p.fit_objective,fit_revenue=p.fit_revenue,fit_exposure=p.fit_exposure,fit_capacity=p.fit_capacity,quota_levels=p.quota_levels,positive_upgrades=p.positive_upgrades,no_trade=p.no_trade,fit_exceedance=p.fit_exceedance,fit_exceedance_probability=p.fit_exceedance_probability,omega=p.omega,capacity_limit=p.capacity_limit)

def select_rank_classes(tables, fitp, holdp, cfg, lam, omega):
    raap_final=[]; uniform_final=[]; rank=None; rank_hold=None
    for k in KAPPAS:
        c=candidates_for_table_omega(tables[k],k,lam,cfg,True,'RAAP',omega=omega)
        sel,out=select_on_holdout_omega(top_candidates_omega(c,5),holdp,lam,omega=omega,cfg=cfg,tolerance_fraction=0.0)
        raap_final.append(sel)
        if k==0.0: rank=omega_policy_copy(sel,'rank_allowance'); rank_hold=out
        u=candidates_for_table_omega(tables[k],k,lam,cfg,False,'reputation_uniform',omega=omega)
        usel,_=select_on_holdout_omega(top_candidates_omega(u,5),holdp,lam,omega=omega,cfg=cfg,tolerance_fraction=0.0)
        uniform_final.append(usel)
    raap,raap_hold=select_on_holdout_omega(raap_final,holdp,lam,omega=omega,cfg=cfg,tolerance_fraction=0.0)
    uni,uni_hold=select_on_holdout_omega(uniform_final,holdp,lam,omega=omega,cfg=cfg,tolerance_fraction=0.0)
    assert rank is not None and rank_hold is not None
    return {'RAAP':raap,'rank_allowance':rank,'reputation_uniform':uni},{'RAAP':raap_hold,'rank_allowance':rank_hold,'reputation_uniform':uni_hold}

def stats(out,cap,lam,omega,prefix):
    R=np.asarray(out['revenue'],float); L=np.asarray(out['exposure'],float); J=np.asarray(out['objective'],float); S=np.asarray(out['realized_quota'],float)
    O=np.asarray(out.get('exceedance',np.maximum(S-cap,0)),float); I=np.asarray(out.get('exceedance_indicator',S>cap),float); N=np.asarray(out['admission_count'],float)
    return {f'{prefix}_R':float(R.mean()),f'{prefix}_L':float(L.mean()),f'{prefix}_lambda_L':float(lam*L.mean()),f'{prefix}_O':float(O.mean()),f'{prefix}_omega_O':float(omega*O.mean()),f'{prefix}_J':float(J.mean()),f'{prefix}_admission_count':float(N.mean()),f'{prefix}_violation_rate':float(I.mean()),f'{prefix}_violation_ucb':clopper_pearson_upper(int(I.sum()),len(I)),f'{prefix}_max_S_over_C':float(S.max()/cap),f'{prefix}_mean_S_over_C':float(S.mean()/cap),f'{prefix}_mean_excess_over_C':float(O.mean()/cap),f'{prefix}_identity_residual':float(np.max(np.abs(J-(R-lam*L-omega*O))))}

def rank_row(cell,root,omega,mech,p,table,fitout,holdout,confout,legacyout,split,legacy_hash):
    idx=row_index(table,p.reserve); k_eps=0 if idx is None else int(table.k_eps[idx]); q=np.asarray(p.quota,float)
    r={'cell_id':cell['cell_id'],'rho':float(cell['rho']),'capacity':float(cell['capacity']),'lam':float(cell['lambda']),'gamma':float(cell['gamma']),'omega':float(omega),'seed':int(root),'root_seed':int(root),'mechanism':mech,'kappa':float(p.kappa),'reserve':float(p.reserve),'reserve_quantile':float(p.reserve_quantile),'posted_price':np.nan,'posted_price_quantile':np.nan,'k_eps':k_eps,'quota_levels':int(p.quota_levels),'positive_increments':int(p.positive_upgrades),'quota_vector':json.dumps(q.tolist()),'d1':float(q[0]),'dn':float(q[-1]),'no_trade':bool(p.no_trade),'fit_hash':split.fit_hash,'holdout_hash':split.holdout_hash,'confirm_hash':split.confirm_hash,'legacy_confirm_hash':legacy_hash}
    r.update(stats(fitout,cell['capacity'],cell['lambda'],omega,'fit')); r.update(stats(holdout,cell['capacity'],cell['lambda'],omega,'holdout')); r.update(stats(confout,cell['capacity'],cell['lambda'],omega,'confirmation')); r.update(stats(legacyout,cell['capacity'],cell['lambda'],omega,'legacy_confirmation'))
    for x in ['R','L','lambda_L','O','omega_O','J','admission_count','violation_rate','violation_ucb','max_S_over_C','mean_S_over_C','mean_excess_over_C']: r[x]=r['confirmation_'+x]
    r['objective']=r['J'];r['revenue']=r['R'];r['exposure']=r['L']; return r

def posted_row(cell,root,omega,p,fitout,holdout,confout,legacyout,split,legacy_hash):
    q=float(p.quota)
    r={'cell_id':cell['cell_id'],'rho':float(cell['rho']),'capacity':float(cell['capacity']),'lam':float(cell['lambda']),'gamma':float(cell['gamma']),'omega':float(omega),'seed':int(root),'root_seed':int(root),'mechanism':'posted_price','kappa':np.nan,'reserve':np.nan,'reserve_quantile':np.nan,'posted_price':float(p.price),'posted_price_quantile':float(p.price_quantile),'k_eps':int(p.k_eps_fit),'quota_levels':1,'positive_increments':int(q>0.5+1e-9),'quota_vector':json.dumps([q]),'d1':q,'dn':q,'no_trade':bool(p.no_trade),'fit_hash':split.fit_hash,'holdout_hash':split.holdout_hash,'confirm_hash':split.confirm_hash,'legacy_confirm_hash':legacy_hash}
    r.update(stats(fitout,cell['capacity'],cell['lambda'],omega,'fit')); r.update(stats(holdout,cell['capacity'],cell['lambda'],omega,'holdout')); r.update(stats(confout,cell['capacity'],cell['lambda'],omega,'confirmation')); r.update(stats(legacyout,cell['capacity'],cell['lambda'],omega,'legacy_confirmation'))
    for x in ['R','L','lambda_L','O','omega_O','J','admission_count','violation_rate','violation_ucb','max_S_over_C','mean_S_over_C','mean_excess_over_C']: r[x]=r['confirmation_'+x]
    r['objective']=r['J'];r['revenue']=r['R'];r['exposure']=r['L']; return r

def run_group(task):
    out=Path(task['out']); root=int(task['root']); rho=float(task['rho']); cells=task['cells']; cp=checkpoint(out,root,rho); expected=len(cells)*8
    if cp.exists():
        d=pd.read_csv(cp)
        if len(d)==expected and set(d.omega)=={0.0,1.0}: return str(cp)
    cfg0=ModelConfig(capacity=12); split=make_market_splits(root,cfg0,rho,FIT_N,HOLD_N,CONF_N)
    legacy=sample_markets(LEGACY_CONF_N,cfg0,rho,deterministic_seed(root,'confirm')); legacy_hash=hash_sample(legacy)
    fitp={k:prepare_markets(split.fit,cfg0,k,GAMMA) for k in KAPPAS}; holdp={k:prepare_markets(split.holdout,cfg0,k,GAMMA) for k in KAPPAS}; confp={k:prepare_markets(split.confirm,cfg0,k,GAMMA) for k in KAPPAS}; legp={k:prepare_markets(legacy,cfg0,k,GAMMA) for k in KAPPAS}
    tables={k:estimate_coefficients_omega(fitp[k],SEARCH,sla=MARGIN_ONLY) for k in KAPPAS}
    rows=[]
    for cell in cells:
        cell=dict(cell); cfg=ModelConfig(capacity=float(cell['capacity'])); lam=float(cell['lambda'])
        posted_candidates,_,_=fit_fixed_plan_candidates_omega_grid(split.fit,cfg,GAMMA,lam,MARGIN_ONLY,OMEGAS)
        for omega in OMEGAS:
            policies,holds=select_rank_classes(tables,fitp,holdp,cfg,lam,omega)
            for mech,p in policies.items():
                fo=evaluate_policy_omega(fitp[p.kappa],p,lam,omega=omega,cfg=cfg); co=evaluate_policy_omega(confp[p.kappa],p,lam,omega=omega,cfg=cfg); lo=evaluate_policy_omega(legp[p.kappa],p,lam,omega=omega,cfg=cfg)
                rows.append(rank_row(cell,root,omega,mech,p,tables[p.kappa],fo,holds[mech],co,lo,split,legacy_hash))
            pp,ph=select_fixed_plan_on_holdout_omega(posted_candidates[omega],split.holdout,cfg,GAMMA,lam,omega); pf=evaluate_fixed_plan_omega(split.fit,cfg,GAMMA,pp,lam,omega); pc=evaluate_fixed_plan_omega(split.confirm,cfg,GAMMA,pp,lam,omega); pl=evaluate_fixed_plan_omega(legacy,cfg,GAMMA,pp,lam,omega)
            rows.append(posted_row(cell,root,omega,pp,pf,ph,pc,pl,split,legacy_hash))
    frame=pd.DataFrame(rows).sort_values(['cell_id','omega','mechanism']); cp.parent.mkdir(parents=True,exist_ok=True); frame.to_csv(cp,index=False,float_format='%.17g'); return str(cp)

def policy_cube(frame,omega,value='J'):
    d=frame[np.isclose(frame.omega,omega)]; idx=['rho','capacity','lam','root_seed']; p=d.pivot(index=idx,columns='mechanism',values=value).reset_index(); p['seed']=p.root_seed
    p['delta_joint']=100*(p.RAAP-p.posted_price)/p.posted_price.abs(); p['delta_rep']=100*(p.RAAP-p.rank_allowance)/p.rank_allowance.abs(); p['delta_allow']=100*(p.RAAP-p.reputation_uniform)/p.reputation_uniform.abs()
    return p[['rho','capacity','lam','seed','root_seed','RAAP','posted_price','rank_allowance','reputation_uniform','delta_joint','delta_rep','delta_allow']].sort_values(['rho','capacity','lam','root_seed'])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--workers',type=int,default=5); a=ap.parse_args(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    lock=pd.read_csv(LOCK/'STEP_7_2_D_CAMPAIGN_A_CELL_LOCK.csv'); old=pd.read_csv(SRC/'data'/'expanded_master_cube.csv'); tasks=[]
    for root in ROOTS:
        for rho,g in lock.groupby('rho',sort=True): tasks.append({'out':str(out),'root':root,'rho':float(rho),'cells':g.to_dict('records')})
    errors=[]; paths=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fut={pool.submit(run_group,t):t for t in tasks}
        for f in as_completed(fut):
            t=fut[f]
            try: paths.append(f.result()); print(f"done root={t['root']} rho={t['rho']:+.1f}",flush=True)
            except Exception as e: errors.append((t,repr(e))); print(f"FAILED {t}: {e!r}",flush=True)
    if errors: raise RuntimeError(errors)
    cps=[checkpoint(out,r,rho) for r in ROOTS for rho in sorted(lock.rho.unique())]; frame=pd.concat([pd.read_csv(p) for p in cps],ignore_index=True).sort_values(['omega','rho','capacity','lam','root_seed','mechanism'])
    if len(frame)!=len(lock)*len(ROOTS)*8: raise RuntimeError(f'row count {len(frame)}')
    frame.to_csv(out/'campaign_a_full_seed_policy.csv',index=False,float_format='%.17g')
    legacy_cols=['rho','capacity','lam','gamma','seed','mechanism','objective','revenue','exposure','admission_count','kappa','reserve_quantile','k_eps','quota_levels','d1','dn','violation_rate','violation_ucb','max_S_over_C','mean_S_over_C','mean_excess_over_C']
    d0=frame[np.isclose(frame.omega,0)].copy(); mapping={'objective':'legacy_confirmation_J','revenue':'legacy_confirmation_R','exposure':'legacy_confirmation_L','admission_count':'legacy_confirmation_admission_count','violation_rate':'legacy_confirmation_violation_rate','violation_ucb':'legacy_confirmation_violation_ucb','max_S_over_C':'legacy_confirmation_max_S_over_C','mean_S_over_C':'legacy_confirmation_mean_S_over_C'}
    for x,y in mapping.items(): d0[x]=d0[y]
    d0['mean_excess_over_C']=np.nan; d0[legacy_cols].to_csv(out/'expanded_master_cube_omega0_reproduction.csv',index=False,float_format='%.17g')
    d1=frame[np.isclose(frame.omega,1)].copy(); d1[legacy_cols].to_csv(out/'expanded_master_cube_omega1.csv',index=False,float_format='%.17g')
    d1l=d1.copy();
    for x,y in mapping.items(): d1l[x]=d1l[y]
    d1l['mean_excess_over_C']=d1l['legacy_confirmation_mean_excess_over_C']; d1l[legacy_cols].to_csv(out/'expanded_master_cube_omega1_legacy2500_audit.csv',index=False,float_format='%.17g')
    pv0=policy_cube(frame,0,'legacy_confirmation_J'); pv1=policy_cube(frame,1,'J'); pv1l=policy_cube(frame,1,'legacy_confirmation_J'); pv0.to_csv(out/'policy_value_cube_omega0_reproduction.csv',index=False,float_format='%.17g'); pv1.to_csv(out/'policy_value_cube_omega1.csv',index=False,float_format='%.17g'); pv1l.to_csv(out/'policy_value_cube_omega1_legacy2500_audit.csv',index=False,float_format='%.17g')
    # Identity audit. Normalize floating design coordinates before key joins.
    # The source CSV serializes rho=+-0.3 as decimal literals, while the locked
    # computational grid may materialize their binary representations as
    # +-0.2999999999999998. This is a key-representation issue, not a design
    # mismatch; all actual design coordinates are locked to 12 decimal places.
    new0=pd.read_csv(out/'expanded_master_cube_omega0_reproduction.csv'); key=['rho','capacity','lam','gamma','seed','mechanism']
    old_keyed=old.copy(); new0_keyed=new0.copy()
    for _df in (old_keyed,new0_keyed):
        for _col in ['rho','capacity','lam','gamma']:
            _df[_col]=pd.to_numeric(_df[_col],errors='coerce').round(12)
    m=old_keyed.merge(new0_keyed,on=key,how='outer',suffixes=('_old','_new'),indicator=True,validate='one_to_one')
    fields=['objective','revenue','exposure','admission_count','kappa','reserve_quantile','k_eps','quota_levels','d1','dn','violation_rate','violation_ucb','max_S_over_C','mean_S_over_C']; rec=[]
    for x in fields:
        aa=pd.to_numeric(m[x+'_old'],errors='coerce'); bb=pd.to_numeric(m[x+'_new'],errors='coerce'); dif=(aa-bb).abs(); rec.append({'field':x,'max_abs_diff':float(dif.max(skipna=True) or 0),'nan_mismatch':int((aa.isna()^bb.isna()).sum())})
    ident={'rows_old':len(old),'rows_new':len(new0),'left_only':int((m._merge=='left_only').sum()),'right_only':int((m._merge=='right_only').sum()),'max_gap':max(x['max_abs_diff'] for x in rec),'max_nan_mismatch':max(x['nan_mismatch'] for x in rec)}; ident['pass']=ident['left_only']==ident['right_only']==ident['max_nan_mismatch']==0 and ident['max_gap']<=1e-10
    pd.DataFrame(rec).to_csv(out/'CAMPAIGN_A_OMEGA0_IDENTITY_FIELDS.csv',index=False); json.dump(ident,open(out/'CAMPAIGN_A_OMEGA0_IDENTITY_REPORT.json','w'),indent=2)
    oldpv=pd.read_csv(SRC/'data'/'policy_value_cube.csv'); oldpv_keyed=oldpv.copy(); pv0_keyed=pv0.copy()
    for _df in (oldpv_keyed,pv0_keyed):
        for _col in ['rho','capacity','lam']:
            _df[_col]=pd.to_numeric(_df[_col],errors='coerce').round(12)
    mp=oldpv_keyed.merge(pv0_keyed,on=['rho','capacity','lam','seed'],how='outer',suffixes=('_old','_new'),indicator=True,validate='one_to_one'); recp=[]
    for x in ['RAAP','posted_price','rank_allowance','reputation_uniform','delta_joint','delta_rep','delta_allow']:
        dif=(pd.to_numeric(mp[x+'_old'])-pd.to_numeric(mp[x+'_new'])).abs(); recp.append({'field':x,'max_abs_diff':float(dif.max())})
    pvid={'rows_old':len(oldpv),'rows_new':len(pv0),'left_only':int((mp._merge=='left_only').sum()),'right_only':int((mp._merge=='right_only').sum()),'max_gap':max(x['max_abs_diff'] for x in recp)}; pvid['pass']=pvid['left_only']==pvid['right_only']==0 and pvid['max_gap']<=1e-10
    pd.DataFrame(recp).to_csv(out/'CAMPAIGN_A_OMEGA0_POLICY_VALUE_IDENTITY_FIELDS.csv',index=False); json.dump(pvid,open(out/'CAMPAIGN_A_OMEGA0_POLICY_VALUE_IDENTITY_REPORT.json','w'),indent=2)
    duplicate=int(frame.duplicated(['cell_id','root_seed','mechanism','omega']).sum()); residual=float(frame[[c for c in frame if c.endswith('_identity_residual')]].max().max()); maxinc=int(d1[d1.mechanism=='RAAP'].positive_increments.max()); maxlev=int(d1[d1.mechanism=='RAAP'].quota_levels.max())
    report={'status':'PASS' if ident['pass'] and pvid['pass'] and duplicate==0 and residual<=1e-10 and maxinc<=2 and maxlev<=3 else 'FAIL','locked_cells':len(lock),'root_seeds':len(ROOTS),'rows_total':len(frame),'rows_per_omega':len(frame)//2,'formal_confirmation_markets':CONF_N,'legacy_source_confirmation_markets':LEGACY_CONF_N,'protocol_resolution':'legacy omega=0 identity is evaluated on the source 2500-market confirmation sample; final omega=1 manuscript assets use the formal 2400-market confirmation sample; fit and selection are identical','duplicate_keys':duplicate,'objective_identity_max_residual':residual,'omega0_expanded_identity':ident,'omega0_policy_value_identity':pvid,'omega1_raap_max_positive_increments':maxinc,'omega1_raap_max_service_levels':maxlev}
    json.dump(report,open(out/'CAMPAIGN_A_RERUN_REPORT.json','w'),indent=2); open(out/'CAMPAIGN_A_RERUN_REPORT.md','w').write(f"# Campaign A rerun\n\n- Status: **{report['status']}**\n- Locked cells: {len(lock)}\n- Rows per omega: {len(frame)//2}\n- Legacy omega=0 expanded-cube max gap: {ident['max_gap']:.3e}\n- Legacy omega=0 policy-value max gap: {pvid['max_gap']:.3e}\n- Objective identity max residual: {residual:.3e}\n- Omega=1 RAAP max increments/levels: {maxinc}/{maxlev}\n- Final manuscript confirmation sample size: {CONF_N}; legacy identity sample size: {LEGACY_CONF_N}.\n")
    if report['status']!='PASS': raise RuntimeError(report)
    print('CAMPAIGN A PASS',flush=True)
if __name__=='__main__': main()
