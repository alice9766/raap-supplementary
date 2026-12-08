"""Paired quota-cap experiment. Original model modules are imported unchanged."""
from pathlib import Path
import os, sys, json, time, hashlib, argparse, signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
OUT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get('RAAP_SOURCE_WORK', str(OUT.parent/'raap_package_v21/RAAP_ECRA_Anonymous_Revision_Package_v2.1/reproducibility/work')))
REV = WORK/'raap_ecra_revision_v1'
BASE = WORK/'raap_readonly/RAAP_Reproducible_Project_Package_v1.0'
sys.path[:0] = [str(BASE/'code/src'),str(REV/'code')]
import numpy as np
import pandas as pd
from ecr_raap.config import ModelConfig
from ecr_raap.environment import sample_markets
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import candidates_for_table_omega,top_candidates_omega,select_on_holdout_omega
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import market_sample_hash
from ecr_raap.e2_risk import exact_risk_record,streaming_market_hash
from ecr_raap.family_verification import realized_loads
from final_evaluation_common import evaluate_economic
from run_c1_refined121 import _load_rank_policy
from run_c1_search_refinement import _dedupe,rho_tag
from search_grid_refinement import build_refined_threshold_grid,estimate_coefficients_on_grid

NAMES = ('RAAP','rank_allowance','reputation_uniform')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)); tmp.replace(path)
def rows_for(frame,seed,rho):
    return frame[(frame.root_seed==seed)&np.isclose(frame.rho,rho)]
def behavior(p):
    return {'mechanism':'score_rank_allowance','kappa':float(p.kappa),'reserve':float(p.reserve),'quota':p.quota.tolist()}
def get_plan(kind,seed,rho):
    p=pd.read_csv(REV/f'protocol/FINAL_EVALUATION_{kind}_SEED_PLAN.csv')
    p=p[(p.task==('headline' if kind=='ECONOMIC' else 'risk_headline'))]
    hit=rows_for(p,seed,rho)
    assert len(hit)==1
    return hit.iloc[0]

def run_group(task):
    seed,rho=task
    start=time.perf_counter(); checkpoint=OUT/f'runs/root_{seed}_rho_{rho_tag(rho)}.json'
    if checkpoint.exists(): return json.loads(checkpoint.read_text())
    cfg=ModelConfig(); caps=(3.,6.)
    fit_seed=int(deterministic_seed(seed,'fit')); sel_seed=int(deterministic_seed(seed,'holdout'))
    fit=sample_markets(800,cfg,rho,fit_seed); sel=sample_markets(1800,cfg,rho,sel_seed)
    old=pd.read_csv(REV/'results/c1/c1_seed_policy_results.csv')
    par=rows_for(old[old.search_version=='refined61_switch'],seed,rho)
    parent={r.mechanism:_load_rank_policy(r,cfg) for r in par.itertuples() if r.mechanism in NAMES}
    reference=rows_for(pd.read_csv(REV/'results/c1/c1_refined121_seed_policy_results.csv'),seed,rho)
    assert len(parent)==3
    kappas=tuple(sorted({float(round(x,12)) for n in (61,121) for x in np.linspace(0,1,n)}))
    sp={k:prepare_markets(sel,cfg,k,2.) for k in kappas}
    finalists={c:{n:[] for n in NAMES} for c in caps}
    counts={c:{n:0 for n in NAMES} for c in caps}
    candidate_solves={c:0 for c in caps}; gridsizes=[]
    for ki,k in enumerate(kappas):
        fp=prepare_markets(fit,cfg,k,2.)
        grid=build_refined_threshold_grid(fp.sorted_scores,n_buyers=16,eps_design=.04,refined_points=121,legacy_points=61,upper_quantile=.995,include_switches=True)
        tab=estimate_coefficients_on_grid(fp,grid,sla=MARGIN_ONLY); gridsizes.append(len(grid.values))
        saved={}
        for cap in caps:
            cc=replace(cfg,quota_cap=cap)
            tier=top_candidates_omega(candidates_for_table_omega(tab,k,6.,cc,True,'RAAP',omega=1.),5)
            unif=top_candidates_omega(candidates_for_table_omega(tab,k,6.,cc,False,'reputation_uniform',omega=1.),5)
            candidate_solves[cap]+=2*len(grid.values)
            for name in NAMES:
                p=parent[name]
                if np.isclose(k,p.kappa,atol=1e-12,rtol=0):
                    (unif if name=='reputation_uniform' else tier).append(p)
            if cap==6.:
                tier += saved['tier']; unif += saved['unif']
            tier=_dedupe(tier); unif=_dedupe(unif)
            if cap==3.: saved={'tier':tier,'unif':unif}
            pools={'RAAP':_dedupe(tier+unif),'reputation_uniform':unif}
            if k==0.: pools['rank_allowance']=tier
            for name,pool in pools.items():
                p,_=select_on_holdout_omega(pool,sp,6.,omega=1.,cfg=cc,tolerance_fraction=0.)
                finalists[cap][name].append(p); counts[cap][name]+=len(pool)
        if ki in (0,30,60,90,120):
            print(json.dumps({'event':'progress','seed':seed,'rho':rho,'weight_points_done':ki+1,'seconds':round(time.perf_counter()-start,2)}),flush=True)
    selected={}; selection={}
    for cap in caps:
        cc=replace(cfg,quota_cap=cap); selected[cap]={}; selection[cap]={}
        for name in NAMES:
            pool=finalists[cap][name]+([parent[n] for n in NAMES] if name=='RAAP' else [parent[name]])
            if cap==6.:
                pool += ([selected[3.][n] for n in NAMES] if name=='RAAP' else [selected[3.][name]])
            p,o=select_on_holdout_omega(_dedupe(pool),sp,6.,omega=1.,cfg=cc,tolerance_fraction=0.)
            selected[cap][name]=p; selection[cap][name]=float(o['objective'].mean())
            assert np.min(p.quota)>=.5-1e-9 and np.max(p.quota)<=cap+1e-9
            assert np.all(np.diff(p.quota)<=1e-9)
            if name=='rank_allowance': assert p.kappa==0.
            if name=='reputation_uniform': assert np.ptp(p.quota)<=1e-9
            if cap==3.:
                oldrow=reference[reference.mechanism==name].iloc[0]
                assert abs(selection[cap][name]-oldrow.selection_J)<1e-8, (name,selection[cap][name],oldrow.selection_J)
                assert np.allclose(p.quota,json.loads(oldrow.quota_vector),atol=1e-8,rtol=0)
                assert abs(p.kappa-oldrow.kappa)<1e-10 and abs(p.reserve-oldrow.reserve)<1e-9
            else: assert selection[cap][name]>=selection[3.][name]-1e-9
        assert selection[cap]['RAAP']>=max(selection[cap]['rank_allowance'],selection[cap]['reputation_uniform'])-1e-9
    search_seconds=time.perf_counter()-start
    # Final policies are fixed before any confirmation or risk sample is generated.
    ep=get_plan('ECONOMIC',seed,rho); rp=get_plan('RISK',seed,rho)
    ec=sample_markets(int(ep.markets),cfg,rho,int(ep.seed)); risk=sample_markets(int(rp.markets),cfg,rho,int(rp.seed))
    ech=streaming_market_hash(ec); rh=streaming_market_hash(risk)
    reference_econ=pd.read_csv(REV/'results/final_shared_evaluation_v1/economic/economic_results.csv')
    reference_econ=rows_for(reference_econ[reference_econ.task=='headline'],seed,rho)
    records=[]
    for cap in caps:
        cc=replace(cfg,quota_cap=cap)
        for name in NAMES:
            p=selected[cap][name]; b=behavior(p)
            m=evaluate_economic(ec,cc,b,lam=6.,gamma=2.,omega=1.)
            loads=realized_loads(risk,cc,b,gamma=2.,liability_price=6.)
            rs=exact_risk_record(loads,12.,.05,pointwise_confidence=.95,familywise_alpha=.05,family_size=180)
            baseline_residual=None
            if cap==3.:
                prev=reference_econ[reference_econ.policy_class==name].iloc[0]
                baseline_residual=float(abs(m['J']-prev.J)); assert baseline_residual<1e-8
                for metric in ('R','L','O_C','mean_admission','mean_commitment','violation_frequency'):
                    assert abs(m[metric]-float(prev[metric]))<1e-8,(metric,m[metric],prev[metric])
            records.append({'root_seed':seed,'rho':rho,'quota_cap':cap,'policy_class':name,'selection_J':selection[cap][name],
                'fit_J':float(p.fit_objective),'fit_violation_probability':float(p.fit_exceedance_probability),
                'kappa':float(p.kappa),'reserve':float(p.reserve),'reserve_quantile':float(p.reserve_quantile),
                'quota':p.quota.tolist(),'levels':int(p.quota_levels),'cap_hit':bool(abs(p.quota[0]-cap)<=1e-9),
                'shortlist_candidates_evaluated':counts[cap][name],'baseline_J_abs_residual':baseline_residual,
                'archived_confirmation_hash':str(reference_econ.iloc[0].sample_hash),
                'archived_confirmation_byte_hash_matches':bool(ech==reference_econ.iloc[0].sample_hash),
                'confirmation_seed':int(ep.seed),'confirmation_hash':ech,'confirmation_markets':int(ep.markets),
                **{key:value for key,value in m.items() if key!='loads'},
                'risk_seed':int(rp.seed),'risk_hash':rh,'risk_family_size':180,**{f'risk_{key}':v for key,v in rs.items()}})
    doc={'root_seed':seed,'rho':rho,'fit_seed':fit_seed,'selection_seed':sel_seed,'fit_hash':market_sample_hash(fit),'selection_hash':market_sample_hash(sel),
         'protocol_sha256':sha(OUT/'protocol.json'),'search_seconds':search_seconds,'group_seconds':time.perf_counter()-start,
         'reserve_grid_sizes':gridsizes,'candidate_allowance_problems_by_cap':candidate_solves,'records':records}
    write_json(checkpoint,doc)
    print(json.dumps({'event':'complete','seed':seed,'rho':rho,'seconds':doc['group_seconds']}),flush=True)
    return doc

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['pilot','remaining'],required=True);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    budget=OUT/'compute_clock.json'
    if not budget.exists(): write_json(budget,{'start_epoch':time.time(),'budget_seconds':3600})
    elapsed=time.time()-json.loads(budget.read_text())['start_epoch']
    remaining=max(1,int(3500-elapsed))
    signal.alarm(remaining)
    start=time.perf_counter()
    tasks=[(s,r) for s in range(2026071201,2026071211) for r in (-.4,0.,.4)]
    if args.mode=='pilot': tasks=tasks[:1]
    else: tasks=[t for t in tasks if not (OUT/f'runs/root_{t[0]}_rho_{rho_tag(t[1])}.json').exists()]
    if args.mode=='pilot': docs=[run_group(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fs=[pool.submit(run_group,t) for t in tasks]
            docs=[f.result() for f in as_completed(fs)]
    receipt={'mode':args.mode,'groups_run':len(tasks),'wall_seconds':time.perf_counter()-start,'worker_group_seconds':sum(d['group_seconds'] for d in docs),'elapsed_since_first_compute_seconds':time.time()-json.loads(budget.read_text())['start_epoch']}
    write_json(OUT/f'{args.mode}_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    all_docs=[json.loads(p.read_text()) for p in sorted((OUT/'runs').glob('*.json'))]
    pd.DataFrame([r for d in all_docs for r in d['records']]).to_csv(OUT/'upper_bound_seed_results.csv',index=False,float_format='%.17g')

if __name__=='__main__': main()
