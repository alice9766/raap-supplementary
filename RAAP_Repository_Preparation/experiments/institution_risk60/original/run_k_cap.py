"""Admission-limited hard commitment cap, integrated with archived RAAP inputs.

All original files are read only. Search uses ONLY archived fit/selection splits.
The final economic sample is the manuscript's actual frozen shared sample.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse, hashlib, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t


def initialize(package: str):
    global PKG, REV, BASE
    PKG = Path(package).resolve()
    REV = PKG / 'engine/work/raap_ecra_revision_v1'
    BASE = PKG / 'engine/work/raap_readonly/RAAP_Reproducible_Project_Package_v1.0'
    for p in (BASE/'code/src', REV/'code'):
        if str(p) not in sys.path: sys.path.insert(0,str(p))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vertices(K: int, n: int, C: float, lower: float, upper: float):
    """All vertices after d_i=lower+sum_{j>=i} z_j (i<=K), z>=0.

    sum(z)<=upper-lower and sum(j*z_j)<=C-K*lower.
    Thus vertices have zero, one, or two positive z coordinates.
    """
    if K*lower>C+1e-10: return np.zeros((0,n))
    B=upper-lower; R=C-K*lower
    upgrades=[np.zeros(K)]
    for i in range(1,K+1):
        z=np.zeros(K); z[i-1]=max(0.,min(B,R/i)); upgrades.append(z)
    if B>1e-14:
        for i in range(1,K+1):
            for j in range(i+1,K+1):
                zi=(j*B-R)/(j-i); zj=(R-i*B)/(j-i)
                if zi>=-1e-10 and zj>=-1e-10:
                    z=np.zeros(K); z[i-1]=max(0.,zi); z[j-1]=max(0.,zj)
                    upgrades.append(z)
    out=[]; seen=set()
    for z in upgrades:
        q=np.zeros(n); q[:K]=lower+np.cumsum(z[::-1])[::-1]
        key=tuple(np.round(q,12))
        if key in seen: continue
        seen.add(key); out.append(q)
    return np.array(out)


def coefficients(prepared, reserves):
    """Use the archived coefficient calculation, with no changed payment rule."""
    from ecr_raap.mechanism import per_market_payment_coefficients
    R=np.empty((len(reserves),prepared.n_buyers)); L=R.copy(); A=R.copy()
    for i,r in enumerate(reserves):
        admitted=prepared.sorted_scores>=r
        R[i]=per_market_payment_coefficients(prepared,float(r)).mean(axis=0)
        L[i]=(prepared.sorted_exposure*admitted).mean(axis=0)
        A[i]=admitted.mean(axis=0)
    return R,L,A


def behavior(p):
    return {'mechanism':'score_rank_allowance','kappa':float(p['kappa']),
            'reserve':float(p['reserve']),'quota':[float(v) for v in p['quota']]}


def truncate(p,C):
    q=np.asarray(p['quota'],float).copy()
    K=int(np.sum(np.cumsum(q)<=C+1e-10)); q[K:]=0.
    return {'kappa':float(p['kappa']),'reserve':float(p['reserve']),
            'quota':q.tolist(),'K':K}


def source_rows():
    rows=read(REV/'results/final_policy_freeze_v1/final_affected_policies_pre_evaluation.json')['records']
    hard=[r for r in rows if r['task']=='hard_cap']
    paired=[]
    for h in hard:
        c=[r for r in rows if r['task']=='e3_external' and r['cell_id']==h['cell_id']
           and r['root_seed']==h['root_seed'] and r['policy_class']=='RAAP']
        assert len(c)==1
        assert c[0]['fit_seed']==h['fit_seed'] and c[0]['selection_seed']==h['selection_seed']
        paired.append((h,c[0]))
    return sorted(paired,key=lambda hc:(float(hc[0]['rho']),int(hc[0]['root_seed'])))


def select_one(h,c,outdir):
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.splits import market_sample_hash
    from affected_search_refinement import nested_weight_sets, nested_threshold_grids
    from ecr_raap.sla_admission import MARGIN_ONLY
    from final_evaluation_common import evaluate_economic
    cfg=ModelConfig(); lam=6.; gamma=2.; omega=1.
    root=int(h['root_seed']); rho=float(h['rho']); start=time.time()
    path=Path(outdir)/'selected'/f"rho_{rho:+.1f}_root_{root}.json"
    if path.exists(): return read(path)
    fit=sample_markets(800,cfg,rho,int(h['fit_seed']))
    sel=sample_markets(1800,cfg,rho,int(h['selection_seed']))
    fit_hash=market_sample_hash(fit); sel_hash=market_sample_hash(sel)
    # Cross-platform inverse CDF evaluations can change final floating bits.
    # Preserve both hashes and certify numerical parity on independent evaluation;
    # do not claim byte-identical markets when the hashes differ.
    replay_diagnostics=[]
    for source_name,source in [('old_hardcap',h),('old_raap',c)]:
        for split,sample in [('fit',fit),('selection',sel)]:
            replay=evaluate_economic(sample,cfg,behavior(source['final_policy']),lam=lam,gamma=gamma,omega=omega)
            archived=source['final_'+split]
            replay_diagnostics.append({'source':source_name,'split':split,
                **{f'{key}_error':float(replay[key])-float(archived[key]) for key in ('J','R','L')}})
    vg={K:vertices(K,cfg.n_buyers,cfg.capacity,cfg.quota_floor,cfg.quota_cap)
        for K in range(1,cfg.n_buyers+1)}
    weights=nested_weight_sets(0.,1.); wsets={s:set(v) for s,v in weights.items()}
    empty={'kappa':0.,'reserve':1e300,'quota':[0.]*cfg.n_buyers,'K':0,
           'fit_J':0.,'selection_J':0.,'candidate_origin':'no_trade'}
    best={s:dict(empty) for s in (31,61,121)}
    candidate_count=0; raw_count=0
    for kappa in weights[121]:
        fp=prepare_markets(fit,cfg,kappa,gamma)
        sp=prepare_markets(sel,cfg,kappa,gamma)
        grids=nested_threshold_grids(fp.sorted_scores,n_buyers=cfg.n_buyers,
                    eps_design=.04,method='hard_cap',sla=MARGIN_ONLY).as_mapping()
        reserves=grids[121].values
        fr,fl,fa=coefficients(fp,reserves); net=fr-lam*fl
        pool={}
        for K,Q in vg.items():
            obj=net@Q.T
            qi=obj.argmax(axis=1); vals=obj[np.arange(len(reserves)),qi]
            raw_count+=len(reserves)
            for spec in (31,61,121):
                if kappa not in wsets[spec]: continue
                ix=np.searchsorted(reserves,grids[spec].values)
                order=ix[np.argsort(-vals[ix],kind='stable')[:5]]
                for ri in order:
                    if vals[ri]<=0.: continue
                    key=(int(ri),K,int(qi[ri]))
                    pool[key]=min(spec,pool.get(key,121))
        selected_reserves=sorted({k[0] for k in pool})
        sr,sl,sa=coefficients(sp,reserves[selected_reserves])
        mapping={ri:j for j,ri in enumerate(selected_reserves)}
        for (ri,K,qidx),minspec in pool.items():
            q=vg[K][qidx]; row=mapping[ri]
            sj=float((sr[row]-lam*sl[row])@q)
            p={'kappa':float(kappa),'reserve':float(reserves[ri]),'quota':q.tolist(),
               'K':K,'fit_J':float(net[ri]@q),'selection_J':sj,
               'fit_R':float(fr[ri]@q),'fit_L':float(fl[ri]@q),
               'selection_R':float(sr[row]@q),'selection_L':float(sl[row]@q),
               'candidate_origin':f'fit_vertex_{minspec}'}
            for spec in (31,61,121):
                if minspec<=spec and sj>best[spec]['selection_J']+1e-12:
                    best[spec]=p
        candidate_count+=len(pool)
    # Preserve known feasible incumbents, without opening confirmation samples.
    retained=[]
    for tag,p in [('archived_full_positive_hardcap',h['final_policy']),
                  ('archived_raap_truncated',truncate(c['final_policy'],cfg.capacity))]:
        metric=evaluate_economic(sel,cfg,behavior(p),lam=lam,gamma=gamma,omega=omega)
        fm=evaluate_economic(fit,cfg,behavior(p),lam=lam,gamma=gamma,omega=omega)
        q=np.asarray(p['quota'],float)
        cand={'kappa':float(p['kappa']),'reserve':float(p['reserve']),'quota':q.tolist(),
              'K':int(np.sum(q>1e-12)),'fit_J':fm['J'],'selection_J':metric['J'],
              'fit_R':fm['R'],'fit_L':fm['L'],'selection_R':metric['R'],'selection_L':metric['L'],
              'candidate_origin':tag}
        retained.append(cand)
        if cand['selection_J']>best[121]['selection_J']+1e-12: best[121]=cand
    assert best[31]['selection_J']<=best[61]['selection_J']+1e-10
    assert best[61]['selection_J']<=best[121]['selection_J']+1e-10
    result={'root_seed':root,'rho':rho,'cell_id':h['cell_id'],
            'fit_seed':int(h['fit_seed']),'selection_seed':int(h['selection_seed']),
            'fit_hash':fit_hash,'selection_hash':sel_hash,
            'archived_fit_hash':h['fit_hash'],'archived_selection_hash':h['selection_hash'],
            'fit_hash_equal':fit_hash==h['fit_hash'],'selection_hash_equal':sel_hash==h['selection_hash'],
            'source_replay_diagnostics':replay_diagnostics,
            'fit_markets':800,'selection_markets':1800,'precision_policy':best,
            'selected_policy':best[121],'retained_feasible_incumbents':retained,
            'raw_K_reserve_candidates':raw_count,'shortlisted_candidates':candidate_count,
            'seconds':time.time()-start,'evaluation_started':False}
    write(path,result)
    return result


def evaluate_one(h,c,selected,outdir,risk=True):
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.e2_risk import streaming_market_hash,exact_risk_record
    from ecr_raap.intervals import deterministic_seed
    from final_evaluation_common import evaluate_economic
    cfg=ModelConfig(); root=int(h['root_seed']); rho=float(h['rho'])
    plans=pd.read_csv(REV/'protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv')
    plan=plans[(plans.task=='hard_cap')&(plans.root_seed==root)&(plans.rho==rho)].iloc[0]
    samples=sample_markets(int(plan.markets),cfg,rho,int(plan.seed))
    sample_hash=streaming_market_hash(samples)
    policies={'original_raap':c['final_policy'],
              'original_full_positive_hardcap':h['final_policy'],
              'truncated_raap':truncate(c['final_policy'],cfg.capacity),
              'admission_limited_hardcap':selected['selected_policy']}
    archived=pd.read_csv(REV/'results/final_shared_evaluation_v1/economic/economic_results.csv')
    archived=archived[(archived.task=='hard_cap')&(archived.root_seed==root)&(archived.rho==rho)]
    metrics=[]
    max_archive_error=0.
    for name,p in policies.items():
        b=behavior(p)
        m=evaluate_economic(samples,cfg,b,lam=6.,gamma=2.,omega=1.)
        # Original evaluator's admission counts reserve-qualified buyers. With zero
        # tails, use a separate service-recipient count, keeping both quantities.
        prep=prepare_markets(samples,cfg,b['kappa'],2.)
        admitted=prep.sorted_scores>=b['reserve']
        recipients=(admitted&(np.asarray(b['quota'])[None,:]>1e-12)).sum(axis=1)
        row={'root_seed':root,'rho':rho,'mechanism':name,
             'kappa':b['kappa'],'reserve':b['reserve'],'quota_json':json.dumps(b['quota']),
             'K':int(np.sum(np.asarray(b['quota'])>1e-12)),
             'sample_seed':int(plan.seed),'sample_hash':sample_hash,'confirmation_markets':int(plan.markets),
             'mean_service_recipients':float(recipients.mean()),
             **{k:float(v) for k,v in m.items() if k!='loads'}}
        if name.startswith('original_'):
            role='chance_comparator' if name=='original_raap' else 'frozen_policy'
            old=archived[archived.evaluation_role==role].iloc[0]
            row['archived_sample_hash']=old.sample_hash
            row['sample_hash_equal']=sample_hash==old.sample_hash
            error=max(abs(float(row[k])-float(old[k])) for k in ('J','R','L','O_C','mean_commitment','mean_admission'))
            assert error<1e-9,(name,error)
            row['archive_max_abs_error']=error; max_archive_error=max(max_archive_error,error)
        metrics.append(row)
    risk_rows=[]
    if risk:
        rs=int(deterministic_seed(root,'raap-ecr-kcap-v1|risk',f'{rho:+.1f}'))
        risk_samples=sample_markets(50000,cfg,rho,rs)
        for name,p in policies.items():
            score=risk_samples.reliability**float(p['kappa'])*risk_samples.valuation
            ordered=np.sort(score,axis=1)[:,::-1]
            loads=(ordered>=float(p['reserve']))@np.asarray(p['quota'],float)
            rr=exact_risk_record(loads,cfg.capacity,.05,pointwise_confidence=.95,
                                 familywise_alpha=.05,family_size=60)
            risk_rows.append({'root_seed':root,'rho':rho,'mechanism':name,'risk_seed':rs,
                              'sample_hash':streaming_market_hash(risk_samples),
                              'structural_hard_cap':bool(sum(p['quota'])<=cfg.capacity+1e-10),**rr})
    result={'root_seed':root,'rho':rho,'metrics':metrics,'risk':risk_rows,
            'archived_baseline_max_error':max_archive_error}
    write(Path(outdir)/'evaluation'/f'rho_{rho:+.1f}_root_{root}.json',result)
    return result


def worker(package,outdir,h,c,skiprisk):
    initialize(package)
    s=select_one(h,c,outdir)
    e=evaluate_one(h,c,s,outdir,risk=not skiprisk)
    return {'rho':h['rho'],'root_seed':h['root_seed'],'seconds':s['seconds'],
            'K':s['selected_policy']['K'],'metrics':[(x['mechanism'],x['J']) for x in e['metrics']]}


def summarize(outdir):
    outdir=Path(outdir)
    results=[read(p) for p in sorted((outdir/'evaluation').glob('*.json'))]
    if not results:return
    df=pd.DataFrame([r for d in results for r in d['metrics']]); df.to_csv(outdir/'economic_results.csv',index=False)
    risk=pd.DataFrame([r for d in results for r in d['risk']]); risk.to_csv(outdir/'risk_results.csv',index=False)
    chosen=[read(p) for p in sorted((outdir/'selected').glob('*.json'))]
    pd.DataFrame([{'root_seed':x['root_seed'],'rho':x['rho'],'fit_seed':x['fit_seed'],
                  'selection_seed':x['selection_seed'],'fit_hash':x['fit_hash'],'selection_hash':x['selection_hash'],
                  **{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in x['selected_policy'].items()},
                  'selection_J_31':x['precision_policy']['31']['selection_J'],
                  'selection_J_61':x['precision_policy']['61']['selection_J'],
                  'selection_J_121':x['precision_policy']['121']['selection_J'],
                  'shortlisted_candidates':x['shortlisted_candidates']} for x in chosen]).to_csv(outdir/'selected_policies.csv',index=False)
    summary=df.groupby(['rho','mechanism'])[['J','R','L','O_C','mean_admission','mean_service_recipients','mean_commitment','violation_frequency']].mean()
    summary.to_csv(outdir/'economic_summary.csv')
    pairs=[]
    for rho,g in df.groupby('rho'):
        pivot=g.pivot(index='root_seed',columns='mechanism',values='J')
        for lhs,rhs,label in [('admission_limited_hardcap','original_raap','primary'),
                               ('original_raap','original_full_positive_hardcap','archived_comparison'),
                               ('original_raap','truncated_raap','truncation')]:
            delta=pivot[lhs]-pivot[rhs]; rel=100*delta/pivot[rhs]; n=len(delta)
            # Three environments in each explicitly separate comparison family.
            critical=t.ppf(1-.05/(2*3),n-1)
            half=float(critical*delta.std(ddof=1)/math.sqrt(n))
            rhalf=float(critical*rel.std(ddof=1)/math.sqrt(n))
            pairs.append({'family':label,'rho':rho,'left':lhs,'right':rhs,'n':n,
                          'mean_difference':delta.mean(),'ci_lower':delta.mean()-half,'ci_upper':delta.mean()+half,
                          'mean_paired_percent':rel.mean(),'percent_ci_lower':rel.mean()-rhalf,'percent_ci_upper':rel.mean()+rhalf,
                          'confidence_familywise':.95,'family_size':3})
    pd.DataFrame(pairs).to_csv(outdir/'paired_comparisons.csv',index=False)
    print(summary.to_string(),flush=True)
    print(pd.DataFrame(pairs).to_string(index=False),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package','--package-root',dest='package',required=True);ap.add_argument('--out','--output-root',dest='out',required=True)
    ap.add_argument('--workers',type=int,default=3);ap.add_argument('--limit',type=int)
    ap.add_argument('--skip-risk',action='store_true');ap.add_argument('--summarize-only',action='store_true')
    args=ap.parse_args(); initialize(args.package)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if args.summarize_only: summarize(out);return
    pairs=source_rows();pairs=pairs[:args.limit] if args.limit else pairs
    inputs=[REV/'results/final_policy_freeze_v1/final_affected_policies_pre_evaluation.json',
            REV/'protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv',
            REV/'results/final_shared_evaluation_v1/economic/economic_results.csv']
    protocol={'id':'RAAP_ECR_KCAP_20261203_v1','script_sha256':file_sha(__file__),
              'inputs':[{ 'path':str(p.relative_to(PKG)),'sha256':file_sha(p)} for p in inputs],
              'selection':'archived 800 fit / 1800 selection; nested 31/61/121 grids; top five fit reserves per weight and K; retain candidates across stages; no confirmation access',
              'quantity_solver':'complete vertex enumeration for each K; independent HiGHS oracle validation',
              'economic':'archived final 2400-market shared confirmation seeds and DGP; retain regenerated and archived hashes, certify numerical baseline parity without claiming byte identity',
              'risk':'fresh deterministic namespace, 50000 per root/environment; family of 60 RAAP policies; no post-screen exclusions',
              'primary_comparison':'K-hardcap minus original RAAP, 20 paired roots and Bonferroni simultaneous 95% across three environments',
              'new_K_range':[0,16],'run_target_count':len(pairs),'internal_unreported_experiments_included':False}
    write(out/'PROTOCOL.json',protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(worker,str(PKG),str(out),h,c,args.skip_risk) for h,c in pairs]
        for j,f in enumerate(as_completed(futures),1):
            print(json.dumps({'completed':j,'total':len(futures),**f.result()}),flush=True)
    summarize(out)


if __name__=='__main__': main()
