"""Check K_adm=n equivalence without equating different outer search procedures."""
from __future__ import annotations
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import run_k_cap as ext

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package-root',required=True);ap.add_argument('--output-root',required=True)
    args=ap.parse_args();ext.initialize(args.package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.mechanism import prepare_markets,per_market_payment_coefficients
    from ecr_raap.hard_cap import solve_hard_cap,solve_hard_cap_generic
    cfg=ModelConfig();Q=ext.vertices(cfg.n_buyers,cfg.n_buyers,cfg.capacity,cfg.quota_floor,cfg.quota_cap)
    pairs=ext.source_rows();records=[];lp_records=[];rng=np.random.default_rng(202612030917)
    def audit_lp(net,origin,root=None,rho=None):
        native=solve_hard_cap(net,cfg);oracle=solve_hard_cap_generic(net,cfg)
        assert native['status'] in ('optimal','floor_only') and oracle['status']=='optimal'
        qnew=Q[int(np.argmax(Q@net))];qnative=np.asarray(native['quota']);qoracle=np.asarray(oracle['quota'])
        error=max(abs(float(net@qnew-net@qnative)),abs(float(net@qnew-net@qoracle)))
        assert error<1e-9
        lp_records.append({'origin':origin,'root_seed':root,'rho':rho,'max_value_gap':error,
                           'quota_vector_gap_to_native':float(np.max(np.abs(qnew-qnative))),
                           'new_value':float(net@qnew),'native_value':float(net@qnative),'oracle_value':float(net@qoracle)})
    for h,c in pairs:
        p=h['final_policy'];root=int(h['root_seed']);rho=float(h['rho'])
        sample=sample_markets(800,cfg,rho,int(h['fit_seed']))
        prepared=prepare_markets(sample,cfg,float(p['kappa']),2.)
        reserve=float(p['reserve']);q=np.asarray(p['quota'],float)
        R,L,A=ext.coefficients(prepared,[reserve]);audit_lp(R[0]-6*L[0],'archived_outer_coordinates',root,rho)
        # Explicit global stable ranking handles ties consistently with the source.
        admitted=prepared.sorted_scores>=reserve
        old_allocation=admitted*q[None,:]
        capped_allocation=admitted*(np.arange(cfg.n_buyers)<cfg.n_buyers)[None,:]*q[None,:]
        increments=q-np.r_[q[1:],0.]
        thresholds=np.maximum(reserve,np.c_[prepared.sorted_scores[:,1:],np.zeros(sample.markets)])
        individual=admitted*prepared.sorted_inverse_scale*np.cumsum((increments*thresholds)[:,::-1],axis=1)[:,::-1]
        coefficient_revenue=per_market_payment_coefficients(prepared,reserve)@q
        payment_error=float(np.max(np.abs(individual.sum(axis=1)-coefficient_revenue)))
        allocation_error=float(np.max(np.abs(old_allocation-capped_allocation)))
        recipients=(capped_allocation>0).sum(axis=1)
        count_error=int(np.max(np.abs(recipients-admitted.sum(axis=1))))
        assert allocation_error==0 and count_error==0 and payment_error<1e-9
        records.append({'root_seed':root,'rho':rho,'K_adm':cfg.n_buyers,'markets':sample.markets,
                        'max_allocation_error':allocation_error,'max_total_payment_error':payment_error,
                        'max_service_count_error':count_error,'quota_sum':float(q.sum()),
                        'archived_quota_feasible_in_K_equals_n':bool(q.min()>=cfg.quota_floor-1e-10 and q.max()<=cfg.quota_cap+1e-10 and q.sum()<=cfg.capacity+1e-10)})
    for i in range(64):audit_lp(rng.normal(size=cfg.n_buyers),'random_objective')
    out=Path(args.output_root);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(out/'K_equals_n_mechanism_checks.csv',index=False)
    pd.DataFrame(lp_records).to_csv(out/'K_equals_n_LP_checks.csv',index=False)
    summary={'passed':True,'archived_policies_checked':len(records),'market_profiles_checked':sum(r['markets'] for r in records),
             'LP_checks':len(lp_records),'LP_max_value_error':max(r['max_value_gap'] for r in lp_records),
             'allocation_max_error':max(r['max_allocation_error'] for r in records),
             'aggregate_payment_max_error':max(r['max_total_payment_error'] for r in records),
             'service_count_max_error':max(r['max_service_count_error'] for r in records),
             'scope':'At K_adm=n, the feasible allowance LP, allocation and critical-payment rules coincide with the archived full-positive hard cap for the same outer parameters and allowance vector.',
             'not_claimed':'The enlarged finite candidate search must select exactly the same outer policy as the earlier search. Multiple LP optima can also have different vectors.'}
    ext.write(out/'K_equals_n_verification.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
