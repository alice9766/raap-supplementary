"""Cross-check the new quota vertex optimizer and zero-tail payments."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import run_k_cap as kcap

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package-root',required=True);ap.add_argument('--output-root',required=True)
    args=ap.parse_args();kcap.initialize(args.package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.mechanism import prepare_markets,per_market_payment_coefficients,layered_critical_payment,allocation_integral_payment,exact_allocation
    rng=np.random.default_rng(202612030101)
    lp_cases=[]
    for n,reps in ((8,6),(16,10),(32,4)):
        for K in range(1,n+1):
            for rep in range(reps):
                lo=.5;up=3.;C=float(K*lo+rng.uniform(0,1)*(K*up-K*lo))
                if rep==0:C=min(.75*n,K*up)
                if C<K*lo: C=K*lo
                qv=kcap.vertices(K,n,C,lo,up);c=rng.normal(0,4,n)
                selected=qv[int(np.argmax(qv@c))]
                A=np.zeros((K,K));A[0]=1.
                for j in range(1,K):A[j,j]=1.;A[j,j-1]=-1.
                b=np.zeros(K);b[0]=C
                sol=linprog(-c[:K],A_ub=A,b_ub=b,bounds=[(lo,up)]*K,method='highs')
                assert sol.success
                err=abs(float(selected@c)+float(sol.fun))
                assert err<1e-8,(n,K,C,err)
                assert np.sum(selected)<=C+1e-10
                assert np.all(selected[:K]>=lo-1e-10) and np.all(selected[K:]==0.)
                assert np.all(np.diff(selected)<=1e-10)
                lp_cases.append({'n':n,'K':K,'capacity':C,'objective_gap':err})
    cfg=ModelConfig();sample=sample_markets(160,cfg,-.4,2026120302)
    payment_error=0.;revenue_error=0.;max_regret=0.;min_utility=0.;checks=0;monotone_checks=0
    for m in range(sample.markets):
        kap=float(rng.uniform(0,1));K=int(rng.integers(1,17));C=max(K*.5,12.)
        vertices=kcap.vertices(K,16,C,.5,3.)
        q=vertices[int(rng.integers(len(vertices)))]
        reserve=float(rng.uniform(0,8))
        vals=sample.valuation[m];rel=sample.reliability[m];scores=rel**kap*vals
        payments=[]
        for i in range(16):
            rivals=np.delete(scores,i);v=float(vals[i]);e=float(rel[i])
            p=layered_critical_payment(v,e,kap,rivals,q,reserve)
            integral=allocation_integral_payment(v,e,kap,rivals,q,reserve)
            payment_error=max(payment_error,abs(p-integral));payments.append(p)
            truthful=v*exact_allocation(v,e,kap,rivals,q,reserve)-p
            min_utility=min(min_utility,truthful)
            cuts=np.maximum(reserve,rivals)/(e**kap)
            reports=np.unique(np.concatenate(([0.,v,.5*v,2*v],cuts*(1-1e-9),cuts*(1+1e-9))))
            allocations=[]
            for b in np.sort(reports):
                x=exact_allocation(float(b),e,kap,rivals,q,reserve)
                pb=layered_critical_payment(float(b),e,kap,rivals,q,reserve)
                regret=v*x-pb-truthful
                max_regret=max(max_regret,regret);checks+=1;allocations.append(x)
            assert np.all(np.diff(allocations)>=-1e-12)
            monotone_checks+=1
        from dataclasses import replace
        one=replace(sample,reliability=sample.reliability[m:m+1],valuation=sample.valuation[m:m+1])
        prep=prepare_markets(one,cfg,kap,2.)
        revenue=float((per_market_payment_coefficients(prep,reserve)@q)[0])
        revenue_error=max(revenue_error,abs(revenue-sum(payments)))
    assert payment_error<1e-9 and revenue_error<1e-9 and max_regret<1e-9 and min_utility>-1e-9
    out=Path(args.output_root);out.mkdir(parents=True,exist_ok=True)
    import pandas as pd
    pd.DataFrame(lp_cases).to_csv(out/'lp_oracle_cases.csv',index=False)
    result={'lp_oracle_cases':len(lp_cases),'lp_max_objective_gap':max(x['objective_gap'] for x in lp_cases),
            'payment_integral_checks':monotone_checks,'misreport_utility_checks':checks,
            'payment_integral_max_abs_error':payment_error,'coefficient_vs_individual_payment_max_abs_error':revenue_error,
            'max_positive_misreport_regret':max_regret,'minimum_truthful_utility':min_utility,
            'interpretation':'Cross-checks supplement the analytic proof; random cases do not themselves prove DSIC.'}
    kcap.write(out/'solver_payment_verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
