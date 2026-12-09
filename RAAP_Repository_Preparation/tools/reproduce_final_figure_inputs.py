#!/usr/bin/env python3
"""Reconstruct additional v8_final figure inputs from retained records only.

The legacy seven CSV inputs are preserved. This script writes the extra numeric
inputs needed by the current figure layout, without plotting, sampling, or
optimizing policies. The existing reference and institution summary tools
provide the Fig. 4 and Fig. 8 inputs; this script adds the Fig. 3(c) schedule and
Fig. 6 paired statistics. Outputs are always separate from archived inputs.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ENV = {-0.4: 'Conflict', 0.: 'Independent', 0.4: 'Aligned'}


def interval(x):
    x = np.asarray(x, dtype=float)
    assert len(x) == 10 and np.isfinite(x).all()
    m = float(x.mean())
    h = float(t.ppf(.975, 9) * x.std(ddof=1) / np.sqrt(10))
    return dict(mean=m, ci_low=m-h, ci_high=m+h, replications=10)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--output-dir', type=Path)
    a = p.parse_args(); root = a.root.resolve()
    out = (a.output_dir or root/'generated/final_figure_inputs').resolve()
    if out == root or any(out == root/x or root/x in out.parents for x in ('paper_assets','documentation','engine','extensions','experiments','tools','scripts')):
        raise ValueError('Choose a separate output directory')
    out.mkdir(parents=True, exist_ok=True)
    data = root/'extensions/consistency/data'
    d = pd.read_csv(data/'c1_refined121_seed_policy_results.csv')
    rows = d[d.mechanism.eq('RAAP')]
    assert len(rows) == 30 and (rows.groupby('rho').size() == 10).all()
    vectors = np.array([json.loads(x) for x in rows.quota_vector])
    assert vectors.shape == (30,16) and np.allclose(vectors, vectors[0],rtol=0,atol=1e-12)
    assert np.allclose(vectors[0], [3]*3+[2]+[.5]*12,rtol=0,atol=1e-12)
    pd.DataFrame(dict(rank=np.arange(1,17),allowance=vectors[0],cumulative_commitment=vectors[0].cumsum())).to_csv(out/'final_fig3c_rank_allowances.csv',index=False,float_format='%.17g')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run([sys.executable,str(root/'tools/reproduce_reference_records.py'),'--root',str(root),'--output',str(tmp/'reference')],check=True)
        subprocess.run([sys.executable,str(root/'tools/reproduce_institution_records.py'),'--root',str(root),'--output-dir',str(tmp/'institution')],check=True)
        for source, target in [('reference/table4_panel_a.csv','final_fig4a_gains.csv'),('reference/table4_panel_b.csv','final_fig4bc_service_levels.csv'),('institution/table6_paired_intervals.csv','final_fig8ab_paired_differences.csv'),('institution/table6_D6_means.csv','final_fig8cd_regime_means.csv')]:
            (out/target).write_bytes((tmp/source).read_bytes())
    e = pd.read_csv(data/'economic_results.csv')
    e = e[e.task.eq('headline') & e.policy_class.isin(['RAAP','rank_allowance'])]
    b = pd.read_csv(data/'buyer_incidence_seed_level.csv')
    effects, allocation = [], []
    for rho, env in ENV.items():
        x = e[np.isclose(e.rho,rho)]
        assert len(x)==20 and not x.duplicated(['root_seed','policy_class']).any()
        for col in ('sample_hash','sample_seed','sample_group_id'):
            assert (x.groupby('root_seed')[col].nunique()==1).all()
        for metric, col in [('Provider payoff','J'),('Buyer surplus','buyer_surplus'),('Total net value','social_welfare')]:
            piv=x.pivot(index='root_seed',columns='policy_class',values=col)
            effects.append(dict(environment=env,rho=rho,measure=metric,**interval(piv.RAAP-piv.rank_allowance)))
        y = b[np.isclose(b.rho,rho)]
        for q in range(1,5):
            z=y[y.quartile.eq(q)]
            assert len(z)==20 and not z.duplicated(['root_seed','policy_class']).any()
            assert (z.groupby('root_seed').sample_group_id.nunique()==1).all()
            for metric,col in [('Percentage served','admission_rate'),('Allowance share','allowance_share')]:
                piv=z.pivot(index='root_seed',columns='policy_class',values=col)
                allocation.append(dict(environment=env,rho=rho,quartile=q,measure=metric,unit='percentage points',**interval(100*(piv.RAAP-piv.rank_allowance))))
    pd.DataFrame(effects).to_csv(out/'final_fig6a_buyer_payoff_differences.csv',index=False,float_format='%.17g')
    pd.DataFrame(allocation).to_csv(out/'final_fig6b_service_allocation.csv',index=False,float_format='%.17g')
    print('Reconstructed seven additional figure input CSVs; no simulation or policy search.')

if __name__=='__main__': main()
