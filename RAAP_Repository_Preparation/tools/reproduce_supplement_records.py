#!/usr/bin/env python3
"""Reaggregate saved current numerical records without sampling or optimization.

The paired statistics are the existing minimal-computation formulas, with file
I/O separated from the historical sampling/LP code. Frozen CSV inputs are read
only. Every output summary is compared with its archived counterpart.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import t


def mean_ci(values):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean())
    half=float(t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return mean,mean-half,mean+half

def stats(x,prefix):
    x=np.asarray(x,dtype=float);m,l,h=mean_ci(x)
    return {prefix+'_mean':m,prefix+'_ci_low':l,prefix+'_ci_high':h,prefix+'_min':float(x.min()),prefix+'_max':float(x.max())}

def upper_bound(source, OUT):
    df=pd.read_csv(source/'upper_bound_seed_results.csv')
    assert len(df)==180 and not df.duplicated(['root_seed','rho','quota_cap','policy_class']).any()
    assert (df.groupby(['rho','quota_cap','policy_class']).size()==10).all()
    assert (df.groupby(['root_seed','rho']).confirmation_hash.nunique()==1).all()
    assert (df.groupby(['root_seed','rho']).risk_hash.nunique()==1).all()
    assert set(df.confirmation_hash).isdisjoint(set(df.risk_hash))
    assert df.levels.max()<=3
    summaries=[];pairs=[];abilities=[]
    for (rho,cap,name),g in df.groupby(['rho','quota_cap','policy_class']):
        r={'rho':rho,'quota_cap':cap,'policy_class':name,'roots':len(g),'cap_hits':int(g.cap_hit.sum()),'cap_hit_fraction':float(g.cap_hit.mean()),
           'risk_verified_count':int(g.risk_familywise_verified.sum()),'risk_familywise_upper_max':float(g.risk_familywise_upper.max()),'levels_min':int(g.levels.min()),'levels_max':int(g.levels.max())}
        for metric in ('J','R','L','O_C','selection_J','mean_admission','mean_commitment','risk_violation_frequency','kappa'):
            r.update(stats(g[metric],metric))
        summaries.append(r)
    for (rho,name),g in df.groupby(['rho','policy_class']):
        a=g[g.quota_cap==3].set_index('root_seed');b=g[g.quota_cap==6].set_index('root_seed').loc[a.index]
        d=b.J-a.J;rel=100*d/a.J
        r={'rho':rho,'policy_class':name,'roots':len(a),**stats(d,'J_delta'),**stats(rel,'J_change_pct'),
           'positive':int((d>1e-10).sum()),'zero':int((abs(d)<=1e-10).sum()),'negative':int((d<-1e-10).sum()),
           'revenue_change':float((b.R-a.R).mean()),'exposure_cost_change':float((6*(b.L-a.L)).mean()),'excess_cost_change':float((b.O_C-a.O_C).mean())}
        pairs.append(r)
    for (rho,cap),g in df.groupby(['rho','quota_cap']):
        a=g[g.policy_class=='RAAP'].set_index('root_seed')
        for name,label in [('rank_allowance','score_conditioning'),('reputation_uniform','allowance_differentiation')]:
            b=g[g.policy_class==name].set_index('root_seed').loc[a.index];d=a.J-b.J;rel=100*d/b.J
            abilities.append({'rho':rho,'quota_cap':cap,'ability':label,'benchmark':name,'roots':len(a),**stats(d,'J_delta'),**stats(rel,'gain_pct'),
                'positive':int((d>1e-10).sum()),'zero':int((abs(d)<=1e-10).sum()),'negative':int((d<-1e-10).sum()),
                'revenue_delta':float((a.R-b.R).mean()),'exposure_cost_delta':float((6*(a.L-b.L)).mean()),'excess_cost_delta':float((a.O_C-b.O_C).mean())})
    for name,rows in [('upper_bound_summary',summaries),('upper_bound_paired_changes',pairs),('configuration_ability_summary',abilities)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.17g')


def refinements(source, OUT):
    df=pd.read_csv(source/'refinement_independent_seed_results.csv',dtype={'version':str})
    assert len(df)==300
    rows=[]
    for (exp,rho,name),g in df.groupby(['experiment','rho','policy_class']):
        left,right=('61','121') if exp=='outer' else ('current','first_expansion')
        a=g[g.version==left].set_index('root_seed');b=g[g.version==right].set_index('root_seed').loc[a.index]
        rec={'experiment':exp,'rho':rho,'policy_class':name,'roots':len(a),'before':left,'after':right}
        for metric in ('selection_J','confirmation_J'):
            d=b[metric]-a[metric];rel=100*d/a[metric]
            for label,v in [('delta',d),('pct',rel)]:
                avg,lo,hi=mean_ci(v);rec.update({f'{metric}_{label}_mean':avg,f'{metric}_{label}_ci_low':lo,f'{metric}_{label}_ci_high':hi})
            rec.update({f'{metric}_before_mean':float(a[metric].mean()),f'{metric}_after_mean':float(b[metric].mean()),
                f'{metric}_positive':int((d>1e-10).sum()),f'{metric}_zero':int((abs(d)<=1e-10).sum()),f'{metric}_negative':int((d<-1e-10).sum())})
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/'refinement_independent_summary.csv',index=False,float_format='%.17g')
    gain_changes=[]
    for rho,g in df[df.experiment=='outer'].groupby('rho'):
        for benchmark in ('rank_allowance','reputation_uniform','posted_price'):
            values={}
            for version in ('61','121'):
                h=g[g.version==version].pivot(index='root_seed',columns='policy_class',values='confirmation_J')
                values[version]=100*(h.RAAP-h[benchmark])/h[benchmark]
            gain_changes.append({'rho':rho,'benchmark':benchmark,'mean_gain_61_pct':float(values['61'].mean()),
                'mean_gain_121_pct':float(values['121'].mean()),'mean_change_percentage_points':float((values['121']-values['61']).mean())})
    pd.DataFrame(gain_changes).to_csv(OUT/'outer_mechanism_gain_changes.csv',index=False,float_format='%.17g')


def targeted(source, OUT):
    f=pd.read_csv(source/'targeted_241_independent_seed_results.csv',dtype={'version':str})
    assert len(f)==240
    summary=[]
    for group,g in f.groupby('group'):
        a=g[g.version=='121'].set_index('root_seed');b=g[g.version=='241'].set_index('root_seed').loc[a.index]
        rec={**json.loads(group),'roots':len(a)}
        for metric in ('selection_J','confirmation_J'):
            d=b[metric]-a[metric];rel=100*d/a[metric]
            for label,v in [('delta',d),('pct',rel)]:
                avg,lo,hi=mean_ci(v);rec.update({f'{metric}_{label}_mean':avg,f'{metric}_{label}_ci_low':lo,f'{metric}_{label}_ci_high':hi})
            rec.update({f'{metric}_positive':int((d>1e-10).sum()),f'{metric}_zero':int((abs(d)<=1e-10).sum()),f'{metric}_negative':int((d<-1e-10).sum())})
        summary.append(rec)
    pd.DataFrame(summary).to_csv(OUT/'targeted_241_independent_summary.csv',index=False,float_format='%.17g')


def curvature(source, OUT):
    data=pd.read_csv(source/'curvature_current_seed_results.csv')
    summary=[]
    for gamma,g in data.groupby('true_gamma'):
        mean,low,high=mean_ci(g.relative_pct)
        summary.append({'design_gamma':2.,'true_gamma':gamma,'repetitions':len(g),
                        'mean_pct':mean,'lo_pct':low,'hi_pct':high,
                        'design_kappa':g.design_kappa.mean(),'true_kappa':g.true_kappa.mean()})
    pd.DataFrame(summary).to_csv(OUT/'curvature_current_summary.csv',index=False,float_format='%.17g')


def verify(output, archived, keys):
    a=pd.read_csv(output).sort_values(keys).reset_index(drop=True)
    b=pd.read_csv(archived).sort_values(keys).reset_index(drop=True)
    assert set(a.columns)==set(b.columns),(output.name,'columns differ')
    b=b[a.columns]
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=2e-12,atol=2e-10)
    numeric=a.select_dtypes(include='number').columns
    delta=(a[numeric]-b[numeric]).abs().to_numpy(dtype=float)
    finite=delta[np.isfinite(delta)]
    return {'file':output.name,'rows':len(a),'numeric_columns':len(numeric),
            'maximum_absolute_difference':float(finite.max()) if finite.size else 0.,
            'status':'PASS'}


def current_menu(root, output):
    """Rebuild the current menu overlay while preserving historical inputs."""
    archived = root/'extensions/menu_posted_inclusion'
    target = output/'menu_posted_inclusion'
    subprocess.run([sys.executable, str(archived/'reproduce_menu_inclusion.py'),
                    '--root', str(root), '--output', str(target)],
                   check=True, capture_output=True, text=True)
    specs = {
        'corrected_menu_seed_results.csv': ['root_seed','rho'],
        'corrected_menu_summary.csv': ['rho'],
        'corrected_headline_economic_results.csv': ['evaluation_id'],
        'corrected_headline_risk_results.csv': ['target_id'],
        'corrected_headline_risk_summary.csv': ['policy_class'],
        'corrected_headline_policy_slots.csv': ['target_id'],
        'selection_checks.csv': ['root_seed','rho'],
        'posted_boundary_checks.csv': ['root_seed','rho'],
    }
    checks = [verify(target/name, archived/name, keys)
              for name,keys in specs.items()]
    receipt = json.loads((target/'validation.json').read_text())
    assert receipt['status']=='PASS' and receipt['source_files_unchanged']
    assert receipt['new_market_samples']==receipt['new_policy_searches']==0
    # Compare scientific outputs; historical report files are not release inputs.
    names = list(specs)+['corrected_menu_policies.json']
    byte_matches = {name: hashlib.sha256((target/name).read_bytes()).hexdigest()
                   == hashlib.sha256((archived/name).read_bytes()).hexdigest()
                   for name in names}
    return {'status':'PASS', 'mode':'saved_candidate_inclusion_and_record_reuse',
            'new_market_samples':0, 'new_policy_searches':0,
            'menu_replacements':receipt['replaced_menu_policies'],
            'headline_risk_passes':receipt['headline_corrected_passes'],
            'checks':checks, 'regenerated_files_byte_identical':byte_matches}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    out=(args.output or root/'output/summaries').resolve()
    minimal=root/'extensions/minimal_compute'
    consistency=root/'extensions/consistency/data'
    if not consistency.is_dir():
        consistency=root/'extensions/consistency/supporting_materials/data'
    # The source archives stay immutable even if an output path is mistyped.
    for source in (minimal,consistency,root/'extensions/menu_posted_inclusion'):
        if out==source.resolve() or source.resolve() in out.parents:
            raise ValueError('Choose an output directory outside archived input directories')
    out.mkdir(parents=True,exist_ok=True)
    upper_bound(minimal,out)
    refinements(minimal,out)
    targeted(minimal,out)
    curvature(consistency,out)
    specs={
        'upper_bound_summary.csv': ['rho','quota_cap','policy_class'],
        'upper_bound_paired_changes.csv': ['rho','policy_class'],
        'configuration_ability_summary.csv': ['rho','quota_cap','ability'],
        'refinement_independent_summary.csv': ['experiment','rho','policy_class'],
        'outer_mechanism_gain_changes.csv': ['rho','benchmark'],
        'targeted_241_independent_summary.csv': ['target_task','rho','tau','lambda','policy_class','sla_method'],
    }
    checks=[verify(out/name,minimal/name,keys) for name,keys in specs.items()]
    checks.append(verify(out/'curvature_current_summary.csv',consistency/'curvature_current_summary.csv',['true_gamma']))
    menu = current_menu(root,out)
    receipt={'status':'PASS','mode':'saved_csv_reaggregation','new_market_samples':0,
             'new_policy_searches':0,'lp_solves':0,'checks':checks,
             'current_menu_inclusion':menu}
    (out/'summary_validation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
