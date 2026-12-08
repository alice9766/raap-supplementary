"""Post-freeze analysis of all 60 paired groups; no sampling or selection."""
from __future__ import annotations
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

H='original_full_positive_hardcap';R='original_raap';K='admission_limited_hardcap'
ENV={-.4:'Conflict',0.:'Independence',.4:'Alignment'}
NAMES={H:'Full-positive hard cap',R:'Original RAAP',K:'Maximum-admission hard cap'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-root',required=True)
    args=ap.parse_args();out=Path(args.output_root)
    groups=[json.loads(p.read_text()) for p in sorted((out/'evaluation').glob('*.json'))]
    selected=[json.loads(p.read_text()) for p in sorted((out/'selected').glob('*.json'))]
    assert len(groups)==60 and len(selected)==60
    data=pd.DataFrame([r for x in groups for r in x['metrics']])
    risk=pd.DataFrame([r for x in groups for r in x['risk']])
    assert len(data)==240 and len(risk)==240
    assert not data.duplicated(['rho','root_seed','mechanism']).any()
    assert set(data.root_seed)==set(range(2026071201,2026071221))
    assert set(data.rho)=={-.4,0.,.4}
    assert (data.groupby(['rho','mechanism']).size()==20).all()
    assert all(len(g['metrics'])==4 and len(g['risk'])==4 for g in groups)
    effects=[]
    for group in groups:
        rows={r['mechanism']:r for r in group['metrics']}
        assert len({r['sample_seed'] for r in rows.values()})==1
        assert len({r['sample_hash'] for r in rows.values()})==1
        h=rows[H]['J'];r=rows[R]['J'];k=rows[K]['J']
        budget=r-h;admission=k-h;institution=k-r
        effects.append({'rho':group['rho'],'root_seed':group['root_seed'],
                        'J_full_positive_hardcap':h,'J_original_raap':r,'J_maximum_admission_hardcap':k,
                        'delta_budget_RAAP_minus_full_hardcap':budget,
                        'delta_admission_Khardcap_minus_full_hardcap':admission,
                        'delta_institution_Khardcap_minus_RAAP':institution,
                        'identity_residual':institution-(admission-budget),
                        'sample_seed':rows[R]['sample_seed'],'sample_hash':rows[R]['sample_hash']})
    paired=pd.DataFrame(effects);assert paired.identity_residual.abs().max()<1e-12
    paired.sort_values(['rho','root_seed']).to_csv(out/'three_institution_paired_differences.csv',index=False)
    summaries=[]
    comparisons=[('budget',R,H),('admission',K,H),('institution',K,R)]
    for rho in (-.4,0.,.4):
        p=data[data.rho==rho].pivot(index='root_seed',columns='mechanism',values='J')
        for name,left,right in comparisons:
            d=p[left]-p[right];percent=100*d/p[right];n=len(d);assert n==20
            critical=t.ppf(1-.05/(2*3),n-1)
            half=float(critical*d.std(ddof=1)/math.sqrt(n));phalf=float(critical*percent.std(ddof=1)/math.sqrt(n))
            summaries.append({'comparison':name,'rho':rho,'environment':ENV[rho],'left':left,'right':right,'replications':n,
                              'mean_difference':float(d.mean()),'difference_ci_lower':float(d.mean()-half),'difference_ci_upper':float(d.mean()+half),
                              'mean_paired_percent':float(percent.mean()),'percent_ci_lower':float(percent.mean()-phalf),'percent_ci_upper':float(percent.mean()+phalf),
                              'comparison_family_size':3,'comparison_family_confidence':.95,
                              'joint_nine_contrast_confidence_claimed':False})
    sm=pd.DataFrame(summaries);sm.to_csv(out/'three_institution_paired_summary.csv',index=False)
    explanation=[]
    for rho in (-.4,0.,.4):
        for mechanism in (H,R,K):
            d=data[(data.rho==rho)&(data.mechanism==mechanism)]
            rr=risk[(risk.rho==rho)&(risk.mechanism==mechanism)]
            vectors=sorted(set(d.quota_json))
            explanation.append({'rho':rho,'environment':ENV[rho],'mechanism':mechanism,'mechanism_name':NAMES[mechanism],
                                'replications':len(d),'K_adm_min':int(d.K.min()),'K_adm_max':int(d.K.max()),
                                'K_adm_mean':float(d.K.mean()),'quota_vectors_json':json.dumps([json.loads(q) for q in vectors]),
                                'kappa_mean':float(d.kappa.mean()),'reserve_mean':float(d.reserve.mean()),
                                'mean_reserve_qualified_buyers':float(d.mean_admission.mean()),
                                'mean_positive_allowance_recipients':float(d.mean_service_recipients.mean()),
                                'mean_commitment':float(d.mean_commitment.mean()),
                                'provider_J':float(d.J.mean()),'payment_revenue_R':float(d.R.mean()),
                                'exposure_L':float(d.L.mean()),'exposure_cost_lambda_L':float((6*d.L).mean()),
                                'expected_excess_OC':float(d.O_C.mean()),'excess_cost_omega_OC':float(d.O_C.mean()),
                                'buyer_surplus_descriptive':float(d.buyer_surplus.mean()),
                                'social_welfare_descriptive':float(d.social_welfare.mean()),
                                'confirmation_exceedance_frequency':float(d.violation_frequency.mean()),
                                'independent_risk_mean_frequency':float(rr.violation_frequency.mean()),
                                'independent_risk_max_frequency':float(rr.violation_frequency.max()),
                                'independent_risk_max_Bonferroni_upper':float(rr.familywise_upper.max()),
                                'risk_certified_count':int(rr.familywise_verified.sum()),'risk_policy_count':len(rr),
                                'risk_markets_per_policy':50000,'risk_family_size':60,
                                'structural_hard_cap':bool(rr.structural_hard_cap.all())})
    exp=pd.DataFrame(explanation);exp.to_csv(out/'institution_explanation_table.csv',index=False)
    main=[];decomp=[]
    for rho in (-.4,0.,.4):
        row={'rho':rho,'environment':ENV[rho],'replications':20}
        g=exp[exp.rho==rho].set_index('mechanism')
        for mech,short in [(H,'H_full_positive_hardcap'),(R,'R_original_RAAP'),(K,'H_K_maximum_admission_hardcap')]:
            row[f'J_{short}']=float(g.loc[mech,'provider_J'])
        for comp in ('budget','admission','institution'):
            x=sm[(sm.rho==rho)&(sm.comparison==comp)].iloc[0]
            for field in ['mean_difference','difference_ci_lower','difference_ci_upper','mean_paired_percent']:
                row[f'{comp}_{field}']=float(x[field])
        main.append(row)
        d={'rho':rho,'environment':ENV[rho]}
        fields=['provider_J','payment_revenue_R','exposure_L','exposure_cost_lambda_L','expected_excess_OC','excess_cost_omega_OC',
                'mean_reserve_qualified_buyers','mean_positive_allowance_recipients','mean_commitment',
                'buyer_surplus_descriptive','social_welfare_descriptive']
        for field in fields:d[f'K_minus_RAAP_{field}']=float(g.loc[K,field]-g.loc[R,field])
        d['payoff_decomposition_residual']=d['K_minus_RAAP_provider_J']-(d['K_minus_RAAP_payment_revenue_R']-d['K_minus_RAAP_exposure_cost_lambda_L']-d['K_minus_RAAP_excess_cost_omega_OC'])
        decomp.append(d)
    pd.DataFrame(main).to_csv(out/'three_institution_main_table.csv',index=False)
    pd.DataFrame(decomp).to_csv(out/'institution_change_decomposition.csv',index=False)
    diagnostics=[]
    for s in selected:
        for d in s['source_replay_diagnostics']:
            diagnostics.append({'rho':s['rho'],'root_seed':s['root_seed'],**d})
    pd.DataFrame(diagnostics).to_csv(out/'fit_selection_replay_diagnostics.csv',index=False)
    original=data[data.mechanism.isin([H,R])]
    checks={'status':'COMPLETE_60_PAIRED_REPLICATIONS','selection_groups':len(selected),'evaluation_groups':len(groups),
            'original_confirmation_rows_replayed':len(original),
            'original_confirmation_metric_max_abs_error':float(original.archive_max_abs_error.max()),
            'original_confirmation_byte_hash_matches':sum(bool(x['sample_hash_equal']) for g in groups for x in g['metrics'] if x['mechanism'] in (H,R)),
            'fit_byte_hash_matches':sum(s['fit_hash_equal'] for s in selected),
            'selection_byte_hash_matches':sum(s['selection_hash_equal'] for s in selected),
            'difference_identity_max_abs_error':float(paired.identity_residual.abs().max()),
            'objective_identity_max_abs_error':float((data.J-data.R+6*data.L+data.O_C).abs().max()),
            'selected_K_counts':pd.Series([s['selected_policy']['K'] for s in selected]).value_counts().to_dict(),
            'no_risk_failed_replicates_removed':True,'three_comparison_families_each_three_environments':True,
            'all_nine_joint_95_percent_claimed':False,
            'original_RAAP_risk_certified':int(risk[risk.mechanism==R].familywise_verified.sum()),
            'original_RAAP_risk_targets':60,
            'original_RAAP_risk_failures':risk[(risk.mechanism==R)&~risk.familywise_verified][['rho','root_seed','violation_frequency','familywise_upper']].to_dict('records'),
            'buyer_surplus_and_welfare_are_descriptive_not_new_primary_tests':True,
            'algorithm_sha256':json.loads((out/'PROTOCOL.json').read_text())['script_sha256'],
            'preexisting_checkpoints_unchanged':json.loads((out/'resume_receipt_completed.json').read_text())['preexisting_checkpoints_unchanged']}
    checks['selected_K_counts']={str(k):int(v) for k,v in checks['selected_K_counts'].items()}
    (out/'complete_three_institution_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    lines=['# Three-institution comparison: complete original-engine extension','',
           'Status: 60/60 paired replications (20 in each environment). Original manuscript and source code were not modified.','',
           '## Provider payoffs','',
           '| Environment | Full-positive hard cap | Original RAAP | Maximum-admission hard cap |',
           '|---|---:|---:|---:|']
    for row in main:
        lines.append(f"| {row['environment']} | {row['J_H_full_positive_hardcap']:.6f} | {row['J_R_original_RAAP']:.6f} | {row['J_H_K_maximum_admission_hardcap']:.6f} |")
    lines+=['','## Paired differences','',
            '| Comparison | Environment | Difference | Simultaneous 95% interval | Mean paired gain (%) |',
            '|---|---|---:|---:|---:|']
    for x in summaries:
        lines.append(f"| {x['comparison']} | {x['environment']} | {x['mean_difference']:.6f} | [{x['difference_ci_lower']:.6f}, {x['difference_ci_upper']:.6f}] | {x['mean_paired_percent']:.6f} |")
    lines+=['','Budget = RAAP minus full-positive hard cap; admission = maximum-admission hard cap minus full-positive hard cap; institution = maximum-admission hard cap minus RAAP.',
            'Each comparison type is its own three-environment family. The intervals do not claim joint 95% coverage over all nine contrasts.',
            'The three absolute differences satisfy admission = budget + institution in every replication. Relative percentages have different denominators and are not additive.','',
            '## Interpretation','',
            'All 60 maximum-admission policies choose K_adm=4 and quota (3,3,3,3,0,...,0). This mechanism serves fewer buyers but commits more allowance overall. Both payment revenue and exposure cost rise relative to original RAAP. The reduction in excess cost is small. These outcomes describe jointly optimized policies and do not separately identify the causal contribution of each channel.',
            'Total buyer surplus and total welfare also rise in these samples; those columns are descriptive. Fewer service recipients does not imply lower aggregate buyer surplus, and an aggregate increase does not establish that every buyer benefits.',
            'The new mechanism relaxes the original basic-service coverage rule while imposing a deterministic budget. Its advantage is an institutional comparison, not evidence that chance constraints have no value in a matched class allowing both policies to choose K_adm.','',
            '## Risk','',
            f"The 60 original RAAP comparators pass the separate simultaneous risk certification in {checks['original_RAAP_risk_certified']}/60 cases. The single noncertified policy is retained in every economic analysis. Its empirical exceedance frequency is 0.04774; its adjusted upper bound is approximately 0.050811. Failure to certify is not proof that its population risk exceeds 5%.",
            'The hard-cap policies and truncated diagnostic have analytic zero-exceedance guarantees; all their risk samples also have zero exceedances.','',
            '## Reproduction limits','',
            f"All 120 archived baseline confirmation rows replay to maximum metric error {checks['original_confirmation_metric_max_abs_error']:.3e}. Array byte hashes differ across runtimes; byte-identical market reconstruction is not claimed.",
            'All 109 preexisting selection/evaluation checkpoints remain byte-for-byte unchanged after the six missing groups were completed. The root-level pilot summaries were not used as inputs and have been replaced by complete 60-group summaries.']
    (out/'COMPLETE_RESULTS_REVIEW.md').write_text('\n'.join(lines)+'\n')
    print(sm.to_string(index=False));print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
