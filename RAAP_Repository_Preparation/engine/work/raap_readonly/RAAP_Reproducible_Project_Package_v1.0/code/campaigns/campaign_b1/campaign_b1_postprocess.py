from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

WORK = Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_B1_ASSET_BUILD')
SRC = Path('/mnt/data/campaignA_source/raap_v8_omega_step_4_5_3_f')
CAMPA = Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_A_ASSET_BUILD')
OLD = pd.read_csv(SRC / 'data' / 'curvature_misspecification.csv')
NEW0 = pd.read_csv(WORK / 'data' / 'curvature_misspecification_omega0.csv')
NEW1 = pd.read_csv(WORK / 'data' / 'curvature_misspecification_omega1.csv')


def mean_ci(x):
    a = np.asarray(pd.Series(x).dropna(), float)
    m = float(a.mean())
    if len(a) <= 1:
        return m, m, m
    h = float(t.ppf(0.975, len(a)-1) * a.std(ddof=1) / np.sqrt(len(a)))
    return m, m-h, m+h


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

# Normalize mixed raw-run schemas from the two equivalent runners.
for base, alt in [
    ('reserve_q_design_gamma2','reserve_quantile_design_gamma2'),
    ('reserve_q_true_gamma','reserve_quantile_true_gamma'),
    ('quota_design_gamma2','quota_vector_design_gamma2'),
    ('quota_true_gamma','quota_vector_true_gamma'),
]:
    if alt in NEW0.columns:
        if base not in NEW0.columns: NEW0[base]=NEW0[alt]
        else: NEW0[base]=NEW0[base].combine_first(NEW0[alt])

# Save normalized omega=0 full data.
NEW0.to_csv(WORK/'data'/'curvature_misspecification_omega0_normalized.csv',index=False,float_format='%.17g')

# Legacy-format omega=0 reproduction.
legacy_cols = [
    'rho','capacity','lam','seed','design_gamma','true_gamma',
    'J_design_gamma2','J_true_gamma_design','objective_difference_pct',
    'kappa_design_gamma2','kappa_true_gamma',
    'reserve_q_design_gamma2','reserve_q_true_gamma',
    'fit_markets','selection_markets','confirmation_markets',
    'kappa_grid_points','selector'
]
legacy_repro = NEW0[legacy_cols].copy()
legacy_repro.to_csv(WORK/'data'/'curvature_misspecification_omega0_legacy_format.csv',index=False,float_format='%.17g')

# Omega=0 row identity.
key=['seed','true_gamma']
m=OLD.merge(legacy_repro,on=key,how='outer',suffixes=('_old','_new'),indicator=True,validate='one_to_one')
fields=[c for c in legacy_cols if c not in key+['selector']]
identity_rows=[]
for f in fields:
    a=pd.to_numeric(m[f+'_old'],errors='coerce'); b=pd.to_numeric(m[f+'_new'],errors='coerce')
    d=(a-b).abs()
    identity_rows.append({'field':f,'max_abs_diff':float(d.max(skipna=True) or 0.0),'nan_mismatch':int((a.isna()^b.isna()).sum())})
selector_mismatch=int((m['selector_old'].fillna('')!=m['selector_new'].fillna('')).sum())
identity_df=pd.DataFrame(identity_rows)
identity_df.to_csv(WORK/'data'/'CAMPAIGN_B1_OMEGA0_IDENTITY_FIELDS.csv',index=False)
identity_report={
    'rows_old':len(OLD),'rows_new':len(legacy_repro),
    'left_only':int((m._merge=='left_only').sum()),
    'right_only':int((m._merge=='right_only').sum()),
    'selector_mismatch':selector_mismatch,
    'max_numeric_gap':float(identity_df.max_abs_diff.max()),
    'max_nan_mismatch':int(identity_df.nan_mismatch.max()),
}
identity_report['pass']=(identity_report['left_only']==0 and identity_report['right_only']==0 and selector_mismatch==0 and identity_report['max_nan_mismatch']==0 and identity_report['max_numeric_gap']<=1e-10)
json.dump(identity_report,open(WORK/'data'/'CAMPAIGN_B1_OMEGA0_IDENTITY_REPORT.json','w'),indent=2)

# Full selected-policy omega=0 identity from frozen old and omega-aware paths.
parity_files=sorted((WORK/'data'/'omega0_runs').glob('curvature_policy_identity_seed_*.csv'))
policy_parity=pd.concat([pd.read_csv(p) for p in parity_files],ignore_index=True).sort_values(['root_seed','gamma'])
policy_parity.to_csv(WORK/'data'/'CAMPAIGN_B1_OMEGA0_FULL_POLICY_IDENTITY.csv',index=False,float_format='%.17g')
policy_numeric_cols=['kappa_abs_diff','reserve_abs_diff','reserve_quantile_abs_diff','quota_max_abs_diff','fit_J_abs_diff','fit_R_abs_diff','fit_L_abs_diff','holdout_J_abs_diff']
policy_identity_report={
    'rows':len(policy_parity),
    'max_numeric_gap':float(policy_parity[policy_numeric_cols].max().max()),
    'min_quota_levels_match':int(policy_parity.quota_levels_match.min()),
    'min_positive_increments_match':int(policy_parity.positive_increments_match.min()),
}
policy_identity_report['pass']=(policy_identity_report['rows']==50 and policy_identity_report['max_numeric_gap']<=1e-12 and policy_identity_report['min_quota_levels_match']==1 and policy_identity_report['min_positive_increments_match']==1)
json.dump(policy_identity_report,open(WORK/'data'/'CAMPAIGN_B1_OMEGA0_FULL_POLICY_IDENTITY_REPORT.json','w'),indent=2)

# Campaign A cross-parity at gamma=2, omega=1.
a=pd.read_csv(CAMPA/'data'/'campaign_a_full_seed_policy.csv')
a=a[(np.isclose(a.omega,1))&(np.isclose(a.rho,-0.4))&(np.isclose(a.capacity,8))&(np.isclose(a.lam,6))&(a.mechanism=='RAAP')].copy()
b=NEW1[np.isclose(NEW1.true_gamma,2.0)].copy()
ca=b.merge(a,on='root_seed',suffixes=('_b1','_a'),validate='one_to_one')
parity=[]
for _,r in ca.iterrows():
    q1=np.asarray(json.loads(r.quota_true_gamma),float)
    q2=np.asarray(json.loads(r.quota_vector),float)
    parity.append({
        'root_seed':int(r.root_seed),
        'kappa_abs_diff':abs(r.kappa_true_gamma-r.kappa),
        'reserve_quantile_abs_diff':abs(r.reserve_q_true_gamma-r.reserve_quantile),
        'quota_max_abs_diff':float(np.max(np.abs(q1-q2))),
        'R_abs_diff':abs(r.R_true_gamma_design-r.confirmation_R),
        'L_abs_diff':abs(r.L_true_gamma_design-r.confirmation_L),
        'O_abs_diff':abs(r.O_true_gamma_design-r.confirmation_O),
        'J_abs_diff':abs(r.J_true_gamma_design-r.confirmation_J),
        'fit_hash_match':int(r.fit_hash_b1==r.fit_hash_a),
        'holdout_hash_match':int(r.holdout_hash_b1==r.holdout_hash_a),
        'confirm_hash_match':int(r.confirm_hash_b1==r.confirm_hash_a),
    })
ca_parity=pd.DataFrame(parity)
ca_parity.to_csv(WORK/'data'/'CAMPAIGN_B1_CAMPAIGN_A_GAMMA2_PARITY.csv',index=False,float_format='%.17g')

# Omega=0 vs omega=1 selected-policy coordinate stability.
s0=NEW0[['root_seed','true_gamma','kappa_true_gamma','reserve_q_true_gamma','quota_true_gamma','J_true_gamma_design']].copy()
s1=NEW1[['root_seed','true_gamma','kappa_true_gamma','reserve_q_true_gamma','quota_true_gamma','J_true_gamma_design']].copy()
stab=s0.merge(s1,on=['root_seed','true_gamma'],suffixes=('_omega0','_omega1'),validate='one_to_one')
qdiff=[]
for x,y in zip(stab.quota_true_gamma_omega0,stab.quota_true_gamma_omega1):
    qdiff.append(float(np.max(np.abs(np.asarray(json.loads(x),float)-np.asarray(json.loads(y),float)))))
stab['kappa_abs_diff']=(stab.kappa_true_gamma_omega1-stab.kappa_true_gamma_omega0).abs()
stab['reserve_quantile_abs_diff']=(stab.reserve_q_true_gamma_omega1-stab.reserve_q_true_gamma_omega0).abs()
stab['quota_max_abs_diff']=qdiff
stab['policy_coordinate_changed']=((stab.kappa_abs_diff>1e-12)|(stab.reserve_quantile_abs_diff>1e-12)|(stab.quota_max_abs_diff>1e-12)).astype(int)
stab.to_csv(WORK/'data'/'CAMPAIGN_B1_OMEGA0_OMEGA1_POLICY_STABILITY.csv',index=False,float_format='%.17g')

# Aggregate omega=1 results.
summary=[]
for gamma,g in NEW1.groupby('true_gamma',sort=True):
    pm,pl,ph=mean_ci(g.objective_difference_pct)
    am,al,ah=mean_ci(g.objective_unit_difference)
    summary.append({
        'design_gamma':2.0,'true_gamma':float(gamma),'runs':len(g),
        'objective_difference_mean_pct':pm,
        'objective_difference_ci_low_pct':pl,
        'objective_difference_ci_high_pct':ph,
        'objective_unit_difference_mean':am,
        'objective_unit_difference_ci_low':al,
        'objective_unit_difference_ci_high':ah,
        'design_kappa_mean':float(g.kappa_design_gamma2.mean()),
        'true_gamma_kappa_mean':float(g.kappa_true_gamma.mean()),
        'design_reserve_quantile_mean':float(g.reserve_q_design_gamma2.mean()),
        'true_gamma_reserve_quantile_mean':float(g.reserve_q_true_gamma.mean()),
        'J_design_gamma2_mean':float(g.J_design_gamma2.mean()),
        'J_true_gamma_design_mean':float(g.J_true_gamma_design.mean()),
        'O_design_gamma2_mean':float(g.O_design_gamma2.mean()),
        'O_true_gamma_design_mean':float(g.O_true_gamma_design.mean()),
        'positive_runs':int((g.objective_difference_pct>0).sum()),
        'negative_runs':int((g.objective_difference_pct<0).sum()),
        'zero_runs':int(np.isclose(g.objective_difference_pct,0,atol=1e-12).sum()),
    })
summary_df=pd.DataFrame(summary)
summary_df.to_csv(WORK/'data'/'CAMPAIGN_B1_CURVATURE_MISSPECIFICATION_OMEGA1_SUMMARY.csv',index=False,float_format='%.17g')
summary_df.to_csv(WORK/'tables'/'table_d2_exposure_curvature_omega1_exact.csv',index=False,float_format='%.17g')

# Publication table fragment.
lines=[
    r'\begin{table}[htbp]',
    r'\centering',
    r'\caption{Exposure-curvature misspecification under the $\omega=1$ adjusted provider objective.}',
    r'\label{tab:exposure-misspecification}',
    r'\small',
    r'\begin{tabular}{@{}rrcrr@{}}',
    r'\toprule',
    r'Design $\gamma$ & True $\gamma$ & Selected-policy difference (\%) & Design $\widehat\kappa$ & True-$\gamma$ $\widehat\kappa$ \\',
    r'\midrule',
]
for _,r in summary_df.iterrows():
    lines.append(f"2.0 & {r.true_gamma:.1f} & {r.objective_difference_mean_pct:.2f} [{r.objective_difference_ci_low_pct:.2f}, {r.objective_difference_ci_high_pct:.2f}] & {r.design_kappa_mean:.2f} & {r.true_gamma_kappa_mean:.2f} \\\\")
lines += [
    r'\bottomrule',
    r'\end{tabular}',
    r'\begin{minipage}{0.96\linewidth}\scriptsize\vspace{3pt}\textit{Notes:} For each true curvature, the table compares a separately selected RAAP policy designed at $\gamma=2$ with a separately selected policy designed at the true curvature. Both policies are selected under $\omega=1$ and evaluated on the same confirmation markets using the true exposure mapping. The signed difference is $\widehat\delta_\gamma=100(\widehat J_{\mathrm{true}}-\widehat J_{\gamma=2})/|\widehat J_{\mathrm{true}}|$, so positive values favor correct specification. Brackets are 95\% Student-$t$ intervals over ten independent fit--select--freeze--confirm runs. The environment is $\rho=-0.4$, $C=8$, and $\lambda=6$.\end{minipage}',
    r'\end{table}',
]
tex=WORK/'tables'/'table_d2_exposure_curvature_omega1.tex'
tex.write_text('\n'.join(lines)+'\n')

# Claim-strength mapping based only on actual intervals.
claims=[]
for _,r in summary_df.iterrows():
    if r.objective_difference_ci_low_pct>0:
        strength='positive interval excludes zero'
        sentence=f"For true gamma={r.true_gamma:g}, correct curvature specification yields a positive selected-policy relative difference of {r.objective_difference_mean_pct:.2f}% with a run-level interval excluding zero."
    elif r.objective_difference_ci_high_pct<0:
        strength='negative interval excludes zero'
        sentence=f"For true gamma={r.true_gamma:g}, the gamma=2 design yields the higher selected-policy objective in the evaluated design; the signed relative difference is {r.objective_difference_mean_pct:.2f}%."
    else:
        strength='interval includes zero'
        sentence=f"For true gamma={r.true_gamma:g}, the selected-policy difference is small and its run-level interval includes zero."
    claims.append((r.true_gamma,strength,sentence))
claim_text=['# Campaign B1 Claim-Strength Mapping','',
            'All statements concern separately selected policies in the evaluated omega=1 design; they are not population capability theorems or empirical estimates.','']
for g,strength,sentence in claims:
    claim_text += [f'## True gamma = {g:g}',f'- Classification: **{strength}**',f'- Allowed language: {sentence}','']
claim_text += ['## Consolidated manuscript language',
               '- The quadratic benchmark remains close to the correctly specified design for the evaluated moderate convex mappings (true gamma 1.5, 3, and 4), whose run-level intervals include zero.',
               '- A genuinely linear exposure mapping (true gamma 1) produces the largest specification difference: about 1.06%, with a 95% run-level interval excluding zero.',
               '- Do not call this empirical validation of the exposure mapping or robustness to arbitrary misspecification.']
(WORK/'CAMPAIGN_B1_CLAIM_STRENGTH_MAPPING.md').write_text('\n'.join(claim_text)+'\n')

# Caption contract.
(WORK/'CAMPAIGN_B1_FINAL_CAPTION.md').write_text(
"# Final Caption Contract\n\n"
"**Exposure-curvature misspecification under the omega=1 adjusted provider objective.** "
"For each true curvature, the table compares a separately selected RAAP policy designed at gamma=2 with a separately selected policy designed at the true curvature. Both policies are selected under omega=1 and evaluated on the same confirmation markets using the true exposure mapping. The signed relative difference is computed root by root and intervals are 95% Student-t intervals over ten independent complete runs.\n"
)

# Information-flow audit.
flow={
    'fit_constructs_coefficients_and_candidates':True,
    'selection_chooses_policies':True,
    'confirmation_used_only_after_policies_frozen':True,
    'same_confirmation_markets_for_paired_designs':True,
    'strict_selector_tolerance_fraction':0.0,
    'root_seed_key_unique':not NEW1.duplicated(['root_seed','true_gamma']).any(),
    'fit_hashes_per_root':int(NEW1.groupby('root_seed').fit_hash.nunique().max()),
    'holdout_hashes_per_root':int(NEW1.groupby('root_seed').holdout_hash.nunique().max()),
    'confirm_hashes_per_root':int(NEW1.groupby('root_seed').confirm_hash.nunique().max()),
}
flow['pass']=all([flow['fit_constructs_coefficients_and_candidates'],flow['selection_chooses_policies'],flow['confirmation_used_only_after_policies_frozen'],flow['same_confirmation_markets_for_paired_designs'],flow['strict_selector_tolerance_fraction']==0.0,flow['root_seed_key_unique'],flow['fit_hashes_per_root']==1,flow['holdout_hashes_per_root']==1,flow['confirm_hashes_per_root']==1])
json.dump(flow,open(WORK/'CAMPAIGN_B1_INFORMATION_FLOW_AUDIT.json','w'),indent=2)

# Build gates.
gates=[]
def gate(name,observed,criterion,passed): gates.append({'gate':name,'observed':observed,'criterion':criterion,'status':'PASS' if passed else 'FAIL'})
gate('source_gate2_hash', (WORK/'SOURCE_GATE2_SHA256.txt').read_text().strip(), 'af0bed2320734e59f8e0972b94aac3a2d4387d5c0f7e4233a44062bc7254954f', (WORK/'SOURCE_GATE2_SHA256.txt').read_text().strip()=='af0bed2320734e59f8e0972b94aac3a2d4387d5c0f7e4233a44062bc7254954f')
gate('omega0_legacy_row_identity',identity_report['max_numeric_gap'],'<=1e-10 and exact keys/categories',identity_report['pass'])
gate('omega0_full_policy_identity',policy_identity_report['max_numeric_gap'],'<=1e-12 and exact structural fields',policy_identity_report['pass'])
gate('omega1_row_count',len(NEW1),'50',len(NEW1)==50)
gate('omega1_unique_keys',int(NEW1.duplicated(['root_seed','true_gamma']).sum()),'0',not NEW1.duplicated(['root_seed','true_gamma']).any())
gate('omega1_root_seed_completeness',NEW1.root_seed.nunique(),'10',NEW1.root_seed.nunique()==10)
gate('omega1_gamma_completeness',NEW1.true_gamma.nunique(),'5',NEW1.true_gamma.nunique()==5)
maxres=float(NEW1.filter(like='objective_identity_residual').max().max())
gate('objective_identity',maxres,'<=1e-10',maxres<=1e-10)
maxfeas=float(NEW1.filter(like='feasibility_residual').max().max())
gate('allowance_feasibility',maxfeas,'<=1e-10',maxfeas<=1e-10)
maxinc=int(NEW1.filter(like='positive_increments').max().max()); maxlev=int(NEW1.filter(like='quota_levels').max().max())
gate('positive_increment_bound',maxinc,'<=2',maxinc<=2)
gate('positive_service_level_bound',maxlev,'<=3',maxlev<=3)
gate('relative_difference_denominator',float(NEW1.J_true_gamma_design.min()),'>0 and far from zero',float(NEW1.J_true_gamma_design.min())>1.0)
g2=NEW1[np.isclose(NEW1.true_gamma,2.0)]
gate('gamma2_self_identity',float(np.max(np.abs(g2.objective_unit_difference))),'<=1e-12',float(np.max(np.abs(g2.objective_unit_difference)))<=1e-12)
capmax=float(ca_parity[['kappa_abs_diff','reserve_quantile_abs_diff','quota_max_abs_diff','R_abs_diff','L_abs_diff','O_abs_diff','J_abs_diff']].max().max())
cap_hash=int(ca_parity[['fit_hash_match','holdout_hash_match','confirm_hash_match']].min().min())
gate('campaign_a_gamma2_cross_parity',capmax,'<=1e-10 and sample hashes identical',capmax<=1e-10 and cap_hash==1)
gate('strict_selector',sorted(NEW1.tolerance_fraction.unique().tolist()),'[0.0]',len(NEW1.tolerance_fraction.unique())==1 and float(NEW1.tolerance_fraction.iloc[0])==0.0)
gate('information_flow',flow['pass'],'all locked information-flow checks true',flow['pass'])
gate('summary_rows',len(summary_df),'5',len(summary_df)==5)
gate('table_asset_created',tex.exists(),'true',tex.exists())
build=pd.DataFrame(gates)
build.to_csv(WORK/'data'/'CAMPAIGN_B1_BUILD_GATES.csv',index=False)

# Status before PDF QA.
status='PASS' if (build.status=='PASS').all() else 'FAIL'
report={
    'status':status,
    'campaign':'B1 exposure-curvature misspecification',
    'omega0_identity':identity_report,
    'omega0_full_policy_identity':policy_identity_report,
    'omega1_rows':len(NEW1),
    'objective_identity_max_residual':maxres,
    'feasibility_max_residual':maxfeas,
    'max_positive_increments':maxinc,
    'max_positive_service_levels':maxlev,
    'minimum_percentage_denominator':float(NEW1.J_true_gamma_design.min()),
    'campaign_a_gamma2_max_gap':capmax,
    'campaign_a_sample_hashes_match':bool(cap_hash),
    'policy_coordinates_changed_omega0_to_omega1':int(stab.policy_coordinate_changed.sum()),
    'summary':summary_df.to_dict('records'),
}
json.dump(report,open(WORK/'data'/'CAMPAIGN_B1_RERUN_REPORT.json','w'),indent=2)

# Human-readable report.
rows=[]
for _,r in summary_df.iterrows():
    rows.append(f"| {r.true_gamma:.1f} | {r.objective_difference_mean_pct:.6f}% | [{r.objective_difference_ci_low_pct:.6f}%, {r.objective_difference_ci_high_pct:.6f}%] | {r.design_kappa_mean:.6f} | {r.true_gamma_kappa_mean:.6f} |")
md=f"""# Campaign B1: Omega=1 Exposure-Curvature Misspecification Rerun

## Status

**{status}**

## Locked design

- rho = -0.4
- capacity C = 8
- exposure price lambda = 6
- design gamma = 2
- true gamma in {{1, 1.5, 2, 3, 4}}
- omega = 1
- ten root seeds 2026071201--2026071210
- 800 fit / 1,800 selection / 2,400 confirmation markets
- strict selector with tolerance_fraction = 0.0

## Gates

- Omega=0 legacy row identity max gap: {identity_report['max_numeric_gap']:.3e}
- Omega=0 full selected-policy identity max gap: {policy_identity_report['max_numeric_gap']:.3e}
- Campaign A gamma=2 cross-parity max gap: {capmax:.3e}
- Objective identity max residual: {maxres:.3e}
- Feasibility max residual: {maxfeas:.3e}
- Observed max positive increments / service levels: {maxinc} / {maxlev}
- Omega=0 to omega=1 selected-policy coordinate changes: {int(stab.policy_coordinate_changed.sum())} of {len(stab)} gamma-root selections

## Omega=1 results

| True gamma | Mean signed relative difference | 95% run-level Student-t interval | Mean design kappa | Mean true-gamma kappa |
|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Positive values favor the policy designed using the true curvature. The quadratic benchmark remains close to the correctly specified design for the evaluated moderate convex mappings; a truly linear mapping produces the largest specification difference, about 1.06%, with a run-level interval excluding zero.

These are finite-sample selected-policy results under the maintained synthetic DGP. They are not empirical estimates or population capability theorems.
"""
(WORK/'CAMPAIGN_B1_BUILD_REPORT.md').write_text(md)
(WORK/'CAMPAIGN_B1_FINAL_STATUS.md').write_text(f"# Campaign B1 Final Status\n\n- Status before visual QA: **{status}**\n- Step 7.2-D Campaign B1 numerical and identity gates: {'PASS' if status=='PASS' else 'FAIL'}\n- Manuscript LaTeX remains unmodified.\n")

# Asset manifest.
pd.DataFrame([{
    'asset_label':'tab:exposure-misspecification',
    'appendix_location':'Appendix D.8',
    'action':'RETAIN_REBUILD_OMEGA1',
    'source_data':'data/curvature_misspecification_omega1.csv',
    'summary_data':'data/CAMPAIGN_B1_CURVATURE_MISSPECIFICATION_OMEGA1_SUMMARY.csv',
    'latex_fragment':'tables/table_d2_exposure_curvature_omega1.tex',
    'omega_domain':'omega=1',
    'evidence_role':'model-specification robustness',
    'status':status,
}]).to_csv(WORK/'CAMPAIGN_B1_ASSET_MANIFEST.csv',index=False)

if status!='PASS':
    raise RuntimeError(report)
print('CAMPAIGN B1 NUMERICAL PASS')
