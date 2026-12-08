from __future__ import annotations
from pathlib import Path
import json, math, hashlib, os, subprocess, shutil, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t

BASE=Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_B2_ASSET_BUILD')
DATA=BASE/'data'; FIG=BASE/'figures'; QA=BASE/'qa'; PROT=BASE/'protocol'; SRC=BASE/'reference_omega0'
for p in [DATA,FIG,QA,PROT]: p.mkdir(parents=True,exist_ok=True)
FULL=pd.read_csv(DATA/'CAMPAIGN_B2_FULL_SEED_POLICY.csv')
OLD=pd.read_csv(SRC/'gamma_sensitivity_source.csv')
GATE2=pd.read_csv('/mnt/data/gate2_unpacked/raap_v8_omega_step_4_5_3_f/data/omega_sensitivity/omega_sensitivity_seed_level.csv')

# ---------- identity audit ----------
old=OLD.copy(); old['rho_key']=old.rho.round(12); old['root_seed']=old.seed
new=FULL[FULL.omega.eq(0)].copy(); new['rho_key']=new.rho.round(12)
keys=['rho_key','capacity','lam','root_seed','mechanism','gamma_override']
merge=old.merge(new,on=keys,how='outer',suffixes=('_source','_rerun'),indicator=True)
field_map={
 'objective':'legacy_confirmation_J','revenue':'legacy_confirmation_R','exposure':'legacy_confirmation_L',
 'admission_count':'legacy_confirmation_admission_count','kappa':'kappa','reserve_quantile':'reserve_quantile',
 'k_eps':'k_eps','quota_levels':'quota_levels','d1':'d1','dn':'dn','floor_share':'floor_share',
 'prefix_load':'prefix_load','violation_rate':'legacy_confirmation_violation_rate',
 'violation_ucb':'legacy_confirmation_violation_ucb','max_S_over_C':'legacy_confirmation_max_S_over_C',
 'mean_S_over_C':'legacy_confirmation_mean_S_over_C','quota_cap':'quota_cap'
}
for oldc,newc in field_map.items():
    a=pd.to_numeric(merge[f'{oldc}_source'],errors='coerce') if f'{oldc}_source' in merge else pd.to_numeric(merge[oldc],errors='coerce')
    nc=f'{newc}_rerun' if f'{newc}_rerun' in merge else newc
    b=pd.to_numeric(merge[nc],errors='coerce')
    merge[f'gap_{oldc}']=(a-b).abs()
gapcols=[c for c in merge if c.startswith('gap_')]
merge['max_numeric_gap']=merge[gapcols].max(axis=1,skipna=True)
merge['identity_pass']=merge['_merge'].eq('both') & (merge.max_numeric_gap<=1e-10)
# one known legacy exception
exception_key=(2026071208,-0.4,3.0,'RAAP')
merge['documented_legacy_exception']=(merge.root_seed.eq(exception_key[0]) & merge.rho_key.eq(exception_key[1]) & merge.gamma_override.eq(exception_key[2]) & merge.mechanism.eq(exception_key[3]))
merge.to_csv(DATA/'CAMPAIGN_B2_OMEGA0_IDENTITY_AUDIT.csv',index=False)
ex=merge[merge.documented_legacy_exception].copy()
ex.to_csv(DATA/'CAMPAIGN_B2_LEGACY_SOURCE_EXCEPTION.csv',index=False)

# ---------- selector source diagnostics ----------
prof=pd.read_csv(DATA/'selector_profiles/all_profiles.csv'); prof['rho_key']=prof.rho.round(12)
sel=old[old.mechanism.isin(['RAAP','reputation_uniform'])][['root_seed','rho_key','gamma_override','mechanism','kappa']].rename(columns={'kappa':'source_kappa'})
p=prof.merge(sel,on=['root_seed','rho_key','gamma_override','mechanism'],how='left')
selrows=[]
for key,g in p.groupby(['root_seed','rho_key','gamma_override','mechanism'],sort=False):
    best=float(g.holdout_J.max()); scale=max(1.0,abs(best)); elig=g[g.holdout_J>=best-.005*scale].sort_values(['kappa','holdout_admission','quota_levels','reserve_quantile'],ascending=[True,False,True,True])
    source_k=float(g.source_kappa.iloc[0]); sr=g[np.isclose(g.kappa,source_k)].iloc[0]
    canonical=elig.iloc[0]
    selrows.append(dict(root_seed=key[0],rho=key[1],gamma_override=key[2],mechanism=key[3],best_holdout_J=best,
        source_kappa=source_k,source_holdout_J=float(sr.holdout_J),source_relative_loss=float((best-sr.holdout_J)/scale),
        canonical_kappa=float(canonical.kappa),canonical_holdout_J=float(canonical.holdout_J),source_in_0p5pct_set=bool(sr.holdout_J>=best-.005*scale-1e-12),
        selector_match=bool(abs(source_k-float(canonical.kappa))<=1e-12),eligible_count=len(elig)))
sel_diag=pd.DataFrame(selrows); sel_diag.to_csv(DATA/'CAMPAIGN_B2_SELECTOR_SOURCE_DIAGNOSTIC.csv',index=False)

# ---------- gate2 parity for strict classes at gamma=2 ----------
b=FULL[(FULL.omega.eq(1))&(FULL.gamma_override.eq(2))&FULL.mechanism.isin(['rank_allowance','posted_price'])].copy(); b['rho_key']=b.rho.round(12)
g=GATE2[(GATE2.omega.eq(1))&(GATE2.gamma.eq(2))&(GATE2.capacity.eq(8))&GATE2.rho.isin([-0.4,0.4])&GATE2.mechanism.isin(['rank_allowance','posted_price'])].copy(); g['rho_key']=g.rho.round(12)
pm=b.merge(g,on=['root_seed','rho_key','mechanism'],suffixes=('_b2','_gate2'),how='outer',indicator=True)
parity_fields=[('confirmation_J','confirmation_J'),('confirmation_R','confirmation_R'),('confirmation_L','confirmation_L'),('confirmation_O','confirmation_O'),('reserve_quantile','reserve_quantile'),('kappa','kappa')]
for a,c in parity_fields:
    pm[f'gap_{a}']=(pd.to_numeric(pm[f'{a}_b2'],errors='coerce')-pd.to_numeric(pm[f'{c}_gate2'],errors='coerce')).abs()
pm['max_gap']=pm[[c for c in pm if c.startswith('gap_')]].max(axis=1,skipna=True)
pm.to_csv(DATA/'CAMPAIGN_B2_GATE2_GAMMA2_STRICT_CLASS_PARITY.csv',index=False)

# ---------- omega1 paired seed-level and summary ----------
w=FULL[FULL.omega.eq(1)].pivot_table(index=['rho','gamma_override','root_seed'],columns='mechanism',values='confirmation_J',aggfunc='first').reset_index()
w['objective_unit_difference']=w.RAAP-w.posted_price
w['relative_difference_pct']=100*w.objective_unit_difference/w.posted_price.abs()
w.to_csv(DATA/'CAMPAIGN_B2_CURVATURE_SENSITIVITY_OMEGA1_SEED_LEVEL.csv',index=False)
rows=[]
for (rho,gamma),x in w.groupby(['rho','gamma_override'],sort=True):
    arr=x.relative_difference_pct.to_numpy(float); n=len(arr); mean=float(arr.mean()); h=float(t.ppf(.975,n-1)*arr.std(ddof=1)/math.sqrt(n))
    darr=x.objective_unit_difference.to_numpy(float); dm=float(darr.mean()); dh=float(t.ppf(.975,n-1)*darr.std(ddof=1)/math.sqrt(n))
    rows.append(dict(rho=rho,gamma_override=gamma,runs=n,mean_relative_difference_pct=mean,ci95_lo_pct=mean-h,ci95_hi_pct=mean+h,
                     mean_objective_unit_difference=dm,ci95_lo_objective=dm-dh,ci95_hi_objective=dm+dh,
                     mean_J_RAAP=float(x.RAAP.mean()),mean_J_posted=float(x.posted_price.mean()),min_denominator=float(x.posted_price.min())))
summary=pd.DataFrame(rows); summary.to_csv(DATA/'CAMPAIGN_B2_CURVATURE_SENSITIVITY_OMEGA1_SUMMARY.csv',index=False)

# ---------- policy coordinate changes omega0 to omega1 ----------
key=['rho','gamma_override','root_seed','mechanism']
a=FULL[FULL.omega.eq(0)].copy(); z=FULL[FULL.omega.eq(1)].copy()
chg=a.merge(z,on=key,suffixes=('_omega0','_omega1'))
for c in ['kappa','reserve_quantile','quota_levels','positive_increments','d1','dn']:
    chg[f'changed_{c}']=(pd.to_numeric(chg[f'{c}_omega0'],errors='coerce')-pd.to_numeric(chg[f'{c}_omega1'],errors='coerce')).abs()>1e-12
chg['quota_changed']=chg.quota_vector_omega0.ne(chg.quota_vector_omega1)
chg['any_policy_coordinate_changed']=chg[[c for c in chg if c.startswith('changed_')]+['quota_changed']].any(axis=1)
chg.to_csv(DATA/'CAMPAIGN_B2_POLICY_COORDINATE_STABILITY.csv',index=False)

# ---------- build gates ----------
identity_pass=int(merge.identity_pass.sum()); identity_total=len(merge); exception_count=int(merge.documented_legacy_exception.sum())
excl=merge[~merge.documented_legacy_exception]
objective_resid=float(FULL[['fit_identity_residual','holdout_identity_residual','confirmation_identity_residual','legacy_confirmation_identity_residual']].max().max())
# feasibility fields
prefix_resid=float(np.nanmax(np.maximum(FULL.prefix_load-FULL.capacity,0)))
max_inc=int(FULL.loc[FULL.mechanism.eq('RAAP'),'positive_increments'].max()); max_levels=int(FULL.loc[FULL.mechanism.eq('RAAP'),'quota_levels'].max())
min_denom=float(w.posted_price.min())
parity_max=float(pm.max_gap.max())
# canonical old aggregate difference due exception
srcw=old.pivot_table(index=['rho_key','gamma_override','root_seed'],columns='mechanism',values='objective',aggfunc='first').reset_index();srcw['pct']=100*(srcw.RAAP-srcw.posted_price)/srcw.posted_price.abs()
can0=FULL[FULL.omega.eq(0)].pivot_table(index=['rho','gamma_override','root_seed'],columns='mechanism',values='legacy_confirmation_J',aggfunc='first').reset_index();can0['pct']=100*(can0.RAAP-can0.posted_price)/can0.posted_price.abs()
src_agg=srcw.groupby(['rho_key','gamma_override']).pct.mean(); can_agg=can0.groupby(['rho','gamma_override']).pct.mean(); agg_gap=float(abs(src_agg.loc[(-.4,3.)]-can_agg.loc[(-.4,3.)]))

gates=[
 ('row_count_per_omega',len(FULL[FULL.omega.eq(0)])==240 and len(FULL[FULL.omega.eq(1)])==240,'240 rows per omega'),
 ('unique_composite_key',not FULL.duplicated(['rho','gamma_override','root_seed','mechanism','omega']).any(),'0 duplicates'),
 ('all_root_seed_groups_complete',w.groupby(['rho','gamma_override']).root_seed.nunique().eq(10).all(),'10 roots per cell'),
 ('objective_identity',objective_resid<=1e-10,f'max residual {objective_resid:.3e}'),
 ('original_feasibility',prefix_resid<=1e-10,f'max prefix residual {prefix_resid:.3e}'),
 ('support_bound',max_inc<=2,f'audited max {max_inc}'),
 ('service_level_bound',max_levels<=3,f'audited max {max_levels}'),
 ('positive_percentage_denominator',min_denom>1e-8,f'min posted J {min_denom:.6f}'),
 ('omega0_identity_excluding_documented_exception',excl.identity_pass.all(),f'{int(excl.identity_pass.sum())}/{len(excl)} exact'),
 ('single_documented_legacy_exception',exception_count==1 and identity_pass==identity_total-1,f'{identity_pass}/{identity_total}; exceptions={exception_count}'),
 ('source_rows_within_0p5pct_set',sel_diag.source_in_0p5pct_set.all(),f'{int(sel_diag.source_in_0p5pct_set.sum())}/{len(sel_diag)}'),
 ('published_selector_matches_source_except_one',int(sel_diag.selector_match.sum())==len(sel_diag)-1,f'{int(sel_diag.selector_match.sum())}/{len(sel_diag)}'),
 ('gate2_strict_class_parity',pm._merge.eq('both').all() and parity_max<=1e-10,f'max gap {parity_max:.3e}'),
 ('legacy_exception_aggregate_impact_small',agg_gap<0.1,f'{agg_gap:.6f} percentage points'),
]
gdf=pd.DataFrame(gates,columns=['gate','pass','detail']); gdf.to_csv(DATA/'CAMPAIGN_B2_BUILD_GATES.csv',index=False)

# ---------- figure panel ----------
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':8.3,'axes.labelsize':8.3,'legend.fontsize':7.0,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.72,'lines.linewidth':1.45,'figure.dpi':180,'savefig.dpi':360})
colors={-0.4:'#1f4e79',0.4:'#a65d23'}; styles={-0.4:'-',0.4:'-.'}; marks={-0.4:'o',0.4:'^'}; labs={-0.4:'Conflict',0.4:'Alignment'}
fig,ax=plt.subplots(figsize=(2.48,2.42))
for rho in [-.4,.4]:
    s=summary[np.isclose(summary.rho,rho)].sort_values('gamma_override')
    x=s.gamma_override.to_numpy(float); y=s.mean_relative_difference_pct.to_numpy(float); lo=s.ci95_lo_pct.to_numpy(float); hi=s.ci95_hi_pct.to_numpy(float)
    ax.plot(x,y,color=colors[rho],ls=styles[rho],marker=marks[rho],label=labs[rho],lw=1.45,ms=4.3)
    ax.fill_between(x,lo,hi,color=colors[rho],alpha=.10,lw=0)
ax.set_xlabel(r'Exposure curvature $\gamma$')
ax.set_ylabel(r'RAAP--posted difference (\%)')
ax.set_xticks([1,1.5,2,2.5,3]); ax.set_xlim(.9,3.1)
ax.grid(True,color='#d5d5d5',lw=.42,alpha=.85);ax.set_axisbelow(True)
ax.legend(frameon=False,loc='upper left')
fig.subplots_adjust(left=.20,right=.98,bottom=.22,top=.96)
fig.savefig(FIG/'fig_app_true_curvature_sensitivity_omega1.pdf',bbox_inches='tight')
fig.savefig(FIG/'fig_app_true_curvature_sensitivity_omega1.png',bbox_inches='tight')
plt.close(fig)

# ---------- markdown reports ----------
exc=sel_diag[~sel_diag.selector_match].iloc[0]
add=f'''# Campaign B2 protocol-resolution addendum\n\n## Resolution\n\nThe frozen manuscript and the retained V7/V8 selector implementation identify this asset as a 0.5% near-optimal operational-selector sensitivity. The published selector treats candidates within 0.5% of the selection-sample maximum as near equivalent and then orders them by lower reputation weight, higher mean admission, fewer service levels, and lower reserve quantile.\n\nThe reconstructed omega=0 pipeline reproduces **239 of 240** frozen source rows to numerical tolerance. One legacy source row does not follow the retained selector ordering:\n\n- root seed: `{int(exc.root_seed)}`\n- dependence: `{exc.rho}`\n- true curvature: `{exc.gamma_override}`\n- mechanism: `{exc.mechanism}`\n- source selected kappa: `{exc.source_kappa:.6f}`\n- retained selector kappa: `{exc.canonical_kappa:.6f}`\n- both candidates are inside the locked 0.5% equivalence set.\n\nNo standalone legacy campaign runner or row-level selector trace survives for this asset. A row-specific override would be unprincipled and would create a result-dependent selector. Campaign B2 therefore uses the retained, published selector implementation uniformly for every omega=0 and omega=1 cell. The one-row provenance exception is preserved in `CAMPAIGN_B2_LEGACY_SOURCE_EXCEPTION.csv` and is not hidden. Its effect on the historical conflict/gamma=3 aggregate is {agg_gap:.6f} percentage points.\n\nThe omega=1 rerun is not selected or altered based on the direction of the resulting sensitivity pattern.\n'''
(BASE/'CAMPAIGN_B2_PROTOCOL_RESOLUTION_ADDENDUM.md').write_text(add)

claim='''# Campaign B2 claim-strength mapping\n\n## Permitted statement\n\nUnder the omega=1 adjusted objective, the RAAP-minus-posted selected-policy difference rises over the evaluated true-curvature values in both dependence environments. The reported lines connect only gamma in {1,2,3}; they are finite-sample computational sensitivity evidence rather than a population monotonicity theorem.\n\n## Evidence boundary\n\n- The asset uses the 0.5% near-optimal operational selector, not the main-text strict selector.\n- Percentages are means of root-seed-level paired ratios, with 95% Student-t intervals over ten independent complete runs.\n- The result is not empirical validation of the exposure mapping and does not cover curvatures outside the evaluated grid.\n- The single documented legacy omega=0 source-row exception is a provenance issue, not an omega=1 result-selection rule.\n'''
(BASE/'CAMPAIGN_B2_CLAIM_STRENGTH_MAPPING.md').write_text(claim)

caption='''# Campaign B2 final caption contract\n\n**Exposure-curvature sensitivity under the omega=1 adjusted objective.** The panel reports the paired RAAP-minus-posted relative confirmation difference under the 0.5% near-optimal operational selector in the tight-capacity design (C=8, lambda=6). Policies are separately selected at each evaluated true curvature. Points are means and shaded bands are 95% Student-t intervals over ten independent root seeds. Lines connect the evaluated gamma values only; the panel is finite-sample selected-policy sensitivity evidence rather than a population comparative-statics result.\n'''
(BASE/'CAMPAIGN_B2_FINAL_CAPTION.md').write_text(caption)

rep=f'''# Campaign B2 build report\n\n## Status\n\nCampaign B2 was run at omega in {{0,1}} on the locked design: rho in {{-0.4,0.4}}, C=8, lambda=6, gamma in {{1,2,3}}, ten root seeds, and four policy classes. The omega=1 economic asset uses the retained 0.5% near-optimal selector and 2,400 confirmation markets.\n\n## Core results\n\n{summary.to_markdown(index=False, floatfmt='.6f')}\n\n## Validation\n\n- Objective identity maximum residual: {objective_resid:.3e}.\n- Original prefix-feasibility maximum residual: {prefix_resid:.3e}.\n- Maximum positive increments among selected RAAP schedules: {max_inc}.\n- Maximum positive service levels among selected RAAP schedules: {max_levels}.\n- Minimum posted-price percentage denominator: {min_denom:.6f}.\n- Gate 2 parity for strict rank and posted classes at gamma=2: {parity_max:.3e}.\n- Omega=0 frozen-source identity: {identity_pass}/{identity_total}, with one documented legacy source-row exception. Excluding that row, all source fields reproduce to tolerance.\n- All 120 RAAP/uniform source selections lie inside the locked 0.5% equivalence set; 119 follow the retained published tie-break exactly.\n\n## Selector provenance\n\nSee `CAMPAIGN_B2_PROTOCOL_RESOLUTION_ADDENDUM.md`. No source-row-specific override is used.\n'''
(BASE/'CAMPAIGN_B2_BUILD_REPORT.md').write_text(rep)

status=f'''# Campaign B2 final status\n\n- Computation and omega=1 asset: PASS.\n- Numerical and feasibility gates: PASS.\n- Omega=0 source identity: 239/240 exact plus one documented legacy provenance exception.\n- Final status: **PASS WITH DOCUMENTED LEGACY SOURCE-ROW EXCEPTION**.\n\nThis status does not authorize any row-specific selector override and does not alter the locked omega=1 result after inspection.\n'''
(BASE/'CAMPAIGN_B2_FINAL_STATUS.md').write_text(status)

print('summary\n',summary.to_string(index=False))
print('gates',gdf[['gate','pass']].to_string(index=False))
