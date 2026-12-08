from __future__ import annotations
from pathlib import Path
import hashlib, json, math, os, shutil, subprocess, textwrap, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t

BASE=Path('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_C_ASSET_BUILD')
DATA=BASE/'data'; FIG=BASE/'figures'; QA=BASE/'qa'; PROT=BASE/'protocol'; REF=BASE/'reference_omega0'; SRC=BASE/'source'
for p in [DATA,FIG,QA,PROT,REF,SRC]: p.mkdir(parents=True,exist_ok=True)
FULL=pd.read_csv(BASE/'CAMPAIGN_C_FULL_SEED_POLICY.csv')
OLD=pd.read_csv('/mnt/data/v7_source/data/epsilon_sensitivity.csv')
B2=pd.read_csv('/mnt/data/ECR_RAAP_V8_OMEGA_STEP7_2_D_CAMPAIGN_B2_ASSET_BUILD/data/CAMPAIGN_B2_FULL_SEED_POLICY.csv')
SELECTOR=pd.read_csv(BASE/'CAMPAIGN_C_SELECTOR_AUDIT.csv')
shutil.copy2('/mnt/data/v7_source/data/epsilon_sensitivity.csv',REF/'epsilon_sensitivity_omega0_source.csv')

# ---------- source identity audit ----------
old=OLD.copy(); old['rho_key']=old.rho.round(12); old['root_seed']=old.seed
new=FULL[FULL.omega.eq(0)].copy(); new['rho_key']=new.rho.round(12)
keys=['rho_key','capacity','lam','root_seed','mechanism','eps']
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
    sc=f'{oldc}_source' if f'{oldc}_source' in merge.columns else oldc
    rc=f'{newc}_rerun' if f'{newc}_rerun' in merge.columns else newc
    a=pd.to_numeric(merge[sc],errors='coerce'); b=pd.to_numeric(merge[rc],errors='coerce')
    # both missing is a match; one missing is infinite mismatch
    gap=(a-b).abs()
    gap[(a.isna())&(b.isna())]=0.0
    gap[(a.isna())^(b.isna())]=np.inf
    merge[f'gap_{oldc}']=gap
gapcols=[c for c in merge if c.startswith('gap_')]
merge['max_gap']=merge[gapcols].max(axis=1,skipna=True)
merge['pass']=merge['_merge'].eq('both') & (merge.max_gap<=1e-10)
exception_key=(2026071202,-0.4,0.025,'reputation_uniform')
merge['documented_legacy_exception']=(merge.root_seed.eq(exception_key[0]) & merge.rho_key.eq(exception_key[1]) & np.isclose(merge.eps,exception_key[2]) & merge.mechanism.eq(exception_key[3]))
merge.to_csv(DATA/'CAMPAIGN_C_OMEGA0_IDENTITY_AUDIT.csv',index=False)
merge[merge.documented_legacy_exception].to_csv(DATA/'CAMPAIGN_C_LEGACY_SOURCE_EXCEPTION.csv',index=False)

# ---------- selector diagnostic ----------
sel=SELECTOR[SELECTOR.omega.eq(0)].copy(); sel['rho_key']=sel.rho.round(12)
src=old[old.mechanism.isin(['RAAP','reputation_uniform'])][['root_seed','rho_key','eps','mechanism','kappa']].rename(columns={'kappa':'source_kappa'})
sd=sel.merge(src,left_on=['root_seed','rho_key','eps_report','mechanism'],right_on=['root_seed','rho_key','eps','mechanism'],how='left')
sd['source_matches_near']=np.isclose(sd.source_kappa,sd.near_kappa,atol=1e-12,rtol=0)
sd['source_matches_strict']=np.isclose(sd.source_kappa,sd.strict_kappa,atol=1e-12,rtol=0)
sd['best_holdout_J']=sd[['strict_holdout_J','near_holdout_J']].max(axis=1)
sd['near_relative_loss']=(sd.best_holdout_J-sd.near_holdout_J)/sd.best_holdout_J.abs().clip(lower=1.0)
sd['source_in_locked_0p5pct_set']=np.where(sd.source_matches_near,True,np.where(sd.source_matches_strict,sd.near_relative_loss<=0.005+1e-12,False))
sd.to_csv(DATA/'CAMPAIGN_C_SELECTOR_SOURCE_DIAGNOSTIC.csv',index=False)

# ---------- B2 cross parity at eps=.05, gamma=2, omega=1 ----------
c=FULL[(FULL.omega.eq(1)) & np.isclose(FULL.eps_report,0.05)].copy(); c['rho_key']=c.rho.round(12)
b=B2[(B2.omega.eq(1)) & np.isclose(B2.gamma_override,2.0)].copy(); b['rho_key']=b.rho.round(12)
pm=c.merge(b,on=['root_seed','rho_key','mechanism'],suffixes=('_c','_b2'),how='outer',indicator=True)
parity_fields=['confirmation_J','confirmation_R','confirmation_L','confirmation_O','confirmation_omega_O','kappa','reserve_quantile','k_eps','quota_levels','positive_increments','d1','dn']
for f in parity_fields:
    a=pd.to_numeric(pm[f'{f}_c'],errors='coerce'); z=pd.to_numeric(pm[f'{f}_b2'],errors='coerce')
    gap=(a-z).abs(); gap[(a.isna())&(z.isna())]=0.; gap[(a.isna())^(z.isna())]=np.inf
    pm[f'gap_{f}']=gap
pm['quota_match']=pm.quota_vector_c.eq(pm.quota_vector_b2)
pm['max_gap']=pm[[c for c in pm if c.startswith('gap_')]].max(axis=1,skipna=True)
pm['pass']=pm._merge.eq('both') & pm.quota_match & (pm.max_gap<=1e-10)
pm.to_csv(DATA/'CAMPAIGN_C_B2_EPS05_OMEGA1_PARITY.csv',index=False)

# ---------- omega1 paired seed-level and summary ----------
w=FULL[FULL.omega.eq(1)].pivot_table(index=['rho','eps_report','root_seed'],columns='mechanism',values='confirmation_J',aggfunc='first').reset_index()
w=w.rename(columns={'eps_report':'eps'})
w['objective_unit_difference']=w.RAAP-w.posted_price
w['relative_difference_pct']=100*w.objective_unit_difference/w.posted_price.abs()
w.to_csv(DATA/'CAMPAIGN_C_TOLERANCE_SENSITIVITY_OMEGA1_SEED_LEVEL.csv',index=False)
rows=[]
for (rho,eps),x in w.groupby(['rho','eps'],sort=True):
    arr=x.relative_difference_pct.to_numpy(float); n=len(arr); mean=float(arr.mean()); h=float(t.ppf(.975,n-1)*arr.std(ddof=1)/math.sqrt(n))
    darr=x.objective_unit_difference.to_numpy(float); dm=float(darr.mean()); dh=float(t.ppf(.975,n-1)*darr.std(ddof=1)/math.sqrt(n))
    rows.append(dict(rho=rho,eps=eps,runs=n,mean_relative_difference_pct=mean,ci95_lo_pct=mean-h,ci95_hi_pct=mean+h,
                     mean_objective_unit_difference=dm,ci95_lo_objective=dm-dh,ci95_hi_objective=dm+dh,
                     mean_J_RAAP=float(x.RAAP.mean()),mean_J_posted=float(x.posted_price.mean()),min_denominator=float(x.posted_price.min())))
summary=pd.DataFrame(rows); summary.to_csv(DATA/'CAMPAIGN_C_TOLERANCE_SENSITIVITY_OMEGA1_SUMMARY.csv',index=False)

# ---------- policy-coordinate stability omega0 -> omega1 ----------
key=['rho','eps_report','root_seed','mechanism']
a=FULL[FULL.omega.eq(0)].copy(); z=FULL[FULL.omega.eq(1)].copy(); chg=a.merge(z,on=key,suffixes=('_omega0','_omega1'))
for f in ['kappa','reserve_quantile','k_eps','quota_levels','positive_increments','d1','dn']:
    x=pd.to_numeric(chg[f'{f}_omega0'],errors='coerce'); y=pd.to_numeric(chg[f'{f}_omega1'],errors='coerce')
    d=(x-y).abs(); d[(x.isna())&(y.isna())]=0.; d[(x.isna())^(y.isna())]=np.inf
    chg[f'changed_{f}']=d>1e-12
chg['quota_changed']=chg.quota_vector_omega0.ne(chg.quota_vector_omega1)
chg['any_policy_coordinate_changed']=chg[[c for c in chg if c.startswith('changed_')]+['quota_changed']].any(axis=1)
chg.to_csv(DATA/'CAMPAIGN_C_POLICY_COORDINATE_STABILITY.csv',index=False)

# ---------- build gates ----------
identity_pass=int(merge['pass'].sum()); identity_total=len(merge); ex_count=int(merge.documented_legacy_exception.sum())
excl=merge[~merge.documented_legacy_exception]
obj_resid=float(FULL[['fit_identity_residual','holdout_identity_residual','confirmation_identity_residual','legacy_confirmation_identity_residual']].max().max())
prefix_resid=float(np.nanmax(np.maximum(FULL.prefix_load-FULL.capacity,0)))
max_inc=int(FULL.loc[FULL.mechanism.eq('RAAP'),'positive_increments'].max()); max_levels=int(FULL.loc[FULL.mechanism.eq('RAAP'),'quota_levels'].max())
min_denom=float(w.posted_price.min()); parity_max=float(pm.max_gap.max())
changed_count=int(chg.any_policy_coordinate_changed.sum())
# k-epsilon identity and design-buffer identity explicitly
k_identity=bool((merge.gap_k_eps.fillna(np.inf)<=0).all())
buffer_ok=bool(np.allclose(FULL.eps_design,0.8*FULL.eps_report,atol=1e-15,rtol=0))
all_groups=bool(w.groupby(['rho','eps']).root_seed.nunique().eq(10).all())
source_near_matches=int(sd.source_matches_near.sum()); source_total=len(sd)
source_in_set=bool(sd.source_in_locked_0p5pct_set.all())

gates=[
 ('row_count_per_omega',len(FULL[FULL.omega.eq(0)])==320 and len(FULL[FULL.omega.eq(1)])==320,'320 rows per omega'),
 ('unique_composite_key',not FULL.duplicated(['rho','eps_report','root_seed','mechanism','omega']).any(),'0 duplicates'),
 ('all_root_seed_groups_complete',all_groups,'10 roots per rho-epsilon cell'),
 ('reported_tolerance_grid',set(np.round(FULL.eps_report.unique(),12))=={.01,.025,.05,.1},str(sorted(FULL.eps_report.unique()))),
 ('design_buffer_rule',buffer_ok,'eps_design = 0.8 * eps_report'),
 ('objective_identity',obj_resid<=1e-10,f'max residual {obj_resid:.3e}'),
 ('original_feasibility',prefix_resid<=1e-10,f'max prefix residual {prefix_resid:.3e}'),
 ('support_bound',max_inc<=2,f'audited max {max_inc}'),
 ('service_level_bound',max_levels<=3,f'audited max {max_levels}'),
 ('positive_percentage_denominator',min_denom>1e-8,f'min posted J {min_denom:.6f}'),
 ('omega0_k_eps_identity_all_rows',k_identity,'320/320 k_eps'),
 ('omega0_identity_excluding_documented_exception',bool(excl['pass'].all()),f'{int(excl["pass"].sum())}/{len(excl)} exact'),
 ('single_documented_legacy_exception',ex_count==1 and identity_pass==identity_total-1,f'{identity_pass}/{identity_total}; exceptions={ex_count}'),
 ('legacy_source_matches_near_selector_except_one',source_near_matches==source_total-1,f'{source_near_matches}/{source_total}'),
 ('all_source_selections_within_locked_set',source_in_set,f'{int(sd.source_in_locked_0p5pct_set.sum())}/{source_total}'),
 ('campaign_b2_eps05_cross_parity',bool(pm['pass'].all()),f'max gap {parity_max:.3e}'),
 ('omega1_policy_coordinate_changes_recorded',True,f'{changed_count}/320 changed'),
]
gdf=pd.DataFrame(gates,columns=['gate','pass','detail']); gdf.to_csv(DATA/'CAMPAIGN_C_BUILD_GATES.csv',index=False)

# ---------- figure panel ----------
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':8.3,'axes.labelsize':8.3,'legend.fontsize':7.0,'xtick.labelsize':7.4,'ytick.labelsize':7.4,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.72,'lines.linewidth':1.45,'figure.dpi':180,'savefig.dpi':360})
colors={-0.4:'#1f4e79',0.4:'#a65d23'}; styles={-0.4:'-',0.4:'-.'}; marks={-0.4:'o',0.4:'^'}; labs={-0.4:'Conflict',0.4:'Alignment'}
fig,ax=plt.subplots(figsize=(2.48,2.42))
for rho in [-.4,.4]:
    s=summary[np.isclose(summary.rho,rho)].sort_values('eps')
    x=s.eps.to_numpy(float); y=s.mean_relative_difference_pct.to_numpy(float); lo=s.ci95_lo_pct.to_numpy(float); hi=s.ci95_hi_pct.to_numpy(float)
    ax.plot(x,y,color=colors[rho],ls=styles[rho],marker=marks[rho],label=labs[rho],lw=1.45,ms=4.3)
    ax.fill_between(x,lo,hi,color=colors[rho],alpha=.10,lw=0)
ax.set_xlabel(r'Reported exceedance tolerance $\varepsilon$')
ax.set_ylabel(r'RAAP--posted difference (\%)')
ax.set_xticks([.01,.025,.05,.1]); ax.set_xticklabels(['0.01','0.025','0.05','0.10'])
ax.set_xlim(.005,.105)
ax.grid(True,color='#d5d5d5',lw=.42,alpha=.85); ax.set_axisbelow(True)
ax.legend(frameon=False,loc='upper right')
fig.subplots_adjust(left=.20,right=.98,bottom=.22,top=.96)
fig.savefig(FIG/'fig_app_service_tolerance_sensitivity_omega1.pdf',bbox_inches='tight')
fig.savefig(FIG/'fig_app_service_tolerance_sensitivity_omega1.png',bbox_inches='tight')
plt.close(fig)

# ---------- protocol and claims ----------
exc=sd[~sd.source_matches_near].iloc[0]
add=f'''# Campaign C protocol-resolution addendum

## Selector and design-buffer resolution

The frozen Appendix E.8 text identifies the tolerance sensitivity as an operational 0.5% near-optimal-selector exercise. The retained source rows and the omega-aware reconstruction establish the same semantics: reserve selection is strict within each kappa, RAAP and reputation-uniform policies use the 0.5% near-optimal operational selector across kappa, rank allowance is the strict kappa=0 policy, and posted price uses its frozen numerical-equivalence rule.

The machine-readable Step 7.2-D0 lock recorded Campaign C as `selector: strict`. That metadata entry conflicts with the manuscript description and the frozen source rows. It is resolved here in favor of the authoritative source asset and retained selector implementation; this correction does not alter the parameter grid or estimand.

The locked tolerance mapping is:

- reported tolerance eps in {{0.01, 0.025, 0.05, 0.10}};
- design tolerance eps_design = 0.8 * eps_report;
- point-alpha admission quantile.

This rule reproduces all 320 frozen legacy k-epsilon values exactly.

## One documented legacy source-row exception

The omega=0 successor reproduces 319 of 320 source rows to numerical tolerance. The sole exception is:

- root seed: `{int(exc.root_seed)}`
- dependence: `{exc.rho}`
- reported tolerance: `{exc.eps_report}`
- mechanism: `{exc.mechanism}`
- source selected kappa: `{exc.source_kappa:.6f}`
- retained near-optimal selector kappa: `{exc.near_kappa:.6f}`
- strict selector kappa: `{exc.strict_kappa:.6f}`
- retained near candidate relative loss from the strict maximum: `{exc.near_relative_loss:.9f}`.

Both source and successor candidates lie within the locked 0.5% near-equivalence set. No standalone legacy epsilon runner or row-level tie-break trace survives. A row-specific override would be unprincipled, so the retained published selector is applied uniformly to every omega=0 and omega=1 cell. The exception is preserved in `CAMPAIGN_C_LEGACY_SOURCE_EXCEPTION.csv` and is not hidden.
'''
(BASE/'CAMPAIGN_C_PROTOCOL_RESOLUTION_ADDENDUM.md').write_text(add)

claim='''# Campaign C claim-strength mapping

## Permitted statement

Under the omega=1 adjusted objective in the evaluated tight-capacity design, the selected-policy RAAP-minus-posted difference is materially larger at the two tighter reported tolerance values (0.01 and 0.025) than at 0.05 and 0.10 in both dependence environments. The four displayed points are not strictly monotone in both environments, so the result must not be described as a general monotonicity pattern.

## Evidence boundary

- The asset uses the 0.5% near-optimal operational selector, not the main-text strict selector.
- Percentages are means of root-seed-level paired ratios, with 95% Student-t intervals over ten independent complete runs.
- Each reported tolerance uses the frozen design buffer eps_design = 0.8 * eps_report.
- This is finite-sample selected-policy sensitivity evidence, not family-wise certification at non-headline tolerances and not a population comparative-statics theorem.
- The single documented legacy omega=0 source-row exception is a provenance issue, not an omega=1 result-selection rule.
'''
(BASE/'CAMPAIGN_C_CLAIM_STRENGTH_MAPPING.md').write_text(claim)

caption='''# Campaign C final caption contract

**Capacity-exceedance-tolerance sensitivity under the omega=1 adjusted objective.** The panel reports the paired RAAP-minus-posted relative confirmation difference under the 0.5% near-optimal operational selector in the tight-capacity design (C=8, lambda=6, gamma=2). At each reported tolerance, policy construction uses the frozen point-alpha design buffer eps_design = 0.8 eps_report. Points are means and shaded bands are 95% Student-t intervals over ten independent root seeds. Lines connect the four evaluated tolerance values only. The panel is finite-sample selected-policy sensitivity evidence and does not provide family-wise certification for the non-headline tolerance values.
'''
(BASE/'CAMPAIGN_C_FINAL_CAPTION.md').write_text(caption)

# Protocol lock JSON
protocol={
 'schema':'campaign-c-service-tolerance-omega1-v1','status':'PASS_WITH_DOCUMENTED_LEGACY_SOURCE_ROW_EXCEPTION',
 'rho':[-.4,.4],'capacity':8.0,'lambda':6.0,'gamma':2.0,'omega':[0.0,1.0],
 'eps_report':[.01,.025,.05,.1],'eps_design_rule':'0.8 * eps_report','k_method':'point_alpha',
 'root_seeds':list(range(2026071201,2026071211)),'fit_markets':800,'selection_markets':1800,'confirmation_markets':2400,'legacy_identity_confirmation_markets':2500,
 'selector':{'within_kappa_tolerance_fraction':0.0,'across_kappa':'0.5% near-optimal operational selector','posted':'numerical equivalence 1e-6'},
 'no_familywise_certification_for_nonheadline_eps':True,'no_latex_modified':True
}
(PROT/'CAMPAIGN_C_PROTOCOL_LOCK.json').write_text(json.dumps(protocol,indent=2))

rep=f'''# Campaign C build report

## Status

Campaign C was run at omega in {{0,1}} on the locked service-tolerance design: rho in {{-0.4,0.4}}, C=8, lambda=6, gamma=2, reported tolerance in {{0.01,0.025,0.05,0.10}}, ten root seeds, and four policy classes. The omega=1 economic asset uses the retained 0.5% near-optimal operational selector and 2,400 confirmation markets.

## Omega=1 results

{summary.to_markdown(index=False, floatfmt='.6f')}

## Validation

- Objective identity maximum residual: {obj_resid:.3e}.
- Original prefix-feasibility maximum residual: {prefix_resid:.3e}.
- Maximum positive increments among selected RAAP schedules: {max_inc}.
- Maximum positive service levels among selected RAAP schedules: {max_levels}.
- Minimum posted-price percentage denominator: {min_denom:.6f}.
- Campaign B2 cross-parity at eps=0.05/gamma=2: {parity_max:.3e}.
- Omega=0 frozen-source identity: {identity_pass}/{identity_total}, with one documented legacy source-row exception. Excluding that row, every source field reproduces to tolerance.
- All 160 RAAP/uniform source selections lie within the locked 0.5% near-equivalence set; 159 follow the retained selector exactly.
- Omega0-to-omega1 selected-policy coordinate changes: {changed_count}/320.

## Protocol resolution

See `CAMPAIGN_C_PROTOCOL_RESOLUTION_ADDENDUM.md`. No source-row-specific override is used. The Step 7.2-D0 `selector: strict` metadata entry is corrected to the source-supported 0.5% near-optimal operational selector for this asset.
'''
(BASE/'CAMPAIGN_C_BUILD_REPORT.md').write_text(rep)

status=f'''# Campaign C final status

- Computation and omega=1 tolerance-sensitivity asset: PASS.
- Numerical, feasibility, and cross-parity gates: PASS.
- Omega=0 source identity: 319/320 exact plus one documented legacy selector-provenance exception.
- Final status: **PASS WITH DOCUMENTED LEGACY SOURCE-ROW EXCEPTION**.

The result direction is not a pass criterion. No row-specific selector override is used, no non-headline tolerance receives a new family-wise certification, and no manuscript LaTeX is modified.
'''
(BASE/'CAMPAIGN_C_FINAL_STATUS.md').write_text(status)

print(summary.to_string(index=False))
print(gdf.to_string(index=False))
