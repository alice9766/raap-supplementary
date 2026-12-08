from run_upper_bound import *
from final_evaluation_common import mean_ci

def stats(x,prefix):
    x=np.asarray(x,dtype=float);m,l,h=mean_ci(x)
    return {prefix+'_mean':m,prefix+'_ci_low':l,prefix+'_ci_high':h,prefix+'_min':float(x.min()),prefix+'_max':float(x.max())}

def main():
    start=time.perf_counter();df=pd.read_csv(OUT/'upper_bound_seed_results.csv')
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
    # New upper bound changes the LP feasible set: cross-check fixed-policy
    # objective values against the independent epigraph LP on preset cells.
    from ecr_raap.sparse_solver_omega import solve_sparse_quota_omega
    from ecr_raap.quota_solver_omega import _solve_generic_epigraph_lp
    from ecr_raap.exceedance import admission_count_probabilities,expected_exceedance
    checks=[];cfg=ModelConfig()
    for rho in (-.4,0.,.4):
        fit=sample_markets(800,cfg,rho,int(deterministic_seed(2026071201,'fit')))
        for k in (0.,.5,1.):
            fp=prepare_markets(fit,cfg,k,2.)
            grid=build_refined_threshold_grid(fp.sorted_scores,n_buyers=16,eps_design=.04,refined_points=121,legacy_points=61,include_switches=True)
            tab=estimate_coefficients_on_grid(fp,grid,sla=MARGIN_ONLY)
            ix=int(np.argmin(abs(tab.reserve_quantile-.8)));c=tab.revenue[ix]-6*tab.exposure[ix];prob=admission_count_probabilities(tab.admitted_counts[ix],16);kp=int(tab.k_eps[ix])
            for cap in (3.,6.):
                s=solve_sparse_quota_omega(c,kp,12.,.5,cap,prob,1.)
                lp=_solve_generic_epigraph_lp(c,kp,12.,.5,cap,prob,1.)
                sj=float(c@s['quota']-expected_exceedance(prob,s['quota'],12.));lj=float(c@lp['quota']-expected_exceedance(prob,lp['quota'],12.))
                gap=abs(sj-lj);assert gap<=1e-8
                checks.append({'rho':rho,'kappa':k,'quota_cap':cap,'k_prefix':kp,'sparse_objective':sj,'generic_lp_objective':lj,'absolute_gap':gap})
    pd.DataFrame(checks).to_csv(OUT/'new_cap_solver_checks.csv',index=False,float_format='%.17g')
    import scipy,platform
    receipt={'rows':len(df),'baseline_90_max_J_residual':float(df[df.quota_cap==3].baseline_J_abs_residual.max()),'within_pair_sample_sharing_verified':True,
        'independent_lp_checks':len(checks),'max_lp_objective_gap':max(r['absolute_gap'] for r in checks),'max_selected_levels':int(df.levels.max()),
        'all_180_risk_bounds_below_5pct':bool(df.risk_familywise_verified.all()),'risk_failures':int((~df.risk_familywise_verified).sum()),
        'sample_hashes_differ_from_archive':int((~df.archived_confirmation_byte_hash_matches).sum()),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
        'platform':platform.platform(),'seconds':time.perf_counter()-start,'elapsed_since_first_compute_seconds':time.time()-json.loads((OUT/'compute_clock.json').read_text())['start_epoch']}
    write_json(OUT/'validation_receipt.json',receipt);print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
