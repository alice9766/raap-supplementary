"""Re-evaluate saved outer-search and menu policies; no policy selection here."""
from run_upper_bound import *
from final_evaluation_common import mean_ci

def main():
    start=time.perf_counter();cfg=ModelConfig();records=[]
    old=pd.read_csv(REV/'results/c1/c1_seed_policy_results.csv')
    new=pd.read_csv(REV/'results/c1/c1_refined121_seed_policy_results.csv')
    old=old[old.search_version=='refined61_switch']
    for seed in range(2026071201,2026071211):
        for rho in (-.4,0.,.4):
            ep=get_plan('ECONOMIC',seed,rho)
            ec=sample_markets(int(ep.markets),cfg,rho,int(ep.seed));h=streaming_market_hash(ec)
            for label,frame in [('61',old),('121',new)]:
                for row in rows_for(frame,seed,rho).itertuples():
                    if row.mechanism=='posted_price':
                        b={'mechanism':'value_threshold_uniform_allowance','price':float(row.posted_price),'quota':float(json.loads(row.quota_vector)[0])}
                    else: b=behavior(_load(row,cfg))
                    m=evaluate_economic(ec,cfg,b,lam=6.,gamma=2.,omega=1.)
                    records.append({'experiment':'outer','root_seed':seed,'rho':rho,'version':label,'policy_class':row.mechanism,
                        'selection_J':float(row.selection_J),'confirmation_J':m['J'],'confirmation_R':m['R'],'confirmation_L':m['L'],'confirmation_O':m['O_C'],'sample_hash':h,'sample_seed':int(ep.seed),'markets':int(ep.markets)})
            doc=json.loads((REV/f'results/c2/stage_first/runs/root_{seed}_rho_{rho_tag(rho)}.json').read_text())
            for rec in doc['selected_records']:
                p=rec['selected_policy'];b={'mechanism':'reputation_conditioned_buyer_menu','cut_values':p['cut_values'],'group_menus':p['group_menus']}
                m=evaluate_economic(ec,cfg,b,lam=6.,gamma=2.,omega=1.)
                records.append({'experiment':'menu','root_seed':seed,'rho':rho,'version':rec['budget_name'],'policy_class':'reputation_menu',
                    'selection_J':rec['selection_stats']['J'],'confirmation_J':m['J'],'confirmation_R':m['R'],'confirmation_L':m['L'],'confirmation_O':m['O_C'],
                    'sample_hash':h,'sample_seed':int(ep.seed),'markets':int(ep.markets),'cumulative_candidate_count':rec['cumulative_candidate_count']})
        print(f'evaluated saved policies root={seed}',flush=True)
    df=pd.DataFrame(records);df.to_csv(OUT/'refinement_independent_seed_results.csv',index=False,float_format='%.17g')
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
    archived=pd.read_csv(REV/'results/final_shared_evaluation_v1/economic/economic_results.csv')
    archived=archived[archived.task=='headline'];checks=[]
    for exp,version in [('outer','121'),('menu','first_expansion')]:
        g=df[(df.experiment==exp)&(df.version==version)].copy()
        g['original_class']=g.policy_class.map(lambda x:'strengthened_score_tiered_menu' if exp=='menu' else x)
        m=g.merge(archived,left_on=['root_seed','rho','original_class'],right_on=['root_seed','rho','policy_class'])
        assert len(m)==len(g)
        residual=float(abs(m.confirmation_J-m.J).max());assert residual<1e-8
        checks.append({'experiment':exp,'records':len(m),'max_abs_J_residual':residual})
    write_json(OUT/'saved_policy_evaluation_checks.json',checks)
    targeted_count=evaluate_targeted_241(cfg)
    write_json(OUT/'refinement_receipt.json',{'wall_seconds':time.perf_counter()-start,'evaluations':len(df),'outer_groups':12,'menu_groups':3,'targeted_241_evaluations':targeted_count,'new_searches':0,'elapsed_since_first_compute_seconds':time.time()-json.loads((OUT/'compute_clock.json').read_text())['start_epoch']})

def evaluate_targeted_241(cfg):
    from final_evaluation_common import affected_behavior,generate_sample
    records=json.loads((REV/'results/affected_selection_241_v1/selected_policies_pre_evaluation.json').read_text())['records']
    plans=pd.read_csv(REV/'protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv');cache={};out=[]
    for row in records:
        task=row['target_task'];seed=int(row['root_seed']);rho=float(row['rho']);tau=float(row.get('tau',0.))
        key=(task,seed,rho,tau)
        if key not in cache:
            p=rows_for(plans[plans.task==task],seed,rho);p=p[np.isclose(p.tau,tau)];assert len(p)==1
            ep=p.iloc[0];s=generate_sample(int(ep.markets),cfg,rho,tau,int(ep.seed));cache[key]=(s,ep,streaming_market_hash(s))
        s,ep,h=cache[key]
        cap=float(row.get('capacity',row['policy_241'].get('capacity_limit',12.)))
        cc=replace(cfg,capacity=cap,quota_floor=float(row.get('quota_floor',.5)))
        lam=float(row.get('lambda',6.));gamma=float(row.get('gamma',2.));omega=float(row['omega'])
        g={k:row.get(k) for k in ('target_task','rho','tau','capacity','lambda','quota_floor','omega','sla_method','policy_class')}
        gid=json.dumps(g,sort_keys=True)
        for v in ('121','241'):
            m=evaluate_economic(s,cc,affected_behavior(row['policy_'+v]),lam=lam,gamma=gamma,omega=omega)
            out.append({'group':gid,**g,'root_seed':seed,'version':v,'selection_J':row['selected_'+v+'_selection_J'],
                'confirmation_J':m['J'],'sample_hash':h,'sample_seed':int(ep.seed),'markets':int(ep.markets)})
    f=pd.DataFrame(out);f.to_csv(OUT/'targeted_241_independent_seed_results.csv',index=False,float_format='%.17g');summary=[]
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
    return len(f)

def _load(row,cfg):
    from run_c1_refined121 import _load_rank_policy
    return _load_rank_policy(row,cfg)

if __name__=='__main__':main()
