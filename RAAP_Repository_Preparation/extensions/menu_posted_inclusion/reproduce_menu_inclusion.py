#!/usr/bin/env python3
"""Repair the menu candidate nesting using only frozen, already evaluated policies.

Run from the package root:
    python extensions/menu_posted_inclusion/reproduce_menu_inclusion.py
No sample generator, optimizer, network access, or manuscript writer is invoked.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import beta, t

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
REV = ROOT / 'engine/work/raap_ecra_revision_v1'
MENU = 'strengthened_score_tiered_menu'
POSTED = 'posted_price'
SOURCES = {
    'c1': REV / 'results/c1/c1_refined121_seed_policy_results.csv',
    'c2': REV / 'results/c2/c2_seed_budget_results.csv',
    'c2_policies': REV / 'results/c2/c2_final_selected_policies.json',
    'freeze': REV / 'results/final_policy_freeze_v1/final_headline_policy_family.csv',
    'economic': REV / 'results/final_shared_evaluation_v1/economic/economic_results.csv',
    'risk': REV / 'results/final_shared_evaluation_v1/risk/risk_results.csv',
    'config': REV / 'configs/final_shared_evaluation_v1.json',
}

def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))

def write_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def key(row):
    return (int(row['root_seed']), float(row['rho']))

def indexed(rows, with_class=False):
    result = {}
    for row in rows:
        k = key(row) + ((row['policy_class'],) if with_class else ())
        assert k not in result, ('duplicate key', k)
        result[k] = row
    return result

def ci(values):
    x = np.asarray(list(values), dtype=float)
    mean = float(x.mean())
    h = float(t.ppf(.975, len(x)-1) * x.std(ddof=1) / math.sqrt(len(x)))
    return mean, mean-h, mean+h

def cp_upper(count, trials, alpha):
    return 1.0 if count == trials else float(beta.ppf(1-alpha, count+1, trials-count))

def bool_value(x):
    return x is True or str(x).lower() == 'true'

def main():
    global ROOT, REV, OUT, SOURCES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='reproduction package root')
    parser.add_argument('--output', type=Path, default=None, help='output directory, defaults to this extension')
    args = parser.parse_args()
    previous_root = ROOT
    ROOT = args.root.resolve()
    SOURCES = {name: ROOT / path.relative_to(previous_root) for name,path in SOURCES.items()}
    REV = ROOT / 'engine/work/raap_ecra_revision_v1'
    OUT = args.output.resolve() if args.output else ROOT / 'extensions/menu_posted_inclusion'
    OUT.mkdir(parents=True,exist_ok=True)
    for path in sorted((REV / 'results/c2/stage_first/runs').glob('*.json')):
        SOURCES['c2_run_'+path.stem] = path
    source_hashes = {k: sha(p) for k,p in SOURCES.items()}
    config = json.loads(SOURCES['config'].read_text())
    rcfg = config['risk_evaluation']['families']['headline']
    family_size = int(rcfg['family_size']); alpha = float(rcfg['alpha_per_target'])
    assert family_size == 240 and abs(alpha-.05/240) < 1e-18
    posted = indexed([r for r in read_csv(SOURCES['c1']) if r['mechanism'] == POSTED])
    c2all = read_csv(SOURCES['c2'])
    menu = indexed([r for r in c2all if r['budget_name'] == 'first_expansion'])
    current = indexed([r for r in c2all if r['budget_name'] == 'current'])
    policies = indexed(json.loads(SOURCES['c2_policies'].read_text())['policies'])
    freeze_rows = read_csv(SOURCES['freeze']); freeze = indexed(freeze_rows, True)
    econ_rows = [r for r in read_csv(SOURCES['economic']) if r['task'] == 'headline']
    econ = indexed(econ_rows, True)
    risk_rows = [r for r in read_csv(SOURCES['risk']) if r['risk_family'] == 'headline']
    risk = indexed(risk_rows, True)
    assert len(posted) == len(menu) == len(policies) == 30
    assert len(econ_rows) == len(risk_rows) == len(freeze_rows) == 240
    original_bound_error = 0.0
    for r in risk_rows:
        assert int(r['family_size']) == 240 and int(r['trials']) == 50000
        assert bool_value(r['formal_family_member'])
        assert abs(float(r['alpha_per_target'])-alpha) < 1e-18
        bound = cp_upper(int(r['violation_count']), int(r['trials']), alpha)
        original_bound_error = max(original_bound_error, abs(bound-float(r['familywise_upper'])))
    assert original_bound_error < 1e-11

    seeds, corrected_policies, replacement, econ_corrected, risk_corrected = [], [], {}, [], []
    decision_checks, boundary_checks = [], []
    for k in sorted(menu, key=lambda x:(x[1],x[0])):
        p,m = posted[k],menu[k]
        assert p['fit_hash'] == m['fit_hash'] and p['selection_hash'] == m['selection_hash']
        assert policies[k]['selected_policy']['policy_hash'] == m['policy_hash']
        assert current[k]['selection_J'] == m['selection_J']
        tag = ('m' if k[1]<0 else 'p') + str(abs(k[1])).replace('.', 'p')
        run = json.loads((REV / f'results/c2/stage_first/runs/root_{k[0]}_rho_{tag}.json').read_text())
        before,after = [r['selected_policy'] for r in run['selected_records']]
        def economic_behavior(policy):
            return {'cut_values':policy['cut_values'], 'group_menus':[
                {name:g[name] for name in ['group_index','thresholds','allowances','total_prices','no_trade']}
                for g in policy['group_menus']]}
        assert before['policy_hash']==current[k]['policy_hash'] and after['policy_hash']==m['policy_hash']
        assert economic_behavior(before)==economic_behavior(after)
        ep,em = econ[k+(POSTED,)],econ[k+(MENU,)]
        rp,rm = risk[k+(POSTED,)],risk[k+(MENU,)]
        fp,fm = freeze[k+(POSTED,)],freeze[k+(MENU,)]
        for frozen, er, rr, s in ((fp,ep,rp,p),(fm,em,rm,m)):
            assert frozen['source_policy_hash'] == er['source_policy_hash'] == rr['source_policy_hash'] == s['policy_hash']
            assert frozen['behavior_hash'] == er['behavior_hash']
            assert digest(json.loads(frozen['behavior_json'])) == frozen['behavior_hash']
        assert ep['sample_hash'] == em['sample_hash']
        assert rp['sample_hash'] == rm['sample_hash']
        assert ep['sample_hash'] != rp['sample_hash']
        assert int(ep['confirmation_markets']) == int(em['confirmation_markets']) == 2400
        assert m['selection_hash'] not in {ep['sample_hash'],rp['sample_hash']}
        behavior = json.loads(fp['behavior_json'])
        quota = json.loads(p['quota_vector'])
        assert len(quota) == 1 and .5 <= quota[0] <= 3.0
        assert quota[0] == behavior['quota'] and float(p['posted_price']) == behavior['price']
        # Preserve the existing threshold evaluator. Do not replace it with a
        # floating-point utility comparator at adjacent representable values.
        price,d = behavior['price'],behavior['quota']
        test_values = [np.nextafter(price,-np.inf),price,np.nextafter(price,np.inf)]
        original_decisions = [float(v) >= price for v in test_values]
        assert original_decisions == [False,True,True]
        boundary_checks.append({'root_seed':k[0],'rho':k[1],'quota':d,'price_hex':float(price).hex(),
                                'quota_hex':float(d).hex(),'threshold_neighbor_checks_passed':True})
        # This comparison is the only rule selecting a policy. Economic and risk
        # outcomes never enter the selection predicate. Exact ties keep old menu.
        use_posted = float(p['selection_J']) > float(m['selection_J'])
        source_class = POSTED if use_posted else MENU
        se = ep if use_posted else em
        sr = rp if use_posted else rm
        sf = fp if use_posted else fm
        ss = p if use_posted else m
        selected_j = float(ss['selection_J'])
        assert selected_j >= float(m['selection_J']) and selected_j >= float(p['selection_J'])
        replacement[k] = source_class
        common = {'root_seed':k[0],'rho':k[1],'selected_source_class':source_class,
                  'selected_source_policy_hash':ss['policy_hash'],
                  'original_menu_policy_hash':m['policy_hash'],'posted_policy_hash':p['policy_hash'],
                  'original_menu_selection_J':float(m['selection_J']),
                  'posted_selection_J':float(p['selection_J']),'selected_selection_J':selected_j,
                  'switched_to_posted':use_posted,'fit_hash':m['fit_hash'],'selection_hash':m['selection_hash'],
                  'economic_sample_hash':se['sample_hash'],'risk_sample_hash':sr['sample_hash'],
                  'evaluation_behavior_hash':sf['behavior_hash']}
        eq_menu = {'cut_values':[],'group_menus':[{'group_index':0,'thresholds':[price],
                   'allowances':[d],'total_prices':[price*d],'no_trade':False}],
                   'tie_break':'larger_allowance'} if use_posted else json.loads(fm['behavior_json'])
        policy = dict(common, evaluation_behavior=json.loads(sf['behavior_json']),
                      equivalent_menu_representation=eq_menu,
                      evaluator='original_posted_value_threshold_v_ge_p' if use_posted else 'original_menu_utility_maximizer',
                      original_frozen_policy_record=sf,
                      original_c2_policy=policies[k]['selected_policy'],
                      posted_complete_policy=fp,
                      selected_policy_hash=ss['policy_hash'])
        policy['corrected_selection_record_hash'] = digest(policy)
        corrected_policies.append(policy)
        raap=econ[k+('RAAP',)]
        r=float(raap['R'])-float(se['R']); l=-6*(float(raap['L'])-float(se['L'])); o=-(float(raap['O_C'])-float(se['O_C']))
        delta=float(raap['J'])-float(se['J'])
        assert abs(r+l+o-delta)<1e-10
        upper=cp_upper(int(sr['violation_count']),int(sr['trials']),alpha)
        seed=dict(common, corrected_selection_record_hash=policy['corrected_selection_record_hash'],
                  menu_J=float(se['J']),menu_R=float(se['R']),menu_L=float(se['L']),menu_O_C=float(se['O_C']),
                  raap_J=float(raap['J']),delta_J=delta,relative_difference_pct=100*delta/float(se['J']),
                  revenue_contribution=r,exposure_cost_contribution=l,excess_cost_contribution=o,
                  original_menu_J=float(em['J']),posted_J=float(ep['J']),
                  confirmation_markets=2400,risk_trials=int(sr['trials']),
                  violation_count=int(sr['violation_count']),violation_frequency=int(sr['violation_count'])/int(sr['trials']),
                  risk_alpha_per_target=alpha,risk_family_size=240,risk_upper=upper,risk_pass=upper<=.05)
        seeds.append(seed)
        decision_checks.append({'root_seed':k[0],'rho':k[1],'selection_maximum_check':True,
                                'old_current_and_expanded_winner_behavior_identical':True,'old_policy_hash_identical':current[k]['policy_hash']==m['policy_hash'],
                                'current_augmented_selection_J':max(float(current[k]['selection_J']),float(p['selection_J'])),
                                'expanded_augmented_selection_J':selected_j,
                                'augmented_stage_objectives_identical':True,'switched_to_posted':use_posted})

    # Keep all 240 named class/replication/environment slots. When menu and posted
    # coincide, their risk count is duplicated across slots without resampling or
    # treating the two slots as independent evidence. The old alpha is retained.
    for old in econ_rows:
        k=key(old); is_menu=old['policy_class']==MENU
        source_class=replacement[k] if is_menu else old['policy_class']
        source=econ[k+(source_class,)]
        new=dict(source)
        new.update(policy_class=old['policy_class'],analysis_cell=old['analysis_cell'],
                   evaluation_id=old['evaluation_id'],
                   reused_source_evaluation_id=source['evaluation_id'],
                   reused_source_policy_class=source_class,
                   original_slot_source_policy_hash=old['source_policy_hash'],
                   correction_applied=is_menu and source_class==POSTED)
        econ_corrected.append(new)
    for old in risk_rows:
        k=key(old);is_menu=old['policy_class']==MENU
        source_class=replacement[k] if is_menu else old['policy_class']
        source=risk[k+(source_class,)]
        new=dict(source)
        upper=cp_upper(int(source['violation_count']),int(source['trials']),alpha)
        new.update(policy_class=old['policy_class'],analysis_cell=old['analysis_cell'],target_id=old['target_id'],
                   family_size=240,alpha_per_target=alpha,familywise_alpha=.05,
                   familywise_upper=upper,familywise_verified=upper<=.05,
                   reused_source_target_id=source['target_id'],reused_source_policy_class=source_class,
                   original_slot_source_policy_hash=old['source_policy_hash'],
                   correction_applied=is_menu and source_class==POSTED)
        risk_corrected.append(new)
    assert len(econ_corrected)==len(risk_corrected)==240
    assert len({r['target_id'] for r in risk_corrected})==240

    summary=[]
    for rho in sorted({s['rho'] for s in seeds}):
        g=[s for s in seeds if s['rho']==rho]
        row={'rho':rho,'roots':len(g),'switched_to_posted':sum(s['switched_to_posted'] for s in g),
             'mean_menu_J':np.mean([s['menu_J'] for s in g]),'mean_raap_J':np.mean([s['raap_J'] for s in g])}
        for metric in ['delta_J','relative_difference_pct','revenue_contribution','exposure_cost_contribution','excess_cost_contribution']:
            av,lo,hi=ci(s[metric] for s in g)
            row.update({f'mean_{metric}':av,f'{metric}_ci95_low':lo,f'{metric}_ci95_high':hi})
        row.update(risk_pass=sum(s['risk_pass'] for s in g),max_risk_frequency=max(s['violation_frequency'] for s in g),
                   max_risk_upper=max(s['risk_upper'] for s in g))
        summary.append(row)
    rs=[]
    for cls in sorted({r['policy_class'] for r in risk_corrected}):
        g=[r for r in risk_corrected if r['policy_class']==cls]
        rs.append({'policy_class':cls,'policies':len(g),'passes':sum(bool_value(r['familywise_verified']) for r in g),
                   'max_frequency_pct':100*max(float(r['violation_frequency']) for r in g),
                   'max_adjusted_upper_pct':100*max(float(r['familywise_upper']) for r in g),'family_size':240,'alpha_per_target':alpha})
    frozen_corrected=[]
    for old in freeze_rows:
        k=key(old);source_class=replacement[k] if old['policy_class']==MENU else old['policy_class']
        source=freeze[k+(source_class,)]
        row=dict(source)
        row.update(policy_class=old['policy_class'],target_id=old['target_id'],
                   reused_source_target_id=source['target_id'],original_slot_source_policy_hash=old['source_policy_hash'],
                   evaluation_status='REUSED_ARCHIVED_CONFIRMATION_AND_RISK',
                   correction_applied=old['policy_class']==MENU and source_class==POSTED)
        row['reused_source_verification_target_hash']=source['verification_target_hash']
        if old['policy_class']==MENU:
            row['verification_target_hash']=digest({
                'schema':'corrected-menu-slot-v1','slot_target_id':row['target_id'],
                'behavior':json.loads(row['behavior_json']),'dgp':json.loads(row['dgp_json']),
                'reused_source_policy_hash':row['source_policy_hash'],
                'selection_rule':'strictly larger selection_J; ties retain original expanded menu'})
        # The behavior/source hash stays unchanged. The new slot wrapper has its
        # own hash and never purports to be the old pre-evaluation freeze.
        row['corrected_slot_record_hash']=digest(row)
        frozen_corrected.append(row)

    assert len({r['verification_target_hash'] for r in frozen_corrected})==240
    write_csv('corrected_menu_seed_results.csv',seeds)
    write_csv('corrected_menu_summary.csv',summary)
    write_csv('corrected_headline_economic_results.csv',econ_corrected)
    write_csv('corrected_headline_risk_results.csv',risk_corrected)
    write_csv('corrected_headline_risk_summary.csv',rs)
    write_csv('corrected_headline_policy_slots.csv',frozen_corrected)
    write_csv('posted_boundary_checks.csv',boundary_checks)
    write_csv('selection_checks.csv',decision_checks)
    write_json('corrected_menu_policies.json',{'schema':'raap-menu-posted-inclusion-v1','selection_rule':'posted selection_J > original expanded menu selection_J; exact ties retain original menu',
        'uses_new_samples':False,'confirmation_status':'reuse of previously inspected archived independent confirmation samples, not a new blind confirmation',
        'policies':corrected_policies})
    passes=sum(bool_value(r['familywise_verified']) for r in risk_corrected)
    old_passes=sum(bool_value(r['familywise_verified']) for r in risk_rows)
    validation={'status':'PASS','source_files':{k:{'path':str(p.relative_to(ROOT)),'sha256':source_hashes[k]} for k,p in SOURCES.items()},
        'source_files_unchanged':all(sha(p)==source_hashes[k] for k,p in SOURCES.items()),
        'replications':30,'replaced_menu_policies':sum(s['switched_to_posted'] for s in seeds),
        'fit_selection_confirmation_risk_hash_checks':'all pass',
        'exact_original_posted_evaluator_retained':True,'threshold_boundary_checks':90,
        'all_original_C2_current_and_expanded_winner_behaviors_identical':True,
        'original_current_expanded_policy_hash_differences':sum(not d['old_policy_hash_identical'] for d in decision_checks),
        'all_augmented_current_expanded_objectives_identical':True,
        'selection_uses_economic_or_risk_results':False,
        'new_market_samples':0,'new_policy_searches':0,
        'headline_family_slots':240,'headline_original_passes':old_passes,'headline_corrected_passes':passes,
        'alpha_per_target':alpha,'familywise_alpha':.05,'original_CP_bound_max_abs_error':original_bound_error,
        'confirmation_status':'reused archived 2400-market confirmation outcomes after audit; no new blind validation',
        'menu_expansion_interpretation':'old candidate libraries were stable under the recorded expansion; adding the complete posted policy is a separate candidate-nesting correction',
        'outputs':[p.name for p in sorted(OUT.glob('*.csv'))]+['corrected_menu_policies.json']}
    write_json('validation.json',validation)
    write_json('manuscript_updates.json',{'D11_panel_A':summary,'D12_reference_family_passes':passes,'D12_reference_family_size':240,
        'D12_menu_row':next(r for r in rs if r['policy_class']==MENU),
        'main_6_4_relative_payoff_pct':[r['mean_relative_difference_pct'] for r in summary],
        'retain_prior_8_class_slot_count':True})
    print(json.dumps({'status':'PASS','menu_replacements':sum(s['switched_to_posted'] for s in seeds),'headline_risk_passes':passes,'D11':summary},indent=2))

if __name__ == '__main__':
    main()
