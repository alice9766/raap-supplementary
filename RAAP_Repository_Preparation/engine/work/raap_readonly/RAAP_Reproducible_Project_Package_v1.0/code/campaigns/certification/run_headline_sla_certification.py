from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import TOL, cp_upper, sha256_file


def evaluate_loads(samples, behavior: dict, cfg, prepare_markets, choose_from_bundles) -> np.ndarray:
    mechanism = behavior['mechanism']
    if mechanism == 'score_rank_allowance':
        prepared = prepare_markets(samples, cfg, float(behavior['kappa']), 2.0)
        admitted = prepared.sorted_scores >= float(behavior['reserve'])
        quota = np.asarray(behavior['quota'], dtype=float)
        if quota.shape != (cfg.n_buyers,):
            raise AssertionError('score-rank quota vector has wrong length')
        return admitted @ quota
    if mechanism == 'value_threshold_uniform_allowance':
        admitted = np.asarray(samples.valuation) >= float(behavior['price'])
        return admitted.sum(axis=1).astype(float) * float(behavior['quota'])
    if mechanism == 'buyer_selected_posted_menu':
        allowances = np.asarray(behavior['allowances'], dtype=float)
        total_prices = np.asarray(behavior['total_prices'], dtype=float)
        choices = choose_from_bundles(samples.valuation, allowances, total_prices)
        lookup = np.concatenate(([0.0], allowances))
        return lookup[choices].sum(axis=1)
    raise ValueError(mechanism)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    audit = args.audit_root.resolve()
    sys.path.insert(0, str(source / 'code' / 'src'))

    from ecr_raap.baseline_posted_menu import choose_from_bundles
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.splits import market_sample_hash

    manifest_path = audit / 'input' / 'STEP_6_2_HEADLINE_POLICY_FAMILY_LOCK.csv'
    seed_path = audit / 'protocol' / 'STEP_6_2_CERTIFICATION_SEED_PLAN.csv'
    prereg_path = audit / 'protocol' / 'STEP_6_2_CERTIFICATION_PREREGISTRATION.json'
    lock_path = audit / 'protocol' / 'STEP_6_2_PROTOCOL_LOCK.json'
    parity_path = audit / 'results' / 'STEP_6_2_POLICY_MANIFEST_PARITY.csv'
    confirmation_hash_path = audit / 'results' / 'STEP_6_2_CONFIRMATION_SAMPLE_HASHES.csv'
    result_path = audit / 'results' / 'STEP_6_2_SLA_CERTIFICATION_RESULTS.csv'
    sample_path = audit / 'results' / 'STEP_6_2_CERTIFICATION_SAMPLE_MANIFEST.csv'
    summary_path = audit / 'results' / 'STEP_6_2_SLA_CERTIFICATION_SUMMARY.csv'

    if result_path.exists() or sample_path.exists() or summary_path.exists():
        raise SystemExit('certification outputs already exist; refusing to overwrite')

    manifest = pd.read_csv(manifest_path)
    seed_plan = pd.read_csv(seed_path)
    prereg = json.loads(prereg_path.read_text(encoding='utf-8'))
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    parity = pd.read_csv(parity_path)
    confirmation_hashes = pd.read_csv(confirmation_hash_path)
    if lock['status'] != 'LOCKED_BEFORE_RESULTS':
        raise AssertionError('protocol is not locked')
    if lock['preregistration_sha256'] != sha256_file(prereg_path):
        raise AssertionError('preregistration changed after lock')
    if prereg['family_manifest_sha256'] != sha256_file(manifest_path):
        raise AssertionError('family manifest changed after lock')
    if prereg['seed_plan_sha256'] != sha256_file(seed_path):
        raise AssertionError('seed plan changed after lock')
    if len(manifest) != int(prereg['target_count']) or len(seed_plan) != int(prereg['sample_sharing_group_count']):
        raise AssertionError('locked family or seed plan count changed')
    if not parity['passed'].all() or len(parity) != len(manifest):
        raise AssertionError('policy manifest parity must pass before certification')

    old_sample_hashes = set(confirmation_hashes['confirmation_sample_hash'].astype(str))
    for old_path in source.glob('audit/**/SLA_CERTIFICATION_RESULTS.csv'):
        try:
            old = pd.read_csv(old_path)
        except Exception:
            continue
        for col in ('certification_sample_hash', 'certification_split_hash'):
            if col in old.columns:
                old_sample_hashes.update(str(x) for x in old[col].dropna())

    cfg = ModelConfig(capacity=12.0)
    trials = int(prereg['certification_markets_per_target'])
    alpha_target = float(prereg['alpha_per_target'])
    epsilon = float(prereg['epsilon_report'])

    result_rows = []
    sample_rows = []
    for plan in seed_plan.itertuples(index=False):
        root_seed = int(plan.root_seed)
        rho = float(plan.rho)
        group = manifest[(manifest['root_seed'] == root_seed) & np.isclose(manifest['rho'], rho)].copy()
        if len(group) != int(plan.policy_targets_sharing_sample):
            raise AssertionError('certification group size changed')
        cert_seed = int(plan.certification_seed)
        samples = sample_markets(trials, cfg, rho, cert_seed)
        sample_hash = market_sample_hash(samples)
        if sample_hash in old_sample_hashes:
            raise AssertionError('new certification sample duplicates a frozen sample')
        old_sample_hashes.add(sample_hash)
        sample_rows.append({
            'certification_group_id': plan.certification_group_id,
            'root_seed': root_seed,
            'rho': rho,
            'policy_targets_sharing_sample': len(group),
            'certification_markets': trials,
            'certification_seed_namespace': plan.certification_seed_namespace,
            'certification_seed': cert_seed,
            'certification_sample_hash': sample_hash,
            'distinct_from_frozen_confirmation_and_certification_hashes': True,
            'not_used_for_policy_selection_or_economic_outcomes': True,
        })

        # Cache score preparations by kappa within a shared market sample.
        score_groups = {}
        for item in group.itertuples(index=False):
            behavior = json.loads(item.behavior_json)
            if behavior['mechanism'] == 'score_rank_allowance':
                score_groups.setdefault(float(behavior['kappa']), []).append((item, behavior))
        cached_loads = {}
        for kappa, items in score_groups.items():
            prepared = prepare_markets(samples, cfg, kappa, 2.0)
            for item, behavior in items:
                admitted = prepared.sorted_scores >= float(behavior['reserve'])
                cached_loads[item.target_id] = admitted @ np.asarray(behavior['quota'], dtype=float)
            del prepared

        for item in group.itertuples(index=False):
            behavior = json.loads(item.behavior_json)
            if item.target_id in cached_loads:
                loads = np.asarray(cached_loads[item.target_id], dtype=float)
            else:
                loads = np.asarray(evaluate_loads(samples, behavior, cfg, prepare_markets, choose_from_bundles), dtype=float)
            exceeded = loads > float(cfg.capacity) + TOL
            count = int(np.sum(exceeded))
            observed = count / trials
            pointwise = cp_upper(count, trials, 0.05)
            adjusted = cp_upper(count, trials, alpha_target)
            positive = np.maximum(loads - float(cfg.capacity), 0.0)
            result_rows.append({
                'target_id': item.target_id,
                'certification_target_hash': item.certification_target_hash,
                'behavior_hash': item.behavior_hash,
                'root_seed': root_seed,
                'rho': rho,
                'policy_class': item.policy_class,
                'capacity': float(cfg.capacity),
                'lambda': 6.0,
                'gamma': 2.0,
                'omega': 1.0,
                'certification_group_id': plan.certification_group_id,
                'certification_seed_namespace': plan.certification_seed_namespace,
                'certification_seed': cert_seed,
                'certification_sample_hash': sample_hash,
                'certification_markets': trials,
                'exceedance_count': count,
                'observed_exceedance_frequency': observed,
                'pointwise_exact_ucb_95': pointwise,
                'bonferroni_alpha_per_target': alpha_target,
                'familywise_adjusted_exact_ucb': adjusted,
                'epsilon_report': epsilon,
                'mean_expected_excess': float(np.mean(positive)),
                'mean_normalized_positive_excess': float(np.mean(positive) / float(cfg.capacity)),
                'max_normalized_positive_excess': float(np.max(positive, initial=0.0) / float(cfg.capacity)),
                'certification_status': 'certified' if adjusted <= epsilon else 'not_certified',
                'certified': bool(adjusted <= epsilon),
                'preregistration_sha256': sha256_file(prereg_path),
            })
        print(f"completed root={root_seed} rho={rho:+.1f} targets={len(group)} hash={sample_hash[:12]}", flush=True)

    results = pd.DataFrame(result_rows).sort_values(['rho', 'root_seed', 'policy_class']).reset_index(drop=True)
    samples_frame = pd.DataFrame(sample_rows).sort_values(['rho', 'root_seed']).reset_index(drop=True)
    if len(results) != len(manifest) or results['target_id'].duplicated().any():
        raise AssertionError('certification results do not cover the locked family exactly')
    if len(samples_frame) != 30 or samples_frame['certification_sample_hash'].duplicated().any():
        raise AssertionError('certification sample manifest is incomplete or duplicated')
    results.to_csv(result_path, index=False)
    samples_frame.to_csv(sample_path, index=False)

    summary_rows = []
    for (rho, policy_class), group in results.groupby(['rho', 'policy_class'], sort=True):
        tight = group.sort_values(['familywise_adjusted_exact_ucb', 'target_id'], ascending=[False, True]).iloc[0]
        summary_rows.append({
            'rho': float(rho),
            'policy_class': policy_class,
            'frozen_targets': len(group),
            'certified_targets': int(group['certified'].sum()),
            'failed_targets': int((~group['certified']).sum()),
            'all_certified': bool(group['certified'].all()),
            'max_observed_exceedance_frequency': float(group['observed_exceedance_frequency'].max()),
            'max_pointwise_exact_ucb_95': float(group['pointwise_exact_ucb_95'].max()),
            'max_familywise_adjusted_exact_ucb': float(group['familywise_adjusted_exact_ucb'].max()),
            'mean_normalized_positive_excess_across_targets': float(group['mean_normalized_positive_excess'].mean()),
            'tightest_target_id': tight['target_id'],
            'tightest_root_seed': int(tight['root_seed']),
            'tightest_exceedance_count': int(tight['exceedance_count']),
        })
    summary = pd.DataFrame(summary_rows).sort_values(['rho', 'policy_class']).reset_index(drop=True)
    summary.to_csv(summary_path, index=False)
    print(json.dumps({
        'targets': len(results),
        'certified_targets': int(results['certified'].sum()),
        'failed_targets': int((~results['certified']).sum()),
        'max_observed_exceedance_frequency': float(results['observed_exceedance_frequency'].max()),
        'max_pointwise_exact_ucb_95': float(results['pointwise_exact_ucb_95'].max()),
        'max_familywise_adjusted_exact_ucb': float(results['familywise_adjusted_exact_ucb'].max()),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
