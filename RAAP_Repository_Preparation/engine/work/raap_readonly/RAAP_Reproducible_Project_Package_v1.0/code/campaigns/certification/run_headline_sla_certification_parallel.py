from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from common import TOL, cp_upper, sha256_file


def _run_group(task: dict) -> tuple[list[dict], dict]:
    source = Path(task['source_root'])
    sys.path.insert(0, str(source / 'code' / 'src'))
    from ecr_raap.baseline_posted_menu import choose_from_bundles
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.splits import market_sample_hash

    cfg = ModelConfig(capacity=12.0)
    trials = int(task['trials'])
    alpha_target = float(task['alpha_target'])
    epsilon = float(task['epsilon'])
    root_seed = int(task['root_seed'])
    rho = float(task['rho'])
    cert_seed = int(task['cert_seed'])
    group = task['group']
    samples = sample_markets(trials, cfg, rho, cert_seed)
    sample_hash = market_sample_hash(samples)
    if sample_hash in set(task['old_sample_hashes']):
        raise AssertionError('new certification sample duplicates a frozen sample')

    score_groups: dict[float, list[tuple[dict, dict]]] = {}
    for item in group:
        behavior = json.loads(item['behavior_json'])
        if behavior['mechanism'] == 'score_rank_allowance':
            score_groups.setdefault(float(behavior['kappa']), []).append((item, behavior))
    loads_by_target: dict[str, np.ndarray] = {}
    for kappa, items in score_groups.items():
        prepared = prepare_markets(samples, cfg, kappa, 2.0)
        for item, behavior in items:
            admitted = prepared.sorted_scores >= float(behavior['reserve'])
            quota = np.asarray(behavior['quota'], dtype=float)
            loads_by_target[item['target_id']] = admitted @ quota
        del prepared

    result_rows = []
    for item in group:
        behavior = json.loads(item['behavior_json'])
        mechanism = behavior['mechanism']
        if item['target_id'] in loads_by_target:
            loads = np.asarray(loads_by_target[item['target_id']], dtype=float)
        elif mechanism == 'value_threshold_uniform_allowance':
            admitted = np.asarray(samples.valuation) >= float(behavior['price'])
            loads = admitted.sum(axis=1).astype(float) * float(behavior['quota'])
        elif mechanism == 'buyer_selected_posted_menu':
            allowances = np.asarray(behavior['allowances'], dtype=float)
            total_prices = np.asarray(behavior['total_prices'], dtype=float)
            choices = choose_from_bundles(samples.valuation, allowances, total_prices)
            lookup = np.concatenate(([0.0], allowances))
            loads = lookup[choices].sum(axis=1)
        else:
            raise ValueError(mechanism)
        exceeded = loads > float(cfg.capacity) + TOL
        count = int(np.sum(exceeded))
        positive = np.maximum(loads - float(cfg.capacity), 0.0)
        adjusted = cp_upper(count, trials, alpha_target)
        result_rows.append({
            'target_id': item['target_id'],
            'certification_target_hash': item['certification_target_hash'],
            'behavior_hash': item['behavior_hash'],
            'root_seed': root_seed,
            'rho': rho,
            'policy_class': item['policy_class'],
            'capacity': float(cfg.capacity),
            'lambda': 6.0,
            'gamma': 2.0,
            'omega': 1.0,
            'certification_group_id': task['group_id'],
            'certification_seed_namespace': task['seed_namespace'],
            'certification_seed': cert_seed,
            'certification_sample_hash': sample_hash,
            'certification_markets': trials,
            'exceedance_count': count,
            'observed_exceedance_frequency': count / trials,
            'pointwise_exact_ucb_95': cp_upper(count, trials, 0.05),
            'bonferroni_alpha_per_target': alpha_target,
            'familywise_adjusted_exact_ucb': adjusted,
            'epsilon_report': epsilon,
            'mean_expected_excess': float(np.mean(positive)),
            'mean_normalized_positive_excess': float(np.mean(positive) / float(cfg.capacity)),
            'max_normalized_positive_excess': float(np.max(positive, initial=0.0) / float(cfg.capacity)),
            'certification_status': 'certified' if adjusted <= epsilon else 'not_certified',
            'certified': bool(adjusted <= epsilon),
            'preregistration_sha256': task['preregistration_sha256'],
        })
    sample_row = {
        'certification_group_id': task['group_id'],
        'root_seed': root_seed,
        'rho': rho,
        'policy_targets_sharing_sample': len(group),
        'certification_markets': trials,
        'certification_seed_namespace': task['seed_namespace'],
        'certification_seed': cert_seed,
        'certification_sample_hash': sample_hash,
        'distinct_from_frozen_confirmation_and_certification_hashes': True,
        'not_used_for_policy_selection_or_economic_outcomes': True,
    }
    return result_rows, sample_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    source = args.source_root.resolve()
    audit = args.audit_root.resolve()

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
    if lock['status'] != 'LOCKED_BEFORE_RESULTS' or lock['preregistration_sha256'] != sha256_file(prereg_path):
        raise AssertionError('protocol lock invalid')
    if prereg['family_manifest_sha256'] != sha256_file(manifest_path) or prereg['seed_plan_sha256'] != sha256_file(seed_path):
        raise AssertionError('locked input changed')
    if not parity['passed'].all() or len(parity) != len(manifest):
        raise AssertionError('policy parity must pass before certification')

    old_sample_hashes = set(confirmation_hashes['confirmation_sample_hash'].astype(str))
    for old_path in source.glob('audit/**/SLA_CERTIFICATION_RESULTS.csv'):
        try:
            old = pd.read_csv(old_path)
        except Exception:
            continue
        for col in ('certification_sample_hash', 'certification_split_hash'):
            if col in old.columns:
                old_sample_hashes.update(str(x) for x in old[col].dropna())

    tasks = []
    for plan in seed_plan.itertuples(index=False):
        group = manifest[(manifest['root_seed'] == int(plan.root_seed)) & np.isclose(manifest['rho'], float(plan.rho))]
        tasks.append({
            'source_root': str(source),
            'root_seed': int(plan.root_seed),
            'rho': float(plan.rho),
            'cert_seed': int(plan.certification_seed),
            'group_id': plan.certification_group_id,
            'seed_namespace': plan.certification_seed_namespace,
            'group': group.to_dict('records'),
            'trials': int(prereg['certification_markets_per_target']),
            'alpha_target': float(prereg['alpha_per_target']),
            'epsilon': float(prereg['epsilon_report']),
            'preregistration_sha256': sha256_file(prereg_path),
            'old_sample_hashes': sorted(old_sample_hashes),
        })

    result_rows = []
    sample_rows = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = {pool.submit(_run_group, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            rows, sample = future.result()
            result_rows.extend(rows)
            sample_rows.append(sample)
            print(f"completed root={task['root_seed']} rho={task['rho']:+.1f} targets={len(rows)} hash={sample['certification_sample_hash'][:12]}", flush=True)

    results = pd.DataFrame(result_rows).sort_values(['rho', 'root_seed', 'policy_class']).reset_index(drop=True)
    samples = pd.DataFrame(sample_rows).sort_values(['rho', 'root_seed']).reset_index(drop=True)
    if len(results) != len(manifest) or results['target_id'].duplicated().any():
        raise AssertionError('results do not cover locked family')
    if len(samples) != 30 or samples['certification_sample_hash'].duplicated().any():
        raise AssertionError('certification sample manifest invalid')
    results.to_csv(result_path, index=False)
    samples.to_csv(sample_path, index=False)

    summary_rows = []
    for (rho, policy_class), group in results.groupby(['rho', 'policy_class'], sort=True):
        tight = group.sort_values(['familywise_adjusted_exact_ucb', 'target_id'], ascending=[False, True]).iloc[0]
        summary_rows.append({
            'rho': float(rho), 'policy_class': policy_class, 'frozen_targets': len(group),
            'certified_targets': int(group['certified'].sum()), 'failed_targets': int((~group['certified']).sum()),
            'all_certified': bool(group['certified'].all()),
            'max_observed_exceedance_frequency': float(group['observed_exceedance_frequency'].max()),
            'max_pointwise_exact_ucb_95': float(group['pointwise_exact_ucb_95'].max()),
            'max_familywise_adjusted_exact_ucb': float(group['familywise_adjusted_exact_ucb'].max()),
            'mean_normalized_positive_excess_across_targets': float(group['mean_normalized_positive_excess'].mean()),
            'tightest_target_id': tight['target_id'], 'tightest_root_seed': int(tight['root_seed']),
            'tightest_exceedance_count': int(tight['exceedance_count']),
        })
    pd.DataFrame(summary_rows).sort_values(['rho', 'policy_class']).to_csv(summary_path, index=False)
    print(json.dumps({
        'targets': len(results), 'certified_targets': int(results['certified'].sum()),
        'failed_targets': int((~results['certified']).sum()),
        'max_observed_exceedance_frequency': float(results['observed_exceedance_frequency'].max()),
        'max_pointwise_exact_ucb_95': float(results['pointwise_exact_ucb_95'].max()),
        'max_familywise_adjusted_exact_ucb': float(results['familywise_adjusted_exact_ucb'].max()),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
