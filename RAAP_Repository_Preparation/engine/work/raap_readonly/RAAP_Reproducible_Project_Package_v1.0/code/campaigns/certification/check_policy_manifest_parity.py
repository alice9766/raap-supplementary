from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import parse_json_vector, sha256_file

TOL = 1e-12


def evaluate_loads(samples, behavior: dict, cfg, prepare_markets, choose_from_bundles) -> np.ndarray:
    mechanism = behavior['mechanism']
    if mechanism == 'score_rank_allowance':
        prepared = prepare_markets(samples, cfg, float(behavior['kappa']), 2.0)
        admitted = prepared.sorted_scores >= float(behavior['reserve'])
        return admitted @ np.asarray(behavior['quota'], dtype=float)
    if mechanism == 'value_threshold_uniform_allowance':
        admitted = np.asarray(samples.valuation) >= float(behavior['price'])
        return admitted.sum(axis=1).astype(float) * float(behavior['quota'])
    if mechanism == 'buyer_selected_posted_menu':
        allowances = np.asarray(behavior['allowances'], dtype=float)
        prices = np.asarray(behavior['total_prices'], dtype=float)
        choices = choose_from_bundles(samples.valuation, allowances, prices)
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
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.splits import market_sample_hash

    manifest_path = audit / 'input' / 'STEP_6_2_HEADLINE_POLICY_FAMILY_LOCK.csv'
    prereg_path = audit / 'protocol' / 'STEP_6_2_CERTIFICATION_PREREGISTRATION.json'
    lock_path = audit / 'protocol' / 'STEP_6_2_PROTOCOL_LOCK.json'
    manifest = pd.read_csv(manifest_path)
    prereg = json.loads(prereg_path.read_text(encoding='utf-8'))
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock['status'] != 'LOCKED_BEFORE_RESULTS' or lock['preregistration_sha256'] != sha256_file(prereg_path):
        raise AssertionError('protocol lock invalid')
    if prereg['family_manifest_sha256'] != sha256_file(manifest_path):
        raise AssertionError('family manifest changed after lock')

    cfg = ModelConfig(capacity=12.0)
    rows = []
    group_hashes = []
    for (rho, root_seed), group in manifest.groupby(['rho', 'root_seed'], sort=True):
        root_seed = int(root_seed)
        rho = float(rho)
        confirm_seed = int(deterministic_seed(root_seed, 'confirm'))
        samples = sample_markets(2400, cfg, rho, confirm_seed)
        sample_hash = market_sample_hash(samples)
        group_hashes.append({'root_seed': root_seed, 'rho': rho, 'confirmation_seed': confirm_seed, 'confirmation_sample_hash': sample_hash})
        for item in group.itertuples(index=False):
            behavior = json.loads(item.behavior_json)
            loads = np.asarray(evaluate_loads(samples, behavior, cfg, prepare_markets, choose_from_bundles), dtype=float)
            count = int(np.sum(loads > cfg.capacity + TOL))
            expected_count = int(round(float(item.source_confirmation_exceedance_probability) * int(item.source_confirmation_markets)))
            regenerated = count / 2400.0
            rows.append({
                'target_id': item.target_id,
                'certification_target_hash': item.certification_target_hash,
                'root_seed': root_seed,
                'rho': rho,
                'policy_class': item.policy_class,
                'source_confirmation_markets': int(item.source_confirmation_markets),
                'source_exceedance_count': expected_count,
                'regenerated_exceedance_count': count,
                'source_exceedance_frequency': float(item.source_confirmation_exceedance_probability),
                'regenerated_exceedance_frequency': regenerated,
                'absolute_frequency_gap': abs(regenerated - float(item.source_confirmation_exceedance_probability)),
                'confirmation_sample_hash': sample_hash,
                'passed': bool(count == expected_count),
            })

    results = pd.DataFrame(rows).sort_values(['rho', 'root_seed', 'policy_class']).reset_index(drop=True)
    hashes = pd.DataFrame(group_hashes).sort_values(['rho', 'root_seed']).reset_index(drop=True)
    results_path = audit / 'results' / 'STEP_6_2_POLICY_MANIFEST_PARITY.csv'
    hash_path = audit / 'results' / 'STEP_6_2_CONFIRMATION_SAMPLE_HASHES.csv'
    results.to_csv(results_path, index=False)
    hashes.to_csv(hash_path, index=False)
    summary = {
        'targets': len(results),
        'passed_targets': int(results['passed'].sum()),
        'failed_targets': int((~results['passed']).sum()),
        'max_absolute_frequency_gap': float(results['absolute_frequency_gap'].max()),
        'unique_confirmation_samples': int(hashes['confirmation_sample_hash'].nunique()),
        'status': 'PASS' if results['passed'].all() else 'FAIL',
    }
    summary_path = audit / 'results' / 'STEP_6_2_POLICY_MANIFEST_PARITY_SUMMARY.json'
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not results['passed'].all():
        raise SystemExit('policy manifest parity failed')


if __name__ == '__main__':
    main()
