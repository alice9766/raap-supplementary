from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from common import canonical_json, cp_upper, parse_json_vector, sha256_file, sha256_object, fmt_rho

EXPECTED_GATE2_SHA256 = 'af0bed2320734e59f8e0972b94aac3a2d4387d5c0f7e4233a44062bc7254954f'
POLICY_ORDER = ['RAAP', 'rank_allowance', 'reputation_uniform', 'posted_price', 'buyer_selected_menu']
SEED_NAMESPACE = 'step6-2-headline-omega1-sla-certification-v1'


def max_passing_count(trials: int, alpha: float, epsilon: float) -> int:
    last = -1
    for count in range(trials + 1):
        if cp_upper(count, trials, alpha) <= epsilon:
            last = count
        elif last >= 0:
            return last
    return last


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--gate2-zip', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path, required=True)
    args = parser.parse_args()

    gate2_zip = args.gate2_zip.resolve()
    source = args.source_root.resolve()
    audit = args.audit_root.resolve()
    sys.path.insert(0, str(source / 'code' / 'src'))

    from ecr_raap.baseline_posted_menu import menu_total_prices
    from ecr_raap.config import ModelConfig
    from ecr_raap.intervals import deterministic_seed, stable_object_hash

    actual_gate2_hash = sha256_file(gate2_zip)
    if actual_gate2_hash != EXPECTED_GATE2_SHA256:
        raise AssertionError(f'Gate 2 hash mismatch: {actual_gate2_hash}')

    source_csv = source / 'data' / 'omega_sensitivity' / 'omega_sensitivity_seed_level.csv'
    frame = pd.read_csv(source_csv)
    headline = frame[
        np.isclose(frame['capacity'], 12.0)
        & np.isclose(frame['lambda'], 6.0)
        & np.isclose(frame['gamma'], 2.0)
        & np.isclose(frame['omega'], 1.0)
        & frame['rho'].isin([-0.4, 0.0, 0.4])
    ].copy()
    headline['mechanism'] = pd.Categorical(headline['mechanism'], POLICY_ORDER, ordered=True)
    headline = headline.sort_values(['rho', 'root_seed', 'mechanism']).reset_index(drop=True)
    headline['mechanism'] = headline['mechanism'].astype(str)

    key = ['rho', 'capacity', 'lambda', 'gamma', 'omega', 'root_seed', 'mechanism']
    if len(headline) != 150 or headline[key].duplicated().any():
        raise AssertionError('headline family must contain 150 unique rows')
    sizes = headline.groupby(['rho', 'root_seed']).size()
    if not (sizes == 5).all() or len(sizes) != 30:
        raise AssertionError('each root-seed/rho group must contain five policy classes')
    if set(headline['mechanism']) != set(POLICY_ORDER):
        raise AssertionError('headline policy classes differ from frozen contract')
    if headline['no_trade'].astype(bool).any():
        raise AssertionError('headline family unexpectedly contains a no-trade policy')

    cfg = ModelConfig(capacity=12.0)
    dgp_base = {
        'n_buyers': int(cfg.n_buyers),
        'capacity': float(cfg.capacity),
        'quota_floor': float(cfg.quota_floor),
        'quota_cap': float(cfg.quota_cap),
        'reliability_floor': float(cfg.reliability_floor),
        'reliability_a': float(cfg.reliability_a),
        'reliability_b': float(cfg.reliability_b),
        'value_mu': float(cfg.value_mu),
        'value_sigma': float(cfg.value_sigma),
        'value_truncation_quantile': float(cfg.value_truncation_quantile),
        'gamma': 2.0,
        'lambda': 6.0,
        'omega': 1.0,
        'epsilon_report': 0.05,
        'epsilon_design': 0.04,
    }

    rows = []
    for row in headline.itertuples(index=False):
        mechanism = str(row.mechanism)
        if mechanism in {'RAAP', 'rank_allowance', 'reputation_uniform'}:
            behavior = {
                'mechanism': 'score_rank_allowance',
                'kappa': float(row.kappa),
                'reserve': float(row.reserve),
                'quota': parse_json_vector(row.quota_vector),
            }
        elif mechanism == 'posted_price':
            quota = parse_json_vector(row.quota_vector)
            if len(quota) != 1:
                raise AssertionError('posted-price quota must have length one')
            behavior = {
                'mechanism': 'value_threshold_uniform_allowance',
                'price': float(row.posted_price),
                'quota': float(quota[0]),
            }
        elif mechanism == 'buyer_selected_menu':
            thresholds = np.asarray(parse_json_vector(row.menu_thresholds), dtype=float)
            allowances = np.asarray(parse_json_vector(row.menu_allowances), dtype=float)
            total_prices = menu_total_prices(thresholds, allowances)
            behavior = {
                'mechanism': 'buyer_selected_posted_menu',
                'thresholds': thresholds.tolist(),
                'allowances': allowances.tolist(),
                'total_prices': total_prices.tolist(),
                'tie_break': 'larger_allowance',
            }
        else:
            raise ValueError(mechanism)

        dgp = dict(dgp_base)
        dgp['rho'] = float(row.rho)
        selection_provenance = {
            'root_seed': int(row.root_seed),
            'seed_index': int(row.seed),
            'reported_policy_class': mechanism,
            'reserve_quantile': None if pd.isna(row.reserve_quantile) else float(row.reserve_quantile),
            'posted_price_quantile': None if pd.isna(row.posted_price_quantile) else float(row.posted_price_quantile),
            'effective_menu_tiers': int(row.effective_menu_tiers),
            'source_confirmation_exceedance_probability': float(row.confirmation_exceedance_probability),
            'source_confirmation_markets': int(row.confirmation_markets),
        }
        behavior_hash = stable_object_hash(behavior)
        target_definition = {
            'behavior': behavior,
            'dgp': dgp,
            'selection_provenance': selection_provenance,
        }
        target_hash = sha256_object(target_definition)
        target_id = f"omega1_{fmt_rho(float(row.rho))}_{int(row.root_seed)}_{mechanism}"
        rows.append({
            'target_id': target_id,
            'certification_target_hash': target_hash,
            'behavior_hash': behavior_hash,
            'root_seed': int(row.root_seed),
            'seed': int(row.seed),
            'rho': float(row.rho),
            'capacity': 12.0,
            'lambda': 6.0,
            'gamma': 2.0,
            'omega': 1.0,
            'policy_class': mechanism,
            'kappa': None if pd.isna(row.kappa) else float(row.kappa),
            'reserve': None if pd.isna(row.reserve) else float(row.reserve),
            'reserve_quantile': None if pd.isna(row.reserve_quantile) else float(row.reserve_quantile),
            'posted_price': None if pd.isna(row.posted_price) else float(row.posted_price),
            'posted_price_quantile': None if pd.isna(row.posted_price_quantile) else float(row.posted_price_quantile),
            'quota_vector_json': canonical_json(parse_json_vector(row.quota_vector)),
            'menu_thresholds_json': canonical_json(parse_json_vector(row.menu_thresholds)),
            'menu_allowances_json': canonical_json(parse_json_vector(row.menu_allowances)),
            'behavior_json': canonical_json(behavior),
            'dgp_json': canonical_json(dgp),
            'target_definition_json': canonical_json(target_definition),
            'source_confirmation_markets': int(row.confirmation_markets),
            'source_confirmation_exceedance_probability': float(row.confirmation_exceedance_probability),
            'source_row_fingerprint': stable_object_hash(dict(zip(headline.columns, tuple(row)))),
        })

    manifest = pd.DataFrame(rows).sort_values(['rho', 'root_seed', 'policy_class'], key=lambda col: col.map({p:i for i,p in enumerate(POLICY_ORDER)}) if col.name == 'policy_class' else col).reset_index(drop=True)
    if len(manifest) != 150 or manifest['target_id'].duplicated().any() or manifest['certification_target_hash'].duplicated().any():
        raise AssertionError('locked target identifiers/hashes must be unique')

    input_dir = audit / 'input'
    protocol_dir = audit / 'protocol'
    input_dir.mkdir(parents=True, exist_ok=True)
    protocol_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = input_dir / 'STEP_6_2_HEADLINE_POLICY_FAMILY_LOCK.csv'
    manifest.to_csv(manifest_path, index=False)

    # Lock a deterministic sample-sharing plan before any certification markets are drawn.
    old_certification_seeds = set()
    for old_path in source.glob('audit/**/SLA_CERTIFICATION_RESULTS.csv'):
        try:
            old = pd.read_csv(old_path)
        except Exception:
            continue
        for col in ('certification_seed',):
            if col in old.columns:
                old_certification_seeds.update(int(x) for x in old[col].dropna().astype(int))

    seed_rows = []
    for (rho, root_seed), group in manifest.groupby(['rho', 'root_seed'], sort=True):
        root_seed = int(root_seed)
        rho = float(rho)
        cert_seed = int(deterministic_seed(root_seed, SEED_NAMESPACE, f'rho={rho:+.12f}'))
        legacy = {int(deterministic_seed(root_seed, tag)) for tag in (
            'fit', 'holdout', 'confirm', 'score-noise-fit', 'score-noise-holdout',
            'score-noise-confirm', 'incident-fit', 'incident-holdout'
        )}
        legacy.add(int(deterministic_seed(root_seed, 'p0-sla-certification-v1', f'rho={rho:+.12f}')))
        if cert_seed in legacy or cert_seed in old_certification_seeds:
            raise AssertionError('new certification seed collides with a frozen seed')
        seed_rows.append({
            'certification_group_id': f"omega1_{fmt_rho(rho)}_{root_seed}",
            'root_seed': root_seed,
            'rho': rho,
            'policy_targets_sharing_sample': int(len(group)),
            'certification_markets': 50000,
            'certification_seed_namespace': SEED_NAMESPACE,
            'certification_seed': cert_seed,
        })
    seed_plan = pd.DataFrame(seed_rows).sort_values(['rho', 'root_seed']).reset_index(drop=True)
    if len(seed_plan) != 30 or not (seed_plan['policy_targets_sharing_sample'] == 5).all():
        raise AssertionError('seed plan must contain 30 five-policy groups')
    seed_path = protocol_dir / 'STEP_6_2_CERTIFICATION_SEED_PLAN.csv'
    seed_plan.to_csv(seed_path, index=False)

    trials = 50000
    alpha_fwer = 0.05
    family_size = 150
    alpha_per_target = alpha_fwer / family_size
    epsilon_report = 0.05
    max_count = max_passing_count(trials, alpha_per_target, epsilon_report)
    prereg = {
        'schema': 'step-6-2-headline-omega1-sla-certification-preregistration-v1',
        'status': 'LOCKED_BEFORE_CERTIFICATION_RESULTS',
        'locked_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_gate2_zip_sha256': actual_gate2_hash,
        'source_seed_level_csv_sha256': sha256_file(source_csv),
        'headline_environment': {
            'n_buyers': 16, 'capacity': 12.0, 'lambda': 6.0, 'omega': 1.0,
            'gamma': 2.0, 'rho_values': [-0.4, 0.0, 0.4],
            'epsilon_report': 0.05, 'epsilon_design': 0.04,
            'quota_floor': 0.5, 'quota_cap': 3.0,
        },
        'policy_classes': POLICY_ORDER,
        'root_seeds': sorted(int(x) for x in manifest['root_seed'].unique()),
        'target_count': family_size,
        'sample_sharing_group_count': 30,
        'certification_markets_per_target': trials,
        'alpha_fwer': alpha_fwer,
        'multiplicity_method': 'Bonferroni',
        'alpha_per_target': alpha_per_target,
        'bound': 'one-sided exact Clopper-Pearson beta quantile',
        'epsilon_report': epsilon_report,
        'pass_rule': 'familywise_adjusted_exact_ucb <= epsilon_report for all 150 targets',
        'max_passing_exceedance_count': max_count,
        'max_passing_observed_frequency': max_count / trials,
        'exact_pass_probability_if_true_p_is_0.045': float(binom.cdf(max_count, trials, 0.045)),
        'certification_seed_namespace': SEED_NAMESPACE,
        'sample_sharing_rule': 'The five frozen policies under the same root_seed and rho share one new certification market sample; Bonferroni remains valid under arbitrary dependence among policy tests.',
        'no_reuse_rule': 'Certification markets may not be used to select, tune, repair, replace, or economically reevaluate any policy. A revised policy requires a new locked family and a new seed namespace.',
        'economic_outcome_prohibition': 'Certification samples are used only for the event S>C and excess-severity diagnostics; they may not replace confirmation-sample R, L, O, J, gains, percentages, or intervals.',
        'family_manifest_sha256': sha256_file(manifest_path),
        'seed_plan_sha256': sha256_file(seed_path),
    }
    prereg_path = protocol_dir / 'STEP_6_2_CERTIFICATION_PREREGISTRATION.json'
    prereg_path.write_text(json.dumps(prereg, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    lock = {
        'schema': 'step-6-2-headline-omega1-protocol-lock-v1',
        'status': 'LOCKED_BEFORE_RESULTS',
        'preregistration_sha256': sha256_file(prereg_path),
        'family_manifest_sha256': sha256_file(manifest_path),
        'seed_plan_sha256': sha256_file(seed_path),
        'source_gate2_zip_sha256': actual_gate2_hash,
    }
    lock_path = protocol_dir / 'STEP_6_2_PROTOCOL_LOCK.json'
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    (audit / 'SOURCE_GATE2_SHA256.txt').write_text(actual_gate2_hash + '  ECR_RAAP_V8_omega_Step_4.5.4_GATE2_PASS.zip\n', encoding='utf-8')
    print(json.dumps({
        'status': 'LOCKED_BEFORE_RESULTS',
        'targets': len(manifest),
        'groups': len(seed_plan),
        'family_manifest_sha256': sha256_file(manifest_path),
        'seed_plan_sha256': sha256_file(seed_path),
        'preregistration_sha256': sha256_file(prereg_path),
        'protocol_lock_sha256': sha256_file(lock_path),
        'max_passing_count': max_count,
        'power_at_p_0.045': prereg['exact_pass_probability_if_true_p_is_0.045'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
