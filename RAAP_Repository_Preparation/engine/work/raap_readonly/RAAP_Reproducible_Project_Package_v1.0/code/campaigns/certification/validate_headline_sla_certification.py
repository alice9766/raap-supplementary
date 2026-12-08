from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import cp_upper, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-root', type=Path, required=True)
    args = parser.parse_args()
    audit = args.audit_root.resolve()

    manifest_path = audit / 'input' / 'STEP_6_2_HEADLINE_POLICY_FAMILY_LOCK.csv'
    seed_path = audit / 'protocol' / 'STEP_6_2_CERTIFICATION_SEED_PLAN.csv'
    prereg_path = audit / 'protocol' / 'STEP_6_2_CERTIFICATION_PREREGISTRATION.json'
    lock_path = audit / 'protocol' / 'STEP_6_2_PROTOCOL_LOCK.json'
    parity_path = audit / 'results' / 'STEP_6_2_POLICY_MANIFEST_PARITY.csv'
    sample_path = audit / 'results' / 'STEP_6_2_CERTIFICATION_SAMPLE_MANIFEST.csv'
    result_path = audit / 'results' / 'STEP_6_2_SLA_CERTIFICATION_RESULTS.csv'
    summary_path = audit / 'results' / 'STEP_6_2_SLA_CERTIFICATION_SUMMARY.csv'

    prereg = json.loads(prereg_path.read_text(encoding='utf-8'))
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    manifest = pd.read_csv(manifest_path)
    seeds = pd.read_csv(seed_path)
    parity = pd.read_csv(parity_path)
    samples = pd.read_csv(sample_path)
    results = pd.read_csv(result_path)
    summary = pd.read_csv(summary_path)

    assertions = {}
    assertions['protocol_locked'] = lock['status'] == 'LOCKED_BEFORE_RESULTS'
    assertions['preregistration_hash'] = lock['preregistration_sha256'] == sha256_file(prereg_path)
    assertions['family_hash'] = prereg['family_manifest_sha256'] == sha256_file(manifest_path)
    assertions['seed_plan_hash'] = prereg['seed_plan_sha256'] == sha256_file(seed_path)
    assertions['target_count'] = len(manifest) == len(results) == 150
    assertions['group_count'] = len(seeds) == len(samples) == 30
    assertions['manifest_parity'] = len(parity) == 150 and bool(parity['passed'].all())
    assertions['unique_targets'] = not results['target_id'].duplicated().any()
    assertions['unique_samples'] = not samples['certification_sample_hash'].duplicated().any()
    assertions['sample_nonreuse'] = bool(samples['distinct_from_frozen_confirmation_and_certification_hashes'].all())
    assertions['not_used_for_selection'] = bool(samples['not_used_for_policy_selection_or_economic_outcomes'].all())
    key = ['rho', 'root_seed', 'policy_class']
    assertions['exact_family_keys'] = set(map(tuple, manifest[key].to_numpy())) == set(map(tuple, results[key].to_numpy()))

    trials = int(prereg['certification_markets_per_target'])
    alpha = float(prereg['alpha_per_target'])
    recomputed_pointwise = np.array([cp_upper(int(x), trials, 0.05) for x in results['exceedance_count']])
    recomputed_adjusted = np.array([cp_upper(int(x), trials, alpha) for x in results['exceedance_count']])
    assertions['pointwise_ucb_recompute'] = bool(np.allclose(recomputed_pointwise, results['pointwise_exact_ucb_95'], atol=1e-14, rtol=1e-14))
    assertions['adjusted_ucb_recompute'] = bool(np.allclose(recomputed_adjusted, results['familywise_adjusted_exact_ucb'], atol=1e-14, rtol=1e-14))
    assertions['certified_flag_recompute'] = bool(np.array_equal(recomputed_adjusted <= 0.05, results['certified'].astype(bool)))
    assertions['frequency_identity'] = bool(np.allclose(results['observed_exceedance_frequency'], results['exceedance_count']/trials, atol=0.0, rtol=0.0))

    passed = all(assertions.values())
    failed_targets = int((~results['certified'].astype(bool)).sum())
    tightest = results.sort_values(['familywise_adjusted_exact_ucb', 'target_id'], ascending=[False, True]).iloc[0]
    all_family_certified = failed_targets == 0

    allowed_claim = (
        'All frozen policies in the omega=1 headline comparison family pass a '
        'Bonferroni family-wise 5% certification against the reported 5% '
        'capacity-exceedance tolerance, based on 50,000 new certification markets per target.'
        if all_family_certified else
        'The omega=1 headline policy family does not pass complete family-wise certification; claims must be narrowed to the observed and target-specific evidence reported in the certification results.'
    )
    prohibited = [
        'Do not extend this certification to all policies in the paper.',
        'Do not extend it to other omega values, C=8 or C=14, score-noise policies, incident-calibrated policies, or legacy reference sensitivities.',
        'Do not use certification markets to replace confirmation-market economic outcomes, gains, percentages, or intervals.',
        'Do not interpret family-wise certification as empirical proof outside the maintained synthetic DGP.',
    ]

    validation = {
        'schema': 'step-6-2-headline-omega1-certification-validation-v1',
        'validated_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'PASS' if passed else 'FAIL',
        'assertions': assertions,
        'locked_targets': len(results),
        'certified_targets': int(results['certified'].sum()),
        'failed_targets': failed_targets,
        'all_family_targets_certified': all_family_certified,
        'max_observed_exceedance_frequency': float(results['observed_exceedance_frequency'].max()),
        'max_pointwise_exact_ucb_95': float(results['pointwise_exact_ucb_95'].max()),
        'max_familywise_adjusted_exact_ucb': float(results['familywise_adjusted_exact_ucb'].max()),
        'tightest_target_id': str(tightest['target_id']),
        'tightest_policy_class': str(tightest['policy_class']),
        'tightest_rho': float(tightest['rho']),
        'tightest_root_seed': int(tightest['root_seed']),
        'tightest_exceedance_count': int(tightest['exceedance_count']),
        'tightest_observed_frequency': float(tightest['observed_exceedance_frequency']),
        'tightest_adjusted_ucb': float(tightest['familywise_adjusted_exact_ucb']),
        'allowed_claim': allowed_claim,
        'prohibited_extensions': prohibited,
        'source_gate2_sha256': prereg['source_gate2_zip_sha256'],
        'preregistration_sha256': sha256_file(prereg_path),
        'family_manifest_sha256': sha256_file(manifest_path),
        'seed_plan_sha256': sha256_file(seed_path),
        'parity_sha256': sha256_file(parity_path),
        'sample_manifest_sha256': sha256_file(sample_path),
        'certification_results_sha256': sha256_file(result_path),
        'summary_sha256': sha256_file(summary_path),
    }
    validation_path = audit / 'results' / 'STEP_6_2_VALIDATION_REPORT.json'
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + '\n', encoding='utf-8')

    report = f"""# Step 6.2 Headline Omega=1 Family-Wise SLA Certification Report

## Decision

**Step 6.2 certification status: {'PASS' if passed and all_family_certified else 'FAIL'}**

- Locked headline policy targets: {len(results)}
- New certification markets per target: {trials:,}
- Bonferroni family size: {int(prereg['target_count'])}
- Per-target alpha: {float(prereg['alpha_per_target']):.12g}
- Certified targets: {int(results['certified'].sum())}
- Failed targets: {failed_targets}

## Tightest target

- Target: `{tightest['target_id']}`
- Policy class: `{tightest['policy_class']}`
- rho: {float(tightest['rho']):+.1f}
- root seed: {int(tightest['root_seed'])}
- Exceedances: {int(tightest['exceedance_count'])}/{trials:,}
- Observed frequency: {float(tightest['observed_exceedance_frequency']):.6f}
- Pointwise one-sided 95% exact UCB: {float(tightest['pointwise_exact_ucb_95']):.6f}
- Bonferroni-adjusted one-sided exact UCB: {float(tightest['familywise_adjusted_exact_ucb']):.6f}

## Family-wide maxima

- Maximum observed exceedance frequency: {float(results['observed_exceedance_frequency'].max()):.6f}
- Maximum pointwise exact UCB: {float(results['pointwise_exact_ucb_95'].max()):.6f}
- Maximum family-wise adjusted exact UCB: {float(results['familywise_adjusted_exact_ucb'].max()):.6f}

## Allowed claim

> {allowed_claim}

## Scope limits

""" + '\n'.join(f'- {x}' for x in prohibited) + f"""

## Integrity checks

- Source Gate 2 SHA-256: `{prereg['source_gate2_zip_sha256']}`
- Policy manifest parity: {int(parity['passed'].sum())}/{len(parity)} targets
- Independent sample groups: {len(samples)}
- Certification sample hashes unique: {samples['certification_sample_hash'].nunique() == len(samples)}
- Certification samples excluded from policy selection and economic outcome replacement: yes

## Validation assertions

""" + '\n'.join(f"- {name}: {'PASS' if value else 'FAIL'}" for name, value in assertions.items()) + '\n'
    report_path = audit / 'STEP_6_2_FAMILYWISE_CERTIFICATION_REPORT.md'
    report_path.write_text(report, encoding='utf-8')

    claim_map = f"""# Step 6.2 Claim-Strength Mapping

## Status

- Technical validation: {'PASS' if passed else 'FAIL'}
- All 150 headline targets certified: {'YES' if all_family_certified else 'NO'}

## Permitted manuscript statement

> {allowed_claim}

## Required qualifiers

- The claim is limited to the locked omega=1 headline comparison family: C=12, lambda=6, gamma=2, three rho environments, ten root seeds, and five selected policy classes.
- Certification uses 50,000 new markets per target and a Bonferroni family-wise 5% protocol.
- Economic outcomes and policy comparisons continue to use the frozen confirmation-market data.

## Prohibited extensions

""" + '\n'.join(f'- {x}' for x in prohibited) + '\n'
    claim_path = audit / 'STEP_6_2_CLAIM_STRENGTH_MAPPING.md'
    claim_path.write_text(claim_map, encoding='utf-8')

    print(json.dumps(validation, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit('validation assertions failed')


if __name__ == '__main__':
    main()
