from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "certification"))
from common import canonical_json, cp_upper, fmt_rho, sha256_file, sha256_object  # noqa: E402


POLICY_ORDER = [
    "RAAP",
    "rank_allowance",
    "reputation_uniform",
    "posted_price",
    "original_unconditioned_menu",
    "exposure_subtracted",
    "strengthened_score_tiered_menu",
]
BASELINE_CLASS_MAP = {"buyer_selected_menu": "original_unconditioned_menu"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def max_passing_count(trials: int, alpha: float, epsilon: float) -> int:
    last = -1
    for count in range(int(trials) + 1):
        if cp_upper(count, int(trials), float(alpha)) <= float(epsilon):
            last = count
        elif last >= 0:
            break
    return last


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _policy_map(document: dict, expected: int) -> dict[tuple[float, int], dict]:
    policies = document.get("policies")
    if document.get("confirmation_evaluated") is not False:
        raise AssertionError("frozen-policy document must precede confirmation evaluation")
    if not isinstance(policies, list) or len(policies) != expected:
        raise AssertionError(f"expected {expected} frozen policies")
    out: dict[tuple[float, int], dict] = {}
    for policy in policies:
        key = (round(float(policy["rho"]), 12), int(policy["root_seed"]))
        if key in out:
            raise AssertionError("duplicate frozen policy key")
        out[key] = policy
    return out


def _sample_hash_records(source: Path) -> pd.DataFrame:
    """Collect already consumed sample hashes without reading market outcomes."""
    roots = [
        source / "results_baseline" / "certification",
        source / "results_successor" / "g1_additive",
        source / "results_successor" / "g2_score_tiered_menu",
        source / "results_successor" / "g3_capacity",
    ]
    records: list[dict[str, str]] = []
    key_tokens = ("sample_hash", "fit_hash", "selection_hash", "confirmation_hash")
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.csv")):
            try:
                frame = pd.read_csv(path)
            except Exception:
                continue
            for column in frame.columns:
                lower = str(column).lower()
                if not any(token in lower for token in key_tokens):
                    continue
                for value in frame[column].dropna().astype(str):
                    value = value.strip().lower()
                    if HEX64.match(value):
                        records.append({
                            "sample_hash": value,
                            "source_file": str(path.relative_to(source)),
                            "source_field": str(column),
                        })
        for path in sorted(root.rglob("*.json")):
            try:
                payload = _read_json(path)
            except Exception:
                continue

            def visit(value: Any, field: str = "") -> None:
                if isinstance(value, dict):
                    for key, item in value.items():
                        visit(item, str(key))
                elif isinstance(value, list):
                    for item in value:
                        visit(item, field)
                elif isinstance(value, str):
                    lower = field.lower()
                    candidate = value.strip().lower()
                    if any(token in lower for token in key_tokens) and HEX64.match(candidate):
                        records.append({
                            "sample_hash": candidate,
                            "source_file": str(path.relative_to(source)),
                            "source_field": field,
                        })

            visit(payload)
    frame = pd.DataFrame(records)
    if frame.empty:
        raise AssertionError("no consumed sample hashes were discovered")
    return frame.drop_duplicates().sort_values(
        ["sample_hash", "source_file", "source_field"]
    ).reset_index(drop=True)


def _baseline_target(row: pd.Series, dgp: dict, stable_object_hash) -> dict:
    behavior = json.loads(str(row["behavior_json"]))
    if stable_object_hash(behavior) != str(row["behavior_hash"]):
        raise AssertionError("baseline behavior hash mismatch")
    policy_class = BASELINE_CLASS_MAP.get(str(row["policy_class"]), str(row["policy_class"]))
    provenance = {
        "source": "frozen_baseline_five_class_family",
        "source_target_id": str(row["target_id"]),
        "source_behavior_hash": str(row["behavior_hash"]),
        "root_seed": int(row["root_seed"]),
        "policy_class": policy_class,
    }
    return _target_record(
        policy_class,
        int(row["root_seed"]),
        float(row["rho"]),
        behavior,
        dgp,
        provenance,
        stable_object_hash,
    )


def _target_record(
    policy_class: str,
    root_seed: int,
    rho: float,
    behavior: dict,
    dgp_base: dict,
    provenance: dict,
    stable_object_hash,
) -> dict:
    dgp = dict(dgp_base)
    dgp["rho"] = float(rho)
    behavior_hash = stable_object_hash(behavior)
    definition = {
        "behavior": behavior,
        "dgp": dgp,
        "selection_provenance": provenance,
    }
    target_hash = sha256_object(definition)
    return {
        "target_id": f"g4_omega1_{fmt_rho(rho)}_{root_seed}_{policy_class}",
        "verification_target_hash": target_hash,
        "behavior_hash": behavior_hash,
        "root_seed": int(root_seed),
        "rho": float(rho),
        "capacity": float(dgp["capacity"]),
        "lambda": float(dgp["lambda"]),
        "gamma": float(dgp["gamma"]),
        "omega": float(dgp["omega"]),
        "policy_class": policy_class,
        "behavior_json": canonical_json(behavior),
        "dgp_json": canonical_json(dgp),
        "target_definition_json": canonical_json(definition),
        "source_provenance_json": canonical_json(provenance),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/successor/g4_family_verification.json"),
    )
    parser.add_argument("--source-root", type=Path, default=Path("."))
    args = parser.parse_args()
    source = args.source_root.resolve()
    config_path = (source / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    config = _read_json(config_path)
    output = source / str(config["output_directory"])
    if output.exists():
        raise SystemExit(f"G4 output already exists; refusing to overwrite: {output}")
    input_dir = output / "input"
    protocol_dir = output / "protocol"
    precheck_dir = output / "precheck"
    results_dir = output / "results"
    for directory in (input_dir, protocol_dir, precheck_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(source / "code" / "src"))
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.family_verification import realized_loads
    from ecr_raap.intervals import deterministic_seed, stable_object_hash
    from ecr_raap.splits import FIT_TAG, HOLDOUT_TAG, market_sample_hash

    roots = [int(x) for x in config["root_seeds"]]
    rhos = [float(x) for x in config["rho"]]
    if config["policy_classes"] != POLICY_ORDER:
        raise AssertionError("policy-class order differs from the locked G4 contract")
    cfg = ModelConfig(capacity=float(config["capacity"]))
    dgp_base = {
        "n_buyers": int(cfg.n_buyers),
        "capacity": float(cfg.capacity),
        "quota_floor": float(cfg.quota_floor),
        "quota_cap": float(cfg.quota_cap),
        "reliability_floor": float(cfg.reliability_floor),
        "reliability_a": float(cfg.reliability_a),
        "reliability_b": float(cfg.reliability_b),
        "value_mu": float(cfg.value_mu),
        "value_sigma": float(cfg.value_sigma),
        "value_truncation_quantile": float(cfg.value_truncation_quantile),
        "gamma": float(config["gamma"]),
        "lambda": float(config["lambda"]),
        "omega": float(config["omega"]),
        "epsilon_report": float(config["epsilon_report"]),
        "epsilon_design": 0.04,
    }

    baseline_path = source / config["sources"]["baseline_family"]
    additive_path = source / config["sources"]["additive_policies"]
    tiered_path = source / config["sources"]["score_tiered_policies"]
    baseline = pd.read_csv(baseline_path)
    if len(baseline) != 150:
        raise AssertionError("baseline family must contain 150 targets")
    additive_document = _read_json(additive_path)
    tiered_document = _read_json(tiered_path)
    additive = _policy_map(additive_document, 30)
    tiered = _policy_map(tiered_document, 30)

    rows: list[dict] = []
    for _, row in baseline.iterrows():
        rows.append(_baseline_target(row, dgp_base, stable_object_hash))
    for rho in rhos:
        for root_seed in roots:
            key = (round(rho, 12), root_seed)
            add = additive[key]
            add_behavior = {
                "mechanism": "exposure_subtracted_rank_allowance",
                "eta": float(add["eta"]),
                "theta": float(add["theta"]),
                "reserve": float(add["reserve"]),
                "quota": [float(x) for x in add["quota"]],
            }
            add_provenance = {
                "source": str(config["sources"]["additive_policies"]),
                "root_seed": root_seed,
                "rho": rho,
                "fit_hash": str(add["fit_hash"]),
                "selection_hash": str(add["selection_hash"]),
                "source_policy_fingerprint": stable_object_hash(add),
            }
            rows.append(_target_record(
                "exposure_subtracted", root_seed, rho, add_behavior,
                dgp_base, add_provenance, stable_object_hash,
            ))

            menu = tiered[key]
            menu_behavior = {
                "mechanism": "reputation_conditioned_buyer_menu",
                "cut_values": [float(x) for x in menu["cut_values"]],
                "group_menus": [
                    {
                        "group_index": int(group["group_index"]),
                        "thresholds": [float(x) for x in group["thresholds"]],
                        "allowances": [float(x) for x in group["allowances"]],
                        "total_prices": [float(x) for x in group["total_prices"]],
                        "no_trade": bool(group.get("no_trade", False)),
                    }
                    for group in menu["group_menus"]
                ],
                "tie_break": "larger_allowance",
            }
            menu_provenance = {
                "source": str(config["sources"]["score_tiered_policies"]),
                "root_seed": root_seed,
                "rho": rho,
                "fit_hash": str(menu["fit_hash"]),
                "selection_hash": str(menu["selection_hash"]),
                "source_policy_hash": str(menu["policy_hash"]),
                "source_policy_fingerprint": stable_object_hash(menu),
            }
            rows.append(_target_record(
                "strengthened_score_tiered_menu", root_seed, rho,
                menu_behavior, dgp_base, menu_provenance, stable_object_hash,
            ))

    order = {name: index for index, name in enumerate(POLICY_ORDER)}
    manifest = pd.DataFrame(rows)
    manifest["_order"] = manifest["policy_class"].map(order)
    manifest = manifest.sort_values(["rho", "root_seed", "_order"]).drop(
        columns="_order"
    ).reset_index(drop=True)
    if len(manifest) != 210 or manifest["target_id"].duplicated().any():
        raise AssertionError("candidate family must contain 210 unique targets")
    group_sizes = manifest.groupby(["rho", "root_seed"]).size()
    if len(group_sizes) != 30 or not (group_sizes == 7).all():
        raise AssertionError("each root/rho group must contain seven targets")
    if set(manifest["policy_class"]) != set(POLICY_ORDER):
        raise AssertionError("candidate policy classes are incomplete")
    candidate_path = input_dir / "G4_CANDIDATE_SEVEN_CLASS_FAMILY.csv"
    manifest.to_csv(candidate_path, index=False)

    known_hashes = _sample_hash_records(source)
    known_hash_path = input_dir / "G4_CONSUMED_SAMPLE_HASHES.csv"
    known_hashes.to_csv(known_hash_path, index=False)

    fit_markets = int(config["fit_markets"])
    selection_markets = int(config["selection_markets"])
    pooled_markets = fit_markets + selection_markets
    alpha_target = float(config["familywise_alpha"]) / len(manifest)
    epsilon = float(config["epsilon_report"])
    candidate_trials = [int(x) for x in config["precheck"]["verification_market_candidates"]]
    projected_target = float(config["precheck"]["projected_ucb_target"])
    precheck_rows: list[dict] = []
    split_rows: list[dict] = []
    for rho in rhos:
        for root_seed in roots:
            fit_seed = int(deterministic_seed(root_seed, FIT_TAG))
            selection_seed = int(deterministic_seed(root_seed, HOLDOUT_TAG))
            fit = sample_markets(fit_markets, cfg, rho, fit_seed)
            selection = sample_markets(selection_markets, cfg, rho, selection_seed)
            fit_hash = market_sample_hash(fit)
            selection_hash = market_sample_hash(selection)
            for selected_map, label in ((additive, "additive"), (tiered, "score_tiered")):
                policy = selected_map[(round(rho, 12), root_seed)]
                if policy["fit_hash"] != fit_hash or policy["selection_hash"] != selection_hash:
                    raise AssertionError(f"{label} frozen split hash mismatch")
            split_rows.append({
                "root_seed": root_seed,
                "rho": rho,
                "fit_seed": fit_seed,
                "selection_seed": selection_seed,
                "fit_hash": fit_hash,
                "selection_hash": selection_hash,
                "fit_markets": fit_markets,
                "selection_markets": selection_markets,
            })
            group = manifest[
                (manifest["root_seed"] == root_seed)
                & np.isclose(manifest["rho"], rho)
            ]
            for item in group.itertuples(index=False):
                behavior = json.loads(item.behavior_json)
                fit_loads = realized_loads(
                    fit, cfg, behavior,
                    gamma=float(config["gamma"]),
                    liability_price=float(config["lambda"]),
                )
                selection_loads = realized_loads(
                    selection, cfg, behavior,
                    gamma=float(config["gamma"]),
                    liability_price=float(config["lambda"]),
                )
                fit_count = int(np.sum(fit_loads > cfg.capacity + 1e-12))
                selection_count = int(np.sum(selection_loads > cfg.capacity + 1e-12))
                pooled_count = fit_count + selection_count
                pooled_frequency = pooled_count / pooled_markets
                row = {
                    "target_id": item.target_id,
                    "verification_target_hash": item.verification_target_hash,
                    "behavior_hash": item.behavior_hash,
                    "root_seed": root_seed,
                    "rho": rho,
                    "policy_class": item.policy_class,
                    "fit_exceedance_count": fit_count,
                    "fit_markets": fit_markets,
                    "selection_exceedance_count": selection_count,
                    "selection_markets": selection_markets,
                    "pooled_exceedance_count": pooled_count,
                    "pooled_markets": pooled_markets,
                    "pooled_exceedance_frequency": pooled_frequency,
                    "at_or_above_epsilon_report": bool(pooled_frequency >= epsilon),
                }
                for trials in candidate_trials:
                    projected_count = min(trials, int(math.ceil(pooled_frequency * trials)))
                    row[f"projected_count_n{trials}"] = projected_count
                    row[f"projected_adjusted_ucb_n{trials}"] = cp_upper(
                        projected_count, trials, alpha_target
                    )
                precheck_rows.append(row)

    splits = pd.DataFrame(split_rows).sort_values(["rho", "root_seed"])
    split_path = precheck_dir / "G4_FIT_SELECTION_SPLIT_PARITY.csv"
    splits.to_csv(split_path, index=False)
    precheck = pd.DataFrame(precheck_rows)
    precheck["_order"] = precheck["policy_class"].map(order)
    precheck = precheck.sort_values(["rho", "root_seed", "_order"]).drop(
        columns="_order"
    ).reset_index(drop=True)
    precheck_path = precheck_dir / "G4_BOUNDARY_PRECHECK_TARGETS.csv"
    precheck.to_csv(precheck_path, index=False)

    projection_rows = []
    selected_trials: int | None = None
    for trials in candidate_trials:
        column = f"projected_adjusted_ucb_n{trials}"
        tight = precheck.sort_values(
            [column, "target_id"], ascending=[False, True]
        ).iloc[0]
        worst = float(tight[column])
        passes = bool(worst <= projected_target)
        projection_rows.append({
            "candidate_verification_markets": trials,
            "alpha_per_target": alpha_target,
            "projected_ucb_target": projected_target,
            "worst_projected_adjusted_ucb": worst,
            "tightest_target_id": str(tight["target_id"]),
            "tightest_policy_class": str(tight["policy_class"]),
            "tightest_rho": float(tight["rho"]),
            "tightest_root_seed": int(tight["root_seed"]),
            "passes_projected_ucb_target": passes,
        })
        if selected_trials is None and passes:
            selected_trials = trials
    projections = pd.DataFrame(projection_rows)
    projection_path = precheck_dir / "G4_BOUNDARY_PRECHECK_SAMPLE_SIZE_PROJECTION.csv"
    projections.to_csv(projection_path, index=False)

    frequency_failure = bool((precheck["pooled_exceedance_frequency"] >= epsilon).any())
    pass_precheck = selected_trials is not None and not frequency_failure
    precheck_status = {
        "schema": "g4-fit-selection-boundary-precheck-v1",
        "status": "PASS_LOCK_FAMILY" if pass_precheck else "HALT_BEFORE_VERIFICATION",
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "fit_selection_only": True,
        "confirmation_or_verification_outcomes_inspected": False,
        "planning_diagnostic_not_inference": True,
        "targets": len(precheck),
        "pooled_markets_per_target": pooled_markets,
        "alpha_per_target": alpha_target,
        "epsilon_report": epsilon,
        "projected_ucb_target": projected_target,
        "max_pooled_exceedance_frequency": float(precheck["pooled_exceedance_frequency"].max()),
        "targets_at_or_above_epsilon_report": int(frequency_failure and (precheck["pooled_exceedance_frequency"] >= epsilon).sum()),
        "selected_verification_markets": selected_trials,
        "candidate_family_sha256": sha256_file(candidate_path),
        "precheck_targets_sha256": sha256_file(precheck_path),
        "sample_size_projection_sha256": sha256_file(projection_path),
        "split_parity_sha256": sha256_file(split_path),
        "policy_change_after_precheck": "prohibited",
    }
    precheck_status_path = precheck_dir / "G4_BOUNDARY_PRECHECK_STATUS.json"
    _atomic_json(precheck_status_path, precheck_status)

    if not pass_precheck:
        _atomic_json(output / "RUN_RECEIPT.json", {
            "status": "HALT_BEFORE_VERIFICATION",
            "config_sha256": sha256_file(config_path),
            "precheck_status_sha256": sha256_file(precheck_status_path),
            "reason": "fit-selection boundary precheck did not meet the frozen lock rule",
        })
        print(json.dumps(precheck_status, indent=2, sort_keys=True))
        raise SystemExit(2)

    family_path = input_dir / "G4_SEVEN_CLASS_FAMILY_LOCK.csv"
    family_path.write_bytes(candidate_path.read_bytes())
    namespace = str(config["verification"]["seed_namespace"])
    known_seed_values: set[int] = set()
    for path in [
        source / "results_baseline" / "certification" / "protocol" / "STEP_6_2_CERTIFICATION_SEED_PLAN.csv",
        source / "results_baseline" / "certification" / "full_results" / "STEP_6_2_CERTIFICATION_SAMPLE_MANIFEST.csv",
    ]:
        if path.exists():
            frame = pd.read_csv(path)
            for column in ("certification_seed", "confirmation_seed"):
                if column in frame.columns:
                    known_seed_values.update(int(x) for x in frame[column].dropna())
    seed_rows = []
    for rho in rhos:
        for root_seed in roots:
            seed = int(deterministic_seed(root_seed, namespace, f"rho={rho:+.12f}"))
            legacy = {
                int(deterministic_seed(root_seed, tag))
                for tag in ("fit", "holdout", "confirm")
            }
            if seed in legacy or seed in known_seed_values:
                raise AssertionError("fresh G4 seed collides with a consumed seed")
            seed_rows.append({
                "verification_group_id": f"g4_omega1_{fmt_rho(rho)}_{root_seed}",
                "root_seed": root_seed,
                "rho": rho,
                "policy_targets_sharing_sample": 7,
                "verification_markets": int(selected_trials),
                "verification_seed_namespace": namespace,
                "verification_seed": seed,
            })
    seed_plan = pd.DataFrame(seed_rows).sort_values(["rho", "root_seed"])
    seed_path = protocol_dir / "G4_VERIFICATION_SEED_PLAN.csv"
    seed_plan.to_csv(seed_path, index=False)

    max_count = max_passing_count(int(selected_trials), alpha_target, epsilon)
    protocol = {
        "schema": "g4-seven-class-familywise-verification-protocol-v1",
        "status": "LOCKED_BEFORE_FRESH_VERIFICATION_MARKETS",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_journal": "Electronic Commerce Research and Applications (Elsevier; ISSN 1567-4223)",
        "policy_classes": POLICY_ORDER,
        "root_seeds": roots,
        "rho": rhos,
        "target_count": 210,
        "sample_sharing_group_count": 30,
        "verification_markets_per_target": int(selected_trials),
        "alpha_fwer": float(config["familywise_alpha"]),
        "multiplicity_method": "Bonferroni",
        "alpha_per_target": alpha_target,
        "bound": "one-sided exact Clopper-Pearson beta quantile",
        "epsilon_report": epsilon,
        "pass_rule": "familywise-adjusted exact UCB <= epsilon_report for all 210 locked targets",
        "max_passing_exceedance_count": max_count,
        "max_passing_observed_frequency": max_count / int(selected_trials),
        "exact_pass_probability_if_true_p_is_0.045": float(
            binom.cdf(max_count, int(selected_trials), 0.045)
        ),
        "verification_seed_namespace": namespace,
        "sample_sharing_rule": "Seven frozen policies under a common root_seed and rho share one new verification market; Bonferroni remains valid under arbitrary within-group dependence.",
        "precheck_rule": config["precheck"],
        "failure_rule": config["verification"]["failure_rule"],
        "no_reuse_rule": "Verification markets may not select, tune, repair, replace, or economically reevaluate a policy. Any later revised policy requires a new locked family and a new seed namespace.",
        "economic_outcome_prohibition": "Verification markets are used only for S>C and positive-excess severity diagnostics.",
        "config_sha256": sha256_file(config_path),
        "source_baseline_family_sha256": sha256_file(baseline_path),
        "source_additive_policies_sha256": sha256_file(additive_path),
        "source_score_tiered_policies_sha256": sha256_file(tiered_path),
        "family_manifest_sha256": sha256_file(family_path),
        "seed_plan_sha256": sha256_file(seed_path),
        "known_sample_hashes_sha256": sha256_file(known_hash_path),
        "precheck_status_sha256": sha256_file(precheck_status_path),
    }
    protocol_path = protocol_dir / "G4_VERIFICATION_PROTOCOL.json"
    _atomic_json(protocol_path, protocol)
    lock = {
        "schema": "g4-seven-class-protocol-lock-v1",
        "status": "LOCKED_BEFORE_RESULTS",
        "protocol_sha256": sha256_file(protocol_path),
        "family_manifest_sha256": sha256_file(family_path),
        "seed_plan_sha256": sha256_file(seed_path),
        "known_sample_hashes_sha256": sha256_file(known_hash_path),
        "precheck_status_sha256": sha256_file(precheck_status_path),
    }
    lock_path = protocol_dir / "G4_PROTOCOL_LOCK.json"
    _atomic_json(lock_path, lock)
    receipt = {
        "status": "LOCKED_BEFORE_RESULTS",
        "targets": len(manifest),
        "groups": len(seed_plan),
        "selected_verification_markets": int(selected_trials),
        "max_passing_count": max_count,
        "config_sha256": sha256_file(config_path),
        "protocol_lock_sha256": sha256_file(lock_path),
    }
    _atomic_json(output / "RUN_RECEIPT.json", receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
