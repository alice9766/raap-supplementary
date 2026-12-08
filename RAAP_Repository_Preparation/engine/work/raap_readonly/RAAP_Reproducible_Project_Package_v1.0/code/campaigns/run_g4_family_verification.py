from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR / "certification"))
from common import cp_upper, sha256_file, sha256_object  # noqa: E402


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _verify_locked_inputs(source: Path, output: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict, set[str]]:
    sys.path.insert(0, str(source / "code" / "src"))
    from ecr_raap.intervals import stable_object_hash

    input_dir = output / "input"
    protocol_dir = output / "protocol"
    manifest_path = input_dir / "G4_SEVEN_CLASS_FAMILY_LOCK.csv"
    known_hash_path = input_dir / "G4_CONSUMED_SAMPLE_HASHES.csv"
    seed_path = protocol_dir / "G4_VERIFICATION_SEED_PLAN.csv"
    protocol_path = protocol_dir / "G4_VERIFICATION_PROTOCOL.json"
    lock_path = protocol_dir / "G4_PROTOCOL_LOCK.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    required = {
        "protocol_sha256": sha256_file(protocol_path),
        "family_manifest_sha256": sha256_file(manifest_path),
        "seed_plan_sha256": sha256_file(seed_path),
        "known_sample_hashes_sha256": sha256_file(known_hash_path),
    }
    if lock.get("status") != "LOCKED_BEFORE_RESULTS":
        raise AssertionError("G4 protocol is not locked before results")
    for key, actual in required.items():
        if lock.get(key) != actual:
            raise AssertionError(f"locked input changed: {key}")
    if protocol.get("status") != "LOCKED_BEFORE_FRESH_VERIFICATION_MARKETS":
        raise AssertionError("verification protocol status is invalid")
    if protocol["family_manifest_sha256"] != required["family_manifest_sha256"]:
        raise AssertionError("protocol/lock family hashes disagree")

    manifest = pd.read_csv(manifest_path)
    seeds = pd.read_csv(seed_path)
    if len(manifest) != 210 or manifest["target_id"].duplicated().any():
        raise AssertionError("locked family does not contain 210 unique targets")
    if manifest["verification_target_hash"].duplicated().any():
        raise AssertionError("verification target hashes must be unique")
    if len(seeds) != 30 or seeds["verification_seed"].duplicated().any():
        raise AssertionError("verification seed plan must contain 30 unique seeds")
    sizes = manifest.groupby(["rho", "root_seed"]).size()
    if len(sizes) != 30 or not (sizes == 7).all():
        raise AssertionError("locked family groups must each contain seven policies")
    if not (seeds["policy_targets_sharing_sample"] == 7).all():
        raise AssertionError("seed plan does not lock seven-policy sample sharing")
    if not (
        seeds["verification_markets"]
        == int(protocol["verification_markets_per_target"])
    ).all():
        raise AssertionError("verification market counts disagree")

    parity_rows = []
    for row in manifest.itertuples(index=False):
        behavior = json.loads(row.behavior_json)
        definition = json.loads(row.target_definition_json)
        behavior_hash = stable_object_hash(behavior)
        target_hash = sha256_object(definition)
        behavior_pass = behavior_hash == row.behavior_hash
        target_pass = target_hash == row.verification_target_hash
        embedded_pass = definition.get("behavior") == behavior
        parity_rows.append({
            "target_id": row.target_id,
            "root_seed": int(row.root_seed),
            "rho": float(row.rho),
            "policy_class": row.policy_class,
            "behavior_hash_recomputed": behavior_hash,
            "behavior_hash_locked": row.behavior_hash,
            "behavior_hash_pass": behavior_pass,
            "target_hash_recomputed": target_hash,
            "target_hash_locked": row.verification_target_hash,
            "target_hash_pass": target_pass,
            "embedded_behavior_pass": embedded_pass,
            "passed": bool(behavior_pass and target_pass and embedded_pass),
        })
    parity = pd.DataFrame(parity_rows).sort_values(
        ["rho", "root_seed", "policy_class"]
    )
    parity_path = output / "results" / "G4_POLICY_MANIFEST_PARITY.csv"
    parity.to_csv(parity_path, index=False)
    if not parity["passed"].all():
        raise AssertionError("frozen-policy parity failed before market generation")

    known = pd.read_csv(known_hash_path)
    known_hashes = set(known["sample_hash"].astype(str).str.lower())
    if not known_hashes:
        raise AssertionError("consumed-sample hash register is empty")
    audit = {
        "status": "PASS_BEFORE_MARKET_GENERATION",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets": len(manifest),
        "groups": len(seeds),
        "policy_parity_passed": int(parity["passed"].sum()),
        "consumed_sample_hashes": len(known_hashes),
        "policy_parity_sha256": sha256_file(parity_path),
        "protocol_lock_sha256": sha256_file(lock_path),
    }
    _write_json(output / "results" / "G4_PRE_MARKET_AUDIT.json", audit)
    return manifest, seeds, protocol, known_hashes


def _run_group(task: dict) -> tuple[list[dict], dict]:
    source = Path(task["source_root"])
    sys.path.insert(0, str(source / "code" / "src"))
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.family_verification import realized_loads
    from ecr_raap.splits import market_sample_hash

    cfg = ModelConfig(capacity=float(task["capacity"]))
    markets = int(task["verification_markets"])
    samples = sample_markets(
        markets,
        cfg,
        float(task["rho"]),
        int(task["verification_seed"]),
    )
    sample_hash = market_sample_hash(samples)
    if sample_hash.lower() in set(task["known_sample_hashes"]):
        raise AssertionError("fresh G4 sample duplicates a consumed sample")

    rows = []
    for item in task["group"]:
        behavior = json.loads(item["behavior_json"])
        loads = realized_loads(
            samples,
            cfg,
            behavior,
            gamma=float(task["gamma"]),
            liability_price=float(task["lambda"]),
        )
        positive = np.maximum(loads - cfg.capacity, 0.0)
        exceeded = positive > 1e-12
        count = int(exceeded.sum())
        adjusted = cp_upper(count, markets, float(task["alpha_per_target"]))
        pointwise = cp_upper(count, markets, 0.05)
        verified = bool(adjusted <= float(task["epsilon_report"]))
        rows.append({
            "target_id": item["target_id"],
            "verification_target_hash": item["verification_target_hash"],
            "behavior_hash": item["behavior_hash"],
            "root_seed": int(task["root_seed"]),
            "rho": float(task["rho"]),
            "policy_class": item["policy_class"],
            "capacity": float(cfg.capacity),
            "lambda": float(task["lambda"]),
            "gamma": float(task["gamma"]),
            "omega": float(task["omega"]),
            "verification_group_id": task["group_id"],
            "verification_seed_namespace": task["seed_namespace"],
            "verification_seed": int(task["verification_seed"]),
            "verification_sample_hash": sample_hash,
            "verification_markets": markets,
            "exceedance_count": count,
            "observed_exceedance_frequency": count / markets,
            "pointwise_exact_ucb_95": pointwise,
            "bonferroni_alpha_per_target": float(task["alpha_per_target"]),
            "familywise_adjusted_exact_ucb": adjusted,
            "epsilon_report": float(task["epsilon_report"]),
            "mean_positive_excess": float(positive.mean()),
            "mean_normalized_positive_excess": float(positive.mean() / cfg.capacity),
            "max_normalized_positive_excess": float(positive.max(initial=0.0) / cfg.capacity),
            "verification_status": "verified" if verified else "not_verified",
            "verified": verified,
            "protocol_sha256": task["protocol_sha256"],
        })
    sample_row = {
        "verification_group_id": task["group_id"],
        "root_seed": int(task["root_seed"]),
        "rho": float(task["rho"]),
        "policy_targets_sharing_sample": len(task["group"]),
        "verification_markets": markets,
        "verification_seed_namespace": task["seed_namespace"],
        "verification_seed": int(task["verification_seed"]),
        "verification_sample_hash": sample_hash,
        "distinct_from_consumed_sample_hashes": True,
        "not_used_for_policy_selection_or_economic_outcomes": True,
    }
    return rows, sample_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/successor/g4_family_verification.json"),
    )
    parser.add_argument("--source-root", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    source = args.source_root.resolve()
    config_path = (source / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = source / str(config["output_directory"])
    results_dir = output / "results"
    result_path = results_dir / "G4_FAMILYWISE_VERIFICATION_RESULTS.csv"
    sample_path = results_dir / "G4_VERIFICATION_SAMPLE_MANIFEST.csv"
    summary_path = results_dir / "G4_FAMILYWISE_VERIFICATION_SUMMARY.csv"
    validation_path = results_dir / "G4_VERIFICATION_VALIDATION_REPORT.json"
    final_receipt_path = output / "FINAL_RUN_RECEIPT.json"
    for path in (result_path, sample_path, summary_path, validation_path, final_receipt_path):
        if path.exists():
            raise SystemExit(f"formal G4 output exists; refusing to overwrite: {path}")

    manifest, seed_plan, protocol, known_hashes = _verify_locked_inputs(
        source, output
    )
    alpha_target = float(protocol["alpha_per_target"])
    protocol_path = output / "protocol" / "G4_VERIFICATION_PROTOCOL.json"
    tasks = []
    for plan in seed_plan.itertuples(index=False):
        group = manifest[
            (manifest["root_seed"] == int(plan.root_seed))
            & np.isclose(manifest["rho"], float(plan.rho))
        ]
        tasks.append({
            "source_root": str(source),
            "root_seed": int(plan.root_seed),
            "rho": float(plan.rho),
            "verification_seed": int(plan.verification_seed),
            "group_id": plan.verification_group_id,
            "seed_namespace": plan.verification_seed_namespace,
            "verification_markets": int(plan.verification_markets),
            "group": group.to_dict("records"),
            "capacity": float(config["capacity"]),
            "lambda": float(config["lambda"]),
            "gamma": float(config["gamma"]),
            "omega": float(config["omega"]),
            "alpha_per_target": alpha_target,
            "epsilon_report": float(config["epsilon_report"]),
            "protocol_sha256": sha256_file(protocol_path),
            "known_sample_hashes": sorted(known_hashes),
        })

    workers = int(args.workers or config["verification"]["workers"])
    result_rows: list[dict] = []
    sample_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_run_group, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            rows, sample = future.result()
            result_rows.extend(rows)
            sample_rows.append(sample)
            print(
                f"completed root={task['root_seed']} rho={task['rho']:+.1f} "
                f"targets={len(rows)} hash={sample['verification_sample_hash'][:12]}",
                flush=True,
            )

    results = pd.DataFrame(result_rows).sort_values(
        ["rho", "root_seed", "policy_class"]
    ).reset_index(drop=True)
    samples = pd.DataFrame(sample_rows).sort_values(
        ["rho", "root_seed"]
    ).reset_index(drop=True)
    if len(results) != 210 or results["target_id"].duplicated().any():
        raise AssertionError("verification results do not cover the locked family")
    if set(results["target_id"]) != set(manifest["target_id"]):
        raise AssertionError("verification target set differs from the lock")
    if len(samples) != 30 or samples["verification_sample_hash"].duplicated().any():
        raise AssertionError("verification sample manifest is invalid")
    if set(samples["verification_sample_hash"].str.lower()) & known_hashes:
        raise AssertionError("a new verification sample duplicates consumed data")
    results.to_csv(result_path, index=False)
    samples.to_csv(sample_path, index=False)

    summary_rows = []
    for (rho, policy_class), group in results.groupby(
        ["rho", "policy_class"], sort=True
    ):
        tight = group.sort_values(
            ["familywise_adjusted_exact_ucb", "target_id"],
            ascending=[False, True],
        ).iloc[0]
        summary_rows.append({
            "rho": float(rho),
            "policy_class": policy_class,
            "frozen_targets": len(group),
            "verified_targets": int(group["verified"].sum()),
            "failed_targets": int((~group["verified"]).sum()),
            "all_verified": bool(group["verified"].all()),
            "max_observed_exceedance_frequency": float(
                group["observed_exceedance_frequency"].max()
            ),
            "max_pointwise_exact_ucb_95": float(
                group["pointwise_exact_ucb_95"].max()
            ),
            "max_familywise_adjusted_exact_ucb": float(
                group["familywise_adjusted_exact_ucb"].max()
            ),
            "mean_normalized_positive_excess_across_targets": float(
                group["mean_normalized_positive_excess"].mean()
            ),
            "tightest_target_id": str(tight["target_id"]),
            "tightest_root_seed": int(tight["root_seed"]),
            "tightest_exceedance_count": int(tight["exceedance_count"]),
        })
    summary = pd.DataFrame(summary_rows).sort_values(
        ["rho", "policy_class"]
    )
    summary.to_csv(summary_path, index=False)

    failed = int((~results["verified"]).sum())
    status = "FAMILY_VERIFIED" if failed == 0 else "FAMILY_NOT_VERIFIED"
    tightest = results.sort_values(
        ["familywise_adjusted_exact_ucb", "target_id"],
        ascending=[False, True],
    ).iloc[0]
    validation = {
        "schema": "g4-seven-class-verification-validation-v1",
        "status": status,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets": len(results),
        "verified_targets": int(results["verified"].sum()),
        "failed_targets": failed,
        "sample_sharing_groups": len(samples),
        "unique_fresh_sample_hashes": int(samples["verification_sample_hash"].nunique()),
        "fresh_hash_collision_count": 0,
        "verification_markets_per_target": int(protocol["verification_markets_per_target"]),
        "alpha_fwer": float(protocol["alpha_fwer"]),
        "alpha_per_target": alpha_target,
        "epsilon_report": float(protocol["epsilon_report"]),
        "max_observed_exceedance_frequency": float(results["observed_exceedance_frequency"].max()),
        "max_pointwise_exact_ucb_95": float(results["pointwise_exact_ucb_95"].max()),
        "max_familywise_adjusted_exact_ucb": float(results["familywise_adjusted_exact_ucb"].max()),
        "tightest_target_id": str(tightest["target_id"]),
        "tightest_policy_class": str(tightest["policy_class"]),
        "tightest_rho": float(tightest["rho"]),
        "tightest_root_seed": int(tightest["root_seed"]),
        "failure_rule_applied": protocol["failure_rule"],
        "economic_outcomes_computed": False,
        "results_sha256": sha256_file(result_path),
        "sample_manifest_sha256": sha256_file(sample_path),
        "summary_sha256": sha256_file(summary_path),
    }
    _write_json(validation_path, validation)
    code_manifest = {
        "config": {str(config_path.relative_to(source)): sha256_file(config_path)},
        "code": {
            str(Path(__file__).resolve().relative_to(source)): sha256_file(Path(__file__).resolve()),
            "code/src/ecr_raap/family_verification.py": sha256_file(source / "code/src/ecr_raap/family_verification.py"),
            "code/src/ecr_raap/environment.py": sha256_file(source / "code/src/ecr_raap/environment.py"),
            "code/src/ecr_raap/mechanism.py": sha256_file(source / "code/src/ecr_raap/mechanism.py"),
            "code/src/ecr_raap/exposure_subtracted.py": sha256_file(source / "code/src/ecr_raap/exposure_subtracted.py"),
            "code/src/ecr_raap/baseline_posted_menu.py": sha256_file(source / "code/src/ecr_raap/baseline_posted_menu.py"),
        },
        "protocol_lock_sha256": sha256_file(output / "protocol/G4_PROTOCOL_LOCK.json"),
        "results_sha256": sha256_file(result_path),
    }
    _write_json(output / "RUN_CODE_MANIFEST.json", code_manifest)
    receipt = dict(validation)
    receipt["validation_report_sha256"] = sha256_file(validation_path)
    receipt["run_code_manifest_sha256"] = sha256_file(output / "RUN_CODE_MANIFEST.json")
    _write_json(final_receipt_path, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
