from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from affected_selection_common import read_json, sha256_file, write_json
from build_final_shared_evaluation_protocol import CONFIG_RELATIVE
from final_evaluation_common import affected_behavior, generate_sample, model_config, read_csv, write_csv


def _same(left: Any, right: float) -> bool:
    return bool(np.isclose(float(left), float(right), atol=1e-12, rtol=0.0))


def _evaluate_group(plan: Mapping[str, Any], headline: list[dict[str, str]],
                    affected: list[dict[str, Any]], defaults: Mapping[str, Any],
                    risk_config: Mapping[str, Any]) -> dict[str, Any]:
    from ecr_raap.e2_risk import exact_risk_record, streaming_market_hash
    from ecr_raap.family_verification import realized_loads

    definition = json.loads(plan["definition_json"])
    cfg = model_config(defaults, **definition)
    samples = generate_sample(int(plan["markets"]), cfg, float(plan["rho"]),
                              float(plan["tau"]), int(plan["seed"]))
    sample_hash = streaming_market_hash(samples)
    task = str(plan["task"])
    family = str(plan["risk_family"])
    family_size = int(plan["family_size"])
    if task == "risk_headline":
        members: list[tuple[dict[str, Any], dict[str, Any], bool]] = [
            (row, json.loads(row["behavior_json"]), True)
            for row in headline
            if int(row["root_seed"]) == int(plan["root_seed"])
            and _same(row["rho"], float(plan["rho"]))
        ]
    elif task == "risk_common_shock":
        candidates = [row for row in affected if row.get("task") == "common_shock"
                      and int(row["root_seed"]) == int(plan["root_seed"])
                      and _same(row["tau"], float(plan["tau"]))]
        members = [(row, affected_behavior(row["final_policy"]),
                    row["policy_class"] == "correlation_aware_raap") for row in candidates]
    elif task == "risk_g3_capacity":
        candidates = [row for row in affected if row.get("task") == "g3_capacity"
                      and int(row["root_seed"]) == int(plan["root_seed"])
                      and _same(row["rho"], float(plan["rho"]))
                      and _same(row["tau"], float(plan["tau"]))]
        members = [(row, affected_behavior(row["final_policy"]), True) for row in candidates]
    else:
        raise KeyError(task)

    records: list[dict[str, Any]] = []
    for row, behavior, formal_member in members:
        lam = float(row.get("lambda", defaults["lambda"]))
        gamma = float(row.get("gamma", defaults["gamma"]))
        loads = realized_loads(samples, cfg, behavior, gamma=gamma, liability_price=lam)
        stats = exact_risk_record(
            loads, float(cfg.capacity), float(risk_config["epsilon_report"]),
            pointwise_confidence=float(risk_config["pointwise_confidence"]),
            familywise_alpha=float(risk_config["families"][family]["familywise_alpha"]),
            family_size=family_size,
        )
        policy_class = str(row["policy_class"])
        if task == "risk_g3_capacity":
            cell = (f"rho={float(row['rho']):+.1f}|tau={float(row['tau']):g}|"
                    f"sla={row['sla_method']}|floor={float(row['quota_floor']):g}|"
                    f"omega={float(row['omega']):g}")
            target_id = f"g3_{row['root_seed']}_{stable_target_key(row)}"
        elif task == "risk_common_shock":
            cell = f"tau={float(row['tau']):g}|class={policy_class}"
            target_id = f"common_{row['root_seed']}_{float(row['tau']):g}_{policy_class}"
        else:
            cell = f"rho={float(row['rho']):+.1f}|class={policy_class}"
            target_id = str(row["target_id"])
        records.append({
            "risk_family": family, "formal_family_member": bool(formal_member),
            "target_id": target_id, "analysis_cell": cell,
            "root_seed": int(row["root_seed"]), "rho": float(row["rho"]),
            "tau": float(row.get("tau", 0.0)), "policy_class": policy_class,
            "sla_method": row.get("sla_method"), "quota_floor": row.get("quota_floor"),
            "omega": float(row.get("omega", defaults["omega"])),
            "source_policy_hash": str(row.get("final_policy_hash", row.get("source_policy_hash", ""))),
            "sample_group_id": plan["group_id"], "sample_seed": int(plan["seed"]),
            "sample_hash": sample_hash, "family_size": family_size,
            "familywise_alpha": float(risk_config["families"][family]["familywise_alpha"]),
            "alpha_per_target": float(risk_config["families"][family]["alpha_per_target"]),
            "epsilon_report": float(risk_config["epsilon_report"]),
            **stats,
        })
    return {"schema": "raap-final-risk-group-v1", "task": task,
            "risk_family": family, "group_id": plan["group_id"],
            "sample_seed": int(plan["seed"]), "sample_hash": sample_hash,
            "records": records}


def stable_target_key(row: Mapping[str, Any]) -> str:
    from affected_selection_common import stable_json_hash

    return stable_json_hash({
        "rho": row["rho"], "tau": row["tau"], "sla_method": row["sla_method"],
        "quota_floor": row["quota_floor"], "omega": row["omega"],
        "policy_hash": row["final_policy_hash"],
    })[:20]


def run(revision_root: Path, package_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    lock = read_json(revision_root / config["execution"]["protocol_lock"])
    activation = read_json(revision_root / config["execution"]["activation_file"])
    if activation.get("protocol_sha256") != lock.get("protocol_sha256"):
        raise AssertionError("risk evaluation activation does not match protocol")
    plan_path = revision_root / "protocol" / "FINAL_EVALUATION_RISK_SEED_PLAN.csv"
    if sha256_file(plan_path) != lock["risk_seed_plan_sha256"]:
        raise AssertionError("risk seed plan changed after lock")
    plans = read_csv(plan_path)
    headline = read_csv(revision_root / config["sources"]["headline_family"])
    affected = read_json(revision_root / config["sources"]["affected_policies"])["records"]
    output = revision_root / config["execution"]["output_directory"]
    checkpoint = output / "risk" / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    for index, plan in enumerate(plans, start=1):
        path = checkpoint / f"{plan['group_id']}.json"
        if not path.exists():
            write_json(path, _evaluate_group(
                plan, headline, affected, config["model_defaults"], config["risk_evaluation"]
            ))
        if index % 10 == 0 or index == len(plans):
            print(f"risk groups {index}/{len(plans)}", flush=True)

    documents = [read_json(path) for path in sorted(checkpoint.glob("*.json"))]
    if len(documents) != 120:
        raise AssertionError("risk checkpoints do not cover 120 groups")
    records = [row for doc in documents for row in doc["records"]]
    expected = {"headline": 240, "common_shock_correlation_aware": 120, "g3_capacity": 680}
    actual = {family: sum(row["risk_family"] == family for row in records) for family in expected}
    if actual != expected:
        raise AssertionError(f"risk target counts mismatch: {actual}")
    formal = {
        family: sum(row["risk_family"] == family and bool(row["formal_family_member"]) for row in records)
        for family in expected
    }
    if formal != {"headline": 240, "common_shock_correlation_aware": 40, "g3_capacity": 680}:
        raise AssertionError(f"formal risk-family counts mismatch: {formal}")
    hashes = [doc["sample_hash"] for doc in documents]
    known = {r["sample_hash"].lower() for r in read_csv(
        package_root / config["sources"]["g4_consumed_hashes"]
    )}
    economic_manifest = read_csv(output / "economic" / "sample_manifest.csv")
    economic_hashes = {r["sample_hash"].lower() for r in economic_manifest}
    if len(set(hashes)) != len(hashes) or any(h.lower() in known or h.lower() in economic_hashes for h in hashes):
        raise AssertionError("fresh risk sample hash collision")
    records.sort(key=lambda r: (r["risk_family"], r["analysis_cell"], r["root_seed"], r["target_id"]))
    result_path = output / "risk" / "risk_results.csv"
    sample_path = output / "risk" / "sample_manifest.csv"
    write_csv(result_path, records)
    write_csv(sample_path, [{
        "task": doc["task"], "risk_family": doc["risk_family"],
        "group_id": doc["group_id"], "sample_seed": doc["sample_seed"],
        "sample_hash": doc["sample_hash"],
        "markets": int(next(p["markets"] for p in plans if p["group_id"] == doc["group_id"])),
        "distinct_from_consumed_and_economic_samples": True,
    } for doc in documents])
    receipt = {"schema": "raap-final-risk-evaluation-receipt-v1", "status": "COMPLETE",
               "protocol_sha256": lock["protocol_sha256"], "sample_groups": len(documents),
               "result_records": len(records), "family_record_counts": actual,
               "formal_family_counts": formal, "risk_results_sha256": sha256_file(result_path),
               "sample_manifest_sha256": sha256_file(sample_path)}
    write_json(output / "risk" / "execution_receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Run final independent risk evaluation.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.revision_root.resolve(), args.package_root.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
