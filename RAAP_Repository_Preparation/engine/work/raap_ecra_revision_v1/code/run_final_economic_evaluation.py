from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from affected_selection_common import read_json, sha256_file, write_json
from build_final_shared_evaluation_protocol import CONFIG_RELATIVE
from final_evaluation_common import (
    affected_behavior, evaluate_economic, generate_sample, group_id, model_config,
    observed_score_sample, read_csv, sample_definition, write_csv,
)


def _same(left: Any, right: Any) -> bool:
    if isinstance(right, float):
        return bool(np.isclose(float(left), right, atol=1e-12, rtol=0.0))
    return left == right


def _record_group_id(task: str, row: Mapping[str, Any], defaults: Mapping[str, Any]) -> str:
    updates: dict[str, Any] = {}
    rho = float(row.get("rho", -0.4))
    tau = float(row.get("tau", 0.0))
    if task == "e3_external":
        updates = {"n_buyers": row["n_buyers"], "capacity": row["capacity"],
                   "value_mu": row["value_mu"], "value_sigma": row["value_sigma"]}
    elif task in {"g3_capacity", "hard_cap", "common_shock"}:
        updates = {"capacity": row["final_policy"].get("capacity_limit", 12.0)}
    elif task == "curvature":
        updates = {"capacity": row["capacity"]}
    cfg = model_config(defaults, **updates)
    return group_id(sample_definition(task, int(row["root_seed"]), cfg, rho, tau))


def _row_parameters(task: str, row: Mapping[str, Any], defaults: Mapping[str, Any]) -> tuple[Any, float, float, float]:
    updates: dict[str, Any] = {}
    lam = float(defaults["lambda"])
    gamma = float(defaults["gamma"])
    omega = float(defaults["omega"])
    if task == "e3_external":
        updates = {"n_buyers": row["n_buyers"], "capacity": row["capacity"],
                   "value_mu": row["value_mu"], "value_sigma": row["value_sigma"]}
    elif task == "campaign_a":
        updates = {"capacity": row["capacity"]}
        lam, gamma, omega = float(row["lambda"]), float(row["gamma"]), float(row["omega"])
    elif task == "g3_capacity":
        updates = {"capacity": row["final_policy"].get("capacity_limit", 12.0),
                   "quota_floor": row["quota_floor"]}
        omega = float(row["omega"])
    elif task == "curvature":
        updates = {"capacity": row["capacity"]}
        gamma = float(row["design_gamma"])
    elif task in {"hard_cap", "common_shock"}:
        updates = {"capacity": row["final_policy"].get("capacity_limit", 12.0)}
    return model_config(defaults, **updates), lam, gamma, omega


def _analysis_cell(task: str, row: Mapping[str, Any], *, sigma: float | None = None,
                   role: str | None = None) -> str:
    if task == "headline":
        return f"rho={float(row['rho']):+.1f}|class={row['policy_class']}"
    if task == "e3_external":
        return f"{row['cell_id']}|class={row['policy_class']}"
    if task == "campaign_a":
        return (f"rho={float(row['rho']):+.1f}|C={float(row['capacity']):g}|"
                f"lambda={float(row['lambda']):g}|class={row['policy_class']}")
    if task == "g3_capacity":
        return (f"rho={float(row['rho']):+.1f}|tau={float(row['tau']):g}|"
                f"sla={row['sla_method']}|floor={float(row['quota_floor']):g}|"
                f"omega={float(row['omega']):g}|class={row['policy_class']}")
    if task == "score_quality":
        return f"sigma={float(sigma):g}|info={row['information_set']}|class={row['policy_class']}"
    if task == "curvature":
        return f"gamma={float(row['design_gamma']):g}|class={row['policy_class']}"
    if task == "hard_cap":
        return f"{row['cell_id']}|role={role or 'hard_cap'}"
    if task == "common_shock":
        return f"tau={float(row['tau']):g}|class={row['policy_class']}"
    raise KeyError(task)


def _result_row(task: str, row: Mapping[str, Any], behavior: Mapping[str, Any], metrics: Mapping[str, Any],
                plan: Mapping[str, Any], sample_hash: str, cfg: Any, lam: float, gamma: float,
                omega: float, analysis_cell: str, *, evaluation_id: str,
                sigma: float | None = None, role: str | None = None) -> dict[str, Any]:
    return {
        "task": task, "evaluation_id": evaluation_id,
        "analysis_cell": analysis_cell, "root_seed": int(row["root_seed"]),
        "rho": float(row.get("rho", -0.4)), "tau": float(row.get("tau", 0.0)),
        "policy_class": str(row["policy_class"]), "evaluation_role": role or "frozen_policy",
        "source_policy_hash": str(row.get("final_policy_hash", row.get("source_policy_hash", row.get("behavior_hash", "")))),
        "capacity": float(cfg.capacity), "lambda": lam, "gamma": gamma, "omega": omega,
        "sigma_score": sigma, "information_set": row.get("information_set"),
        "sla_method": row.get("sla_method"), "quota_floor": row.get("quota_floor"),
        "cell_id": row.get("cell_id"), "sample_group_id": plan["group_id"],
        "sample_seed": int(plan["seed"]), "sample_hash": sample_hash,
        "confirmation_markets": int(plan["markets"]),
        "behavior_hash": stable_behavior_hash(behavior),
        **{key: value for key, value in metrics.items() if key != "loads"},
    }


def stable_behavior_hash(behavior: Mapping[str, Any]) -> str:
    from affected_selection_common import stable_json_hash

    return stable_json_hash(dict(behavior))


def _evaluate_group(plan: Mapping[str, Any], headline: list[dict[str, str]],
                    affected: list[dict[str, Any]], defaults: Mapping[str, Any],
                    noise_namespace: str) -> dict[str, Any]:
    definition = json.loads(plan["definition_json"])
    sample_cfg = model_config(defaults, **definition)
    samples = generate_sample(int(plan["markets"]), sample_cfg, float(plan["rho"]),
                              float(plan["tau"]), int(plan["seed"]))
    from ecr_raap.e2_risk import streaming_market_hash
    sample_hash = streaming_market_hash(samples)
    task = str(plan["task"])
    results: list[dict[str, Any]] = []

    if task == "headline":
        members = [r for r in headline if int(r["root_seed"]) == int(plan["root_seed"])
                   and _same(r["rho"], float(plan["rho"]))]
        for row in members:
            behavior = json.loads(row["behavior_json"])
            dgp = json.loads(row["dgp_json"])
            cfg = model_config(defaults, **dgp)
            metrics = evaluate_economic(samples, cfg, behavior, lam=float(row["lambda"]),
                                        gamma=float(row["gamma"]), omega=float(row["omega"]))
            results.append(_result_row(
                task, row, behavior, metrics, plan, sample_hash, cfg,
                float(row["lambda"]), float(row["gamma"]), float(row["omega"]),
                _analysis_cell(task, row), evaluation_id=str(row["target_id"]),
            ))
    else:
        members = [r for r in affected if r.get("task") == task
                   and _record_group_id(task, r, defaults) == plan["group_id"]]
        if task == "score_quality":
            from ecr_raap.intervals import deterministic_seed
            innovation_seed = int(deterministic_seed(
                int(plan["root_seed"]), noise_namespace, str(plan["group_id"])
            ))
            innovation = np.random.default_rng(innovation_seed).standard_normal(samples.reliability.shape)
            posted = [r for r in members if r["policy_class"] == "posted_price"]
            nonposted = [r for r in members if r["policy_class"] != "posted_price"]
            expanded = list(nonposted)
            for sigma in (0.0, 0.2, 0.4, 0.8):
                copy = dict(posted[0])
                copy["sigma_score"] = sigma
                expanded.append(copy)
            members = expanded
            for row in members:
                sigma = float(row["sigma_score"])
                observed = observed_score_sample(samples, sigma, innovation, sample_cfg)
                behavior = affected_behavior(row["final_policy"])
                metrics = evaluate_economic(samples, sample_cfg, behavior, lam=6.0, gamma=2.0,
                                            omega=1.0, observed=observed)
                eid = f"score_{row['root_seed']}_{sigma:g}_{row['information_set']}_{row['policy_class']}"
                results.append(_result_row(
                    task, row, behavior, metrics, plan, sample_hash, sample_cfg, 6.0, 2.0, 1.0,
                    _analysis_cell(task, row, sigma=sigma), evaluation_id=eid, sigma=sigma,
                ))
        else:
            for row in members:
                cfg, lam, gamma, omega = _row_parameters(task, row, defaults)
                behavior = affected_behavior(row["final_policy"])
                metrics = evaluate_economic(samples, cfg, behavior, lam=lam, gamma=gamma, omega=omega)
                eid = f"{task}_{plan['group_id']}_{row['final_policy_hash']}"
                results.append(_result_row(
                    task, row, behavior, metrics, plan, sample_hash, cfg, lam, gamma, omega,
                    _analysis_cell(task, row), evaluation_id=eid,
                ))
            if task == "hard_cap":
                for hard in members:
                    chance = [r for r in affected if r.get("task") == "e3_external"
                              and r.get("cell_id") == hard.get("cell_id")
                              and int(r["root_seed"]) == int(hard["root_seed"])
                              and r["policy_class"] == "RAAP"]
                    if len(chance) != 1:
                        raise AssertionError("hard-cap chance comparator is not unique")
                    row = chance[0]
                    cfg, lam, gamma, omega = _row_parameters("e3_external", row, defaults)
                    behavior = affected_behavior(row["final_policy"])
                    metrics = evaluate_economic(samples, cfg, behavior, lam=lam, gamma=gamma, omega=omega)
                    results.append(_result_row(
                        task, row, behavior, metrics, plan, sample_hash, cfg, lam, gamma, omega,
                        _analysis_cell(task, hard, role="chance_comparator"),
                        evaluation_id=f"hard_chance_{plan['group_id']}", role="chance_comparator",
                    ))
    return {"schema": "raap-final-economic-group-v1", "task": task,
            "group_id": plan["group_id"], "sample_hash": sample_hash,
            "sample_seed": int(plan["seed"]), "records": results}


def run(revision_root: Path, package_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    lock = read_json(revision_root / config["execution"]["protocol_lock"])
    activation = read_json(revision_root / config["execution"]["activation_file"])
    if activation.get("protocol_sha256") != lock.get("protocol_sha256"):
        raise AssertionError("evaluation activation does not match protocol")
    protocol_dir = revision_root / "protocol"
    plan_path = protocol_dir / "FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv"
    if sha256_file(plan_path) != lock["economic_seed_plan_sha256"]:
        raise AssertionError("economic seed plan changed after lock")
    plans = read_csv(plan_path)
    headline = read_csv(revision_root / config["sources"]["headline_family"])
    affected = read_json(revision_root / config["sources"]["affected_policies"])["records"]
    output = revision_root / config["execution"]["output_directory"]
    checkpoint = output / "economic" / "checkpoints"
    checkpoint.mkdir(parents=True, exist_ok=True)
    for index, plan in enumerate(plans, start=1):
        path = checkpoint / f"{plan['group_id']}.json"
        if not path.exists():
            write_json(path, _evaluate_group(
                plan, headline, affected, config["model_defaults"],
                config["economic_confirmation"]["score_noise_namespace"],
            ))
        if index % 25 == 0 or index == len(plans):
            print(f"economic groups {index}/{len(plans)}", flush=True)

    documents = [read_json(path) for path in sorted(checkpoint.glob("*.json"))]
    if len(documents) != 590:
        raise AssertionError("economic checkpoints do not cover 590 groups")
    records = [row for doc in documents for row in doc["records"]]
    hashes = [doc["sample_hash"] for doc in documents]
    known_path = package_root / config["sources"]["g4_consumed_hashes"]
    known = {r["sample_hash"].lower() for r in read_csv(known_path)}
    if len(set(hashes)) != len(hashes) or any(value.lower() in known for value in hashes):
        raise AssertionError("fresh economic sample hash collision")
    expected = {"headline": 240, "e3_external": 1200, "campaign_a": 2280,
                "g3_capacity": 680, "score_quality": 240, "curvature": 50,
                "hard_cap": 120, "common_shock": 120}
    actual = {task: sum(row["task"] == task for row in records) for task in expected}
    if actual != expected:
        raise AssertionError(f"economic evaluation record counts mismatch: {actual}")
    result_path = output / "economic" / "economic_results.csv"
    sample_path = output / "economic" / "sample_manifest.csv"
    records.sort(key=lambda r: (r["task"], r["analysis_cell"], r["root_seed"], r["evaluation_id"]))
    write_csv(result_path, records)
    sample_rows = [{
        "task": doc["task"], "group_id": doc["group_id"],
        "sample_seed": doc["sample_seed"], "sample_hash": doc["sample_hash"],
        "markets": int(next(p["markets"] for p in plans if p["group_id"] == doc["group_id"])),
        "distinct_from_consumed_samples": True,
    } for doc in documents]
    write_csv(sample_path, sample_rows)
    receipt = {"schema": "raap-final-economic-evaluation-receipt-v1", "status": "COMPLETE",
               "protocol_sha256": lock["protocol_sha256"], "sample_groups": len(documents),
               "result_records": len(records), "task_counts": actual,
               "economic_results_sha256": sha256_file(result_path),
               "sample_manifest_sha256": sha256_file(sample_path)}
    write_json(output / "economic" / "execution_receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Run final shared economic confirmation.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.revision_root.resolve(), args.package_root.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
