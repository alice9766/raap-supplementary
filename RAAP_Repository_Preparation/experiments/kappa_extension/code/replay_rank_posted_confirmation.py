#!/usr/bin/env python3
"""Replay only frozen rank/posted policies on registered confirmation seeds.

No policy selection, candidate search, or alteration of source data occurs.
"""
from __future__ import annotations

import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
ENGINE = Path(os.environ.get("RAAP_ENGINE_ROOT", str(WORKSPACE / "work/raap_inventory/recovered/RAAP_Reproduction_Code_Package/RAAP_Reproduction_Code_Package/engine/work"))).resolve()
PACKAGE = ENGINE / "raap_readonly/RAAP_Reproducible_Project_Package_v1.0"
REVISION = ENGINE / "raap_ecra_revision_v1"
sys.path.insert(0, str(PACKAGE / "code/src"))
sys.path.insert(0, str(REVISION / "code"))

from ecr_raap.config import ModelConfig
from ecr_raap.e2_risk import streaming_market_hash
from ecr_raap.environment import sample_markets
from final_evaluation_common import evaluate_economic

METRICS = ("J", "R", "L", "O_C", "mean_admission", "mean_commitment", "buyer_surplus", "gross_value", "social_welfare")
CLASSES = ("rank_allowance", "posted_price")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "kappa")
    args = p.parse_args()
    inputs = {
        "headline_family": REVISION / "results/final_policy_freeze_v1/final_headline_policy_family.csv",
        "economic_results": REVISION / "results/final_shared_evaluation_v1/economic/economic_results.csv",
        "seed_plan": REVISION / "protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv",
    }
    policies = {(int(r["root_seed"]), float(r["rho"]), r["policy_class"]): r
                for r in rows(inputs["headline_family"]) if r["policy_class"] in CLASSES}
    official = {(int(r["root_seed"]), float(r["rho"]), r["policy_class"]): r
                for r in rows(inputs["economic_results"]) if r["task"] == "headline" and r["policy_class"] in CLASSES}
    plan = [r for r in rows(inputs["seed_plan"]) if r["task"] == "headline"]
    expected = {(seed, rho) for seed in range(2026071201, 2026071211) for rho in (-0.4, 0.0, 0.4)}
    assert {(int(r["root_seed"]), float(r["rho"])) for r in plan} == expected
    records = []
    for item in sorted(plan, key=lambda r: (float(r["rho"]), int(r["root_seed"]))):
        root, rho, sample_seed = int(item["root_seed"]), float(item["rho"]), int(item["seed"])
        assert int(item["markets"]) == 2400
        cfg = ModelConfig()
        sample = sample_markets(2400, cfg, rho, sample_seed)
        current_hash = streaming_market_hash(sample)
        for name in CLASSES:
            policy = policies[root, rho, name]
            source = official[root, rho, name]
            behavior = json.loads(policy["behavior_json"])
            assert policy["source_policy_hash"] == source["source_policy_hash"]
            assert int(source["sample_seed"]) == sample_seed and source["sample_group_id"] == item["group_id"]
            actual = evaluate_economic(sample, cfg, behavior, lam=6.0, gamma=2.0, omega=1.0)
            entry = {"root_seed": root, "rho": rho, "policy_class": name,
                     "sample_seed": sample_seed, "sample_group_id": item["group_id"], "markets": 2400,
                     "source_policy_hash": policy["source_policy_hash"], "canonical_behavior_hash": policy["behavior_hash"],
                     "original_sample_hash": source["sample_hash"], "actual_sample_hash": current_hash,
                     "sample_byte_identical": current_hash == source["sample_hash"],
                     "metrics_checked": len(METRICS), "all_within_1e_8": True}
            for metric in METRICS:
                value, old = float(actual[metric]), float(source[metric])
                err = abs(value - old)
                entry["actual_" + metric], entry["original_" + metric], entry["abs_error_" + metric] = value, old, err
                if not np.isfinite(err) or err > 1e-8:
                    entry["all_within_1e_8"] = False
            entry["max_abs_error"] = max(entry["abs_error_" + m] for m in METRICS)
            records.append(entry)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = args.output_dir / "rank_posted_confirmation_replay.csv"
    with output_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    report = {"status": "PASS" if all(x["all_within_1e_8"] for x in records) else "FAIL",
              "groups": len(expected), "policies": len(records), "checked_metrics": len(records) * len(METRICS),
              "max_abs_error": max(x["max_abs_error"] for x in records),
              "sample_byte_identical_policies": sum(x["sample_byte_identical"] for x in records),
              "inference": "Frozen canonical rank_allowance and posted_price policies reproduce nine official headline confirmation metrics within 1e-8 on the registered seeds. Original means may be retained as descriptive denominators. No byte-identical sample claim, no policy reselection.",
              "source_files": {k: {"path": str(v), "sha256": sha(v)} for k, v in inputs.items()},
              "script_sha256": sha(Path(__file__)), "records_csv_sha256": sha(output_csv),
              "failures": [x for x in records if not x["all_within_1e_8"]]}
    (args.output_dir / "rank_posted_confirmation_replay.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
