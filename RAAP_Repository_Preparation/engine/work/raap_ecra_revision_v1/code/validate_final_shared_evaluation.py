from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from affected_selection_common import read_json, sha256_file, write_json
from build_final_shared_evaluation_protocol import (
    CONFIG_RELATIVE, build_economic_seed_plan, build_risk_seed_plan,
)
from final_evaluation_common import read_csv


def validate_plan(revision_root: Path, package_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    freeze = read_json(revision_root / config["sources"]["final_freeze_receipt"])
    if freeze.get("status") != "FROZEN_PRE_EVALUATION" or freeze.get("risk_family_size") != 240:
        raise AssertionError("final policy freeze is not ready for evaluation")
    economic = build_economic_seed_plan(revision_root, config)
    risk = build_risk_seed_plan(revision_root, config)
    if len(economic) != 590 or len(risk) != 120:
        raise AssertionError("final evaluation sample-group counts are invalid")
    family = config["risk_evaluation"]["families"]
    expected = {"headline": 240, "common_shock_correlation_aware": 40, "g3_capacity": 680}
    for name, size in expected.items():
        if int(family[name]["family_size"]) != size:
            raise AssertionError(f"risk family size changed: {name}")
        if abs(float(family[name]["alpha_per_target"]) - 0.05 / size) > 1e-18:
            raise AssertionError(f"risk alpha is inconsistent with family size: {name}")
    if config["execution"]["modify_manuscript"] is not False:
        raise AssertionError("evaluation batch may not modify the manuscript")
    return {"status": "PASS", "economic_sample_groups": 590, "risk_sample_groups": 120,
            "risk_family_sizes": expected, "manuscript_modified": False}


def validate_results(revision_root: Path, package_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    output = revision_root / config["execution"]["output_directory"]
    economic = read_csv(output / "economic" / "economic_results.csv")
    risk = read_csv(output / "risk" / "risk_results.csv")
    economic_samples = read_csv(output / "economic" / "sample_manifest.csv")
    risk_samples = read_csv(output / "risk" / "sample_manifest.csv")
    if len(economic) != 4930 or len(risk) != 1040:
        raise AssertionError("final evaluation result counts are invalid")
    if len(economic_samples) != 590 or len(risk_samples) != 120:
        raise AssertionError("final evaluation sample manifests are incomplete")
    all_hashes = [row["sample_hash"] for row in economic_samples + risk_samples]
    if len(set(all_hashes)) != 710:
        raise AssertionError("economic and risk samples are not mutually distinct")
    known = {row["sample_hash"].lower() for row in read_csv(
        package_root / config["sources"]["g4_consumed_hashes"]
    )}
    if any(value.lower() in known for value in all_hashes):
        raise AssertionError("a final evaluation sample duplicates a consumed sample")
    econ_counts = Counter(row["task"] for row in economic)
    expected_econ = Counter({"headline": 240, "e3_external": 1200, "campaign_a": 2280,
                             "g3_capacity": 680, "score_quality": 240, "curvature": 50,
                             "hard_cap": 120, "common_shock": 120})
    if econ_counts != expected_econ:
        raise AssertionError(f"economic task counts are invalid: {econ_counts}")
    risk_counts = Counter(row["risk_family"] for row in risk)
    if risk_counts != Counter({"headline": 240, "common_shock_correlation_aware": 120,
                               "g3_capacity": 680}):
        raise AssertionError(f"risk record counts are invalid: {risk_counts}")
    formal = Counter(row["risk_family"] for row in risk if row["formal_family_member"] == "True")
    if formal != Counter({"headline": 240, "common_shock_correlation_aware": 40,
                          "g3_capacity": 680}):
        raise AssertionError(f"formal risk family counts are invalid: {formal}")
    if max(abs(float(row["objective_identity_max_residual"])) for row in economic) > 1e-9:
        raise AssertionError("economic objective identity failed")
    hard = [row for row in economic if row["task"] == "hard_cap"
            and row["evaluation_role"] == "frozen_policy"]
    if len(hard) != 60 or max(float(row["maximum_excess"]) for row in hard) > 1e-10:
        raise AssertionError("hard-cap policies violate the full-vector cap")
    brief = read_json(output / "summary" / "final_result_brief.json")
    if brief.get("status") != "COMPLETE" or brief.get("manuscript_modified") is not False:
        raise AssertionError("final evaluation summary is missing or invalid")
    return {
        "status": "PASS_COMPLETE",
        "economic_records": len(economic), "economic_sample_groups": len(economic_samples),
        "risk_records": len(risk), "risk_sample_groups": len(risk_samples),
        "formal_risk_family_sizes": dict(formal), "manuscript_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate final shared RAAP evaluation.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    report = (validate_results if args.results else validate_plan)(
        args.revision_root.resolve(), args.package_root.resolve()
    )
    if args.results:
        config = read_json(args.revision_root.resolve() / CONFIG_RELATIVE)
        output = args.revision_root.resolve() / config["execution"]["output_directory"]
        write_json(output / "validation.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
