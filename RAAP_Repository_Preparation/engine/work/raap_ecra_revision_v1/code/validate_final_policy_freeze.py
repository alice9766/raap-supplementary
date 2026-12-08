from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from affected_selection_common import read_json, sha256_file
from build_final_policy_freeze import CONFIG_RELATIVE, RESULT_RELATIVE


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_plan(revision_root: Path, package_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    stop = config["search_stopping_rule"]
    if float(stop["threshold_fraction"]) != 0.002 or float(stop["threshold_percent"]) != 0.2:
        raise AssertionError("final stopping reference must be 0.2%")
    if stop["metric"] != "group_mean_relative_selection_objective_improvement":
        raise AssertionError("stopping metric is not the approved group-mean metric")
    if stop["global_optimality_claim"] is not False or stop["further_refinement"] is not False:
        raise AssertionError("final search claim or disposition is invalid")
    execution = config["execution"]
    forbidden = (
        "generate_confirmation_seed", "generate_confirmation_sample",
        "evaluate_confirmation_sample", "generate_risk_seed",
        "generate_risk_sample", "evaluate_risk_sample", "modify_manuscript",
    )
    if any(execution[name] is not False for name in forbidden):
        raise AssertionError("final-freeze plan activates evaluation or manuscript changes")
    if execution["stop_after_policy_and_evaluation_manifest_freeze"] is not True:
        raise AssertionError("final-freeze plan does not stop before evaluation")

    local_sources = [
        relative for key, relative in config["sources"].items()
        if key != "legacy_seven_class_family"
    ] + list(config["affected_tasks"].values())
    missing = [relative for relative in local_sources if not (revision_root / relative).is_file()]
    if not (package_root / config["sources"]["legacy_seven_class_family"]).is_file():
        missing.append(config["sources"]["legacy_seven_class_family"])
    if missing:
        raise FileNotFoundError(f"final-freeze source files are missing: {missing}")

    affected_count = 0
    for task, relative in config["affected_tasks"].items():
        document = read_json(revision_root / relative)
        if document.get("evaluation_started") is not False:
            raise AssertionError(f"{task} is not frozen before evaluation")
        affected_count += len(document["records"])
    targeted = read_json(revision_root / config["sources"]["targeted241_policies"])
    if targeted.get("evaluation_started") is not False or len(targeted["records"]) != 120:
        raise AssertionError("targeted-241 source is incomplete or evaluated")
    if affected_count != int(config["counts"]["affected_policy_records"]):
        raise AssertionError("affected-policy source count mismatch")
    if len(_rows(revision_root / config["sources"]["c1_policies"])) != 120:
        raise AssertionError("C1 source must contain 120 policies")
    if len(_rows(revision_root / config["sources"]["c3_policies"])) != 90:
        raise AssertionError("C3 source must contain 90 policies")
    if len(read_json(revision_root / config["sources"]["c2_policies"])["policies"]) != 30:
        raise AssertionError("C2 source must contain 30 policies")
    return {
        "status": "PASS",
        "affected_policy_records": affected_count,
        "targeted241_replacements": len(targeted["records"]),
        "headline_policy_targets": config["counts"]["headline_policy_targets"],
        "risk_family_size": config["future_evaluation"]["risk_target_count"],
        "stopping_threshold_percent": stop["threshold_percent"],
        "evaluation_started": False,
    }


def validate_c1_c3_identity(revision_root: Path, config: dict[str, Any]) -> None:
    c1 = _rows(revision_root / config["sources"]["c1_policies"])
    c3 = _rows(revision_root / config["sources"]["c3_policies"])
    c1_map = {(int(r["root_seed"]), round(float(r["rho"]), 12), r["mechanism"]): r["policy_hash"] for r in c1}
    mapping = {"one_level": "reputation_uniform", "full_raap": "RAAP"}
    checked = 0
    for row in c3:
        if row["mechanism"] not in mapping:
            continue
        key = (int(row["root_seed"]), round(float(row["rho"]), 12), mapping[row["mechanism"]])
        if c1_map[key] != row["policy_hash"]:
            raise AssertionError(f"C1/C3 policy identity mismatch: {key}")
        checked += 1
    if checked != 60:
        raise AssertionError("C1/C3 identity did not cover 60 policy records")


def validate_results(revision_root: Path, package_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    validate_c1_c3_identity(revision_root, config)
    output = revision_root / RESULT_RELATIVE
    receipt = read_json(output / "freeze_receipt.json")
    affected = read_json(output / "final_affected_policies_pre_evaluation.json")
    if affected.get("evaluation_started") is not False or len(affected["records"]) != 4630:
        raise AssertionError("final affected-policy file is invalid")
    precision = Counter(int(r["final_precision_points"]) for r in affected["records"])
    if precision != Counter({121: 4510, 241: 120}):
        raise AssertionError("final affected-policy precision counts are invalid")
    if any(float(r["stopping_threshold_fraction"]) != 0.002 for r in affected["records"]):
        raise AssertionError("final affected policies do not use the 0.2% stopping reference")

    family = _rows(output / "final_headline_policy_family.csv")
    risk = _rows(output / "final_risk_family.csv")
    economic = _rows(output / "final_economic_evaluation_manifest.csv")
    expected_classes = config["headline_policy_order"]
    class_counts = Counter(r["policy_class"] for r in family)
    if class_counts != Counter({name: 30 for name in expected_classes}):
        raise AssertionError(f"final headline family counts are invalid: {class_counts}")
    if len(family) != 240 or len(risk) != 240 or len(economic) != 240:
        raise AssertionError("final headline/economic/risk manifests must each contain 240 targets")
    if len({r["target_id"] for r in family}) != 240:
        raise AssertionError("final headline target ids are not unique")
    expected_alpha = 0.05 / 240
    if any(abs(float(r["alpha_per_target"]) - expected_alpha) > 1e-18 for r in risk):
        raise AssertionError("final risk family does not use M=240")
    stability = _rows(output / "search_stability_summary.csv")
    if len(stability) != 3 or any(r["passes_stopping_rule"] != "True" for r in stability):
        raise AssertionError("final search-stability summary does not pass")
    if max(float(r["max_group_mean_relative_change_fraction"]) for r in stability) > 0.002:
        raise AssertionError("final search-stability summary exceeds 0.2%")
    if receipt.get("confirmation_or_risk_samples_generated") is not False:
        raise AssertionError("freeze receipt reports forbidden sample generation")
    if receipt.get("manuscript_modified") is not False or receipt.get("status") != "FROZEN_PRE_EVALUATION":
        raise AssertionError("freeze receipt status is invalid")
    for name, digest in receipt["outputs"].items():
        if sha256_file(output / name) != digest:
            raise AssertionError(f"final-freeze output hash changed: {name}")
    return {
        "status": "PASS_FROZEN_PRE_EVALUATION",
        "affected_policy_records": len(affected["records"]),
        "targeted241_replacements": precision[241],
        "headline_policy_targets": len(family),
        "risk_family_size": len(risk),
        "risk_alpha_per_target": expected_alpha,
        "max_group_mean_refinement_percent": 100 * max(float(r["max_group_mean_relative_change_fraction"]) for r in stability),
        "evaluation_started": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the final RAAP policy freeze.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    report = (validate_results if args.results else validate_plan)(
        args.revision_root.resolve(), args.package_root.resolve()
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
