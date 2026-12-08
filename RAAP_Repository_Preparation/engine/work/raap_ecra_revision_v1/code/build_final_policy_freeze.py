from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from affected_selection_common import read_json, sha256_file, stable_json_hash, write_json


CONFIG_RELATIVE = Path("configs/final_policy_freeze_v1.json")
RESULT_RELATIVE = Path("results/final_policy_freeze_v1")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[Mapping[str, Any]], fields: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _f(value: Any) -> float:
    return round(float(value), 12)


def _affected_key(row: Mapping[str, Any], task: str) -> tuple[Any, ...]:
    if task == "campaign_a":
        return (task, int(row["root_seed"]), _f(row["rho"]), _f(row["capacity"]),
                _f(row["lambda"]), str(row["policy_class"]))
    if task == "g3_capacity":
        return (task, int(row["root_seed"]), _f(row["rho"]), _f(row["tau"]),
                str(row["sla_method"]), _f(row["quota_floor"]), _f(row["omega"]),
                str(row["policy_class"]))
    raise KeyError(task)


_PRIOR_PRECISION_FIELDS = {
    "policy_61", "policy_121", "selection_61", "selection_121", "fit_121",
    "selected_61_selection_J", "selected_121_selection_J",
    "relative_change_31_to_121", "relative_change_61_to_121",
    "continue_threshold_fraction", "continue_refinement_record",
    "raw_candidate_count_61", "raw_candidate_count_121",
    "retained_candidate_count_61", "retained_candidate_count_121",
    "parent_candidate_retained_61", "parent_candidate_retained_121",
    "candidate_origin_121",
}


def build_final_affected_policies(revision_root: Path, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    target_doc = read_json(revision_root / config["sources"]["targeted241_policies"])
    if target_doc.get("evaluation_started") is not False:
        raise AssertionError("targeted-241 source is not pre-evaluation")
    replacements: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in target_doc["records"]:
        task = str(row["target_task"])
        key = _affected_key(row, task)
        if key in replacements:
            raise AssertionError(f"duplicate targeted-241 replacement: {key}")
        replacements[key] = row

    final: list[dict[str, Any]] = []
    used: set[tuple[Any, ...]] = set()
    for task, relative in config["affected_tasks"].items():
        document = read_json(revision_root / relative)
        if document.get("evaluation_started") is not False:
            raise AssertionError(f"{task} source is not pre-evaluation")
        for source in document["records"]:
            base = {
                key: value for key, value in source.items()
                if key not in _PRIOR_PRECISION_FIELDS and not key.startswith("parent_")
            }
            replacement = None
            if task in {"campaign_a", "g3_capacity"}:
                key = _affected_key(source, task)
                replacement = replacements.get(key)
                if replacement is not None:
                    used.add(key)
                    if replacement["source_policy_hash_121"] != source["policy_121"]["policy_hash"]:
                        raise AssertionError(f"targeted-241 parent hash mismatch: {key}")
            if replacement is None:
                policy = source["policy_121"]
                fit = source.get("fit_121")
                selection = source["selection_121"]
                precision = 121
                policy_source = "affected_selection_121"
                refinement_change = None
            else:
                policy = replacement["policy_241"]
                fit = replacement["fit_241"]
                selection = replacement["selection_241"]
                precision = 241
                policy_source = "targeted_refinement_241"
                refinement_change = float(replacement["relative_change_121_to_241"])
            base.update({
                "final_precision_points": precision,
                "final_policy_source": policy_source,
                "final_policy_hash": str(policy["policy_hash"]),
                "final_policy": policy,
                "final_fit": fit,
                "final_selection": selection,
                "final_selection_J": float(selection["J"]),
                "last_refinement_relative_change": refinement_change,
                "stopping_rule_metric": config["search_stopping_rule"]["metric"],
                "stopping_threshold_fraction": config["search_stopping_rule"]["threshold_fraction"],
                "evaluation_started": False,
            })
            final.append(base)

    expected = config["counts"]
    if len(final) != int(expected["affected_policy_records"]):
        raise AssertionError("final affected-policy count mismatch")
    if len(used) != int(expected["targeted241_replacements"]) or used != set(replacements):
        raise AssertionError("targeted-241 replacements are not one-to-one")
    if Counter(row["final_precision_points"] for row in final) != Counter({121: 4510, 241: 120}):
        raise AssertionError("final precision-source counts differ from 4510 + 120")
    return final


def _c1_behavior(row: Mapping[str, str]) -> dict[str, Any]:
    mechanism = str(row["mechanism"])
    quota = [float(x) for x in json.loads(row["quota_vector"])]
    if mechanism == "posted_price":
        return {
            "mechanism": "value_threshold_uniform_allowance",
            "price": float(row["posted_price"]),
            "quota": float(quota[0]),
        }
    return {
        "mechanism": "score_rank_allowance",
        "kappa": float(row["kappa"]),
        "reserve": float(row["reserve"]),
        "quota": quota,
    }


def _c3_behavior(row: Mapping[str, str]) -> dict[str, Any]:
    return {
        "mechanism": "score_rank_allowance",
        "kappa": float(row["kappa"]),
        "reserve": float(row["reserve"]),
        "quota": [float(x) for x in json.loads(row["quota_vector"])],
    }


def _additive_behavior(policy: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "mechanism": "exposure_subtracted_rank_allowance",
        "eta": float(policy["eta"]),
        "theta": float(policy["theta"]),
        "reserve": float(policy["reserve"]),
        "quota": [float(x) for x in policy["quota"]],
    }


def _menu_behavior(policy: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "mechanism": "reputation_conditioned_buyer_menu",
        "cut_values": [float(x) for x in policy["cut_values"]],
        "group_menus": [{
            "group_index": int(group["group_index"]),
            "thresholds": [float(x) for x in group["thresholds"]],
            "allowances": [float(x) for x in group["allowances"]],
            "total_prices": [float(x) for x in group["total_prices"]],
            "no_trade": bool(group.get("no_trade", False)),
        } for group in policy["group_menus"]],
        "tie_break": "larger_allowance",
    }


def _family_record(policy_class: str, root_seed: int, rho: float, behavior: dict[str, Any],
                   dgp: dict[str, Any], source: str, source_policy_hash: str) -> dict[str, Any]:
    provenance = {
        "source": source,
        "source_policy_hash": source_policy_hash,
        "root_seed": root_seed,
        "rho": rho,
        "policy_class": policy_class,
    }
    definition = {"behavior": behavior, "dgp": dgp, "selection_provenance": provenance}
    return {
        "target_id": f"final_{rho:+.1f}_{root_seed}_{policy_class}",
        "verification_target_hash": stable_json_hash(definition),
        "behavior_hash": stable_json_hash(behavior),
        "root_seed": root_seed,
        "rho": rho,
        "capacity": float(dgp["capacity"]),
        "lambda": float(dgp["lambda"]),
        "gamma": float(dgp["gamma"]),
        "omega": float(dgp["omega"]),
        "policy_class": policy_class,
        "behavior_json": json.dumps(behavior, sort_keys=True, separators=(",", ":")),
        "dgp_json": json.dumps(dgp, sort_keys=True, separators=(",", ":")),
        "source": source,
        "source_policy_hash": source_policy_hash,
        "evaluation_status": "PLANNED_NOT_MATERIALIZED",
    }


def build_headline_family(revision_root: Path, package_root: Path, config: Mapping[str, Any],
                          affected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    legacy_rows = _read_csv(package_root / config["sources"]["legacy_seven_class_family"])
    legacy_by_key = {(int(r["root_seed"]), _f(r["rho"]), r["policy_class"]): r for r in legacy_rows}
    dgp_by_key = {(int(r["root_seed"]), _f(r["rho"])): json.loads(r["dgp_json"]) for r in legacy_rows}
    c1 = _read_csv(revision_root / config["sources"]["c1_policies"])
    c3 = _read_csv(revision_root / config["sources"]["c3_policies"])
    c2 = read_json(revision_root / config["sources"]["c2_policies"])["policies"]
    additive = [r for r in affected if r.get("task") == "additive_score"]

    rows: list[dict[str, Any]] = []
    for row in c1:
        key = (int(row["root_seed"]), _f(row["rho"]))
        rows.append(_family_record(
            str(row["mechanism"]), key[0], key[1], _c1_behavior(row), dgp_by_key[key],
            config["sources"]["c1_policies"], str(row["policy_hash"]),
        ))
    for row in c3:
        if row["mechanism"] != "up_to_two_levels":
            continue
        key = (int(row["root_seed"]), _f(row["rho"]))
        rows.append(_family_record(
            "up_to_two_levels", key[0], key[1], _c3_behavior(row), dgp_by_key[key],
            config["sources"]["c3_policies"], str(row["policy_hash"]),
        ))
    for key2, legacy in legacy_by_key.items():
        if key2[2] != "original_unconditioned_menu":
            continue
        key = (key2[0], key2[1])
        behavior = json.loads(legacy["behavior_json"])
        rows.append(_family_record(
            "original_unconditioned_menu", key[0], key[1], behavior, dgp_by_key[key],
            config["sources"]["legacy_seven_class_family"], str(legacy["behavior_hash"]),
        ))
    for row in additive:
        key = (int(row["root_seed"]), _f(row["rho"]))
        policy = row["final_policy"]
        rows.append(_family_record(
            "exposure_subtracted", key[0], key[1], _additive_behavior(policy), dgp_by_key[key],
            config["affected_tasks"]["additive_score"], str(policy["policy_hash"]),
        ))
    for row in c2:
        key = (int(row["root_seed"]), _f(row["rho"]))
        policy = row["selected_policy"]
        rows.append(_family_record(
            "strengthened_score_tiered_menu", key[0], key[1], _menu_behavior(policy), dgp_by_key[key],
            config["sources"]["c2_policies"], str(policy["policy_hash"]),
        ))

    order = {name: i for i, name in enumerate(config["headline_policy_order"])}
    rows.sort(key=lambda r: (_f(r["rho"]), int(r["root_seed"]), order[r["policy_class"]]))
    counts = Counter(row["policy_class"] for row in rows)
    if counts != Counter({name: 30 for name in config["headline_policy_order"]}):
        raise AssertionError(f"headline family class counts mismatch: {counts}")
    if len({r["target_id"] for r in rows}) != 240 or len({r["verification_target_hash"] for r in rows}) != 240:
        raise AssertionError("headline family targets are not unique")
    return rows


def build_search_stability(revision_root: Path, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    threshold = float(config["search_stopping_rule"]["threshold_fraction"])
    c1 = _read_csv(revision_root / config["sources"]["c1_precision_summary"])
    c2 = _read_csv(revision_root / config["sources"]["c2_transition_summary"])
    targeted = _read_csv(revision_root / config["sources"]["targeted241_summary"])
    rows = [
        {
            "component": "C1 headline mechanisms",
            "comparison": "61_to_121",
            "groups": len(c1),
            "max_group_mean_relative_change_fraction": max(float(r["paired_relative_change_pct_mean"]) / 100 for r in c1),
        },
        {
            "component": "C2 menu expansion",
            "comparison": "current_to_first_expansion",
            "groups": len(c2),
            "max_group_mean_relative_change_fraction": max(float(r["mean_relative_improvement_fraction"]) for r in c2),
        },
        {
            "component": "Campaign A and G3 targeted refinement",
            "comparison": "121_to_241",
            "groups": len(targeted),
            "max_group_mean_relative_change_fraction": max(float(r["mean_relative_change_121_to_241"]) for r in targeted),
        },
    ]
    for row in rows:
        row["stopping_threshold_fraction"] = threshold
        row["passes_stopping_rule"] = row["max_group_mean_relative_change_fraction"] <= threshold + 1e-15
        row["claim_scope"] = config["search_stopping_rule"]["claim_scope"]
    if not all(row["passes_stopping_rule"] for row in rows):
        raise AssertionError("one or more final search components exceed the stopping rule")
    return rows


def build(revision_root: Path, package_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    activation = read_json(revision_root / config["execution"]["activation_file"])
    lock = read_json(revision_root / config["execution"]["protocol_lock"])
    if activation.get("status") != config["execution"]["activation_status"]:
        raise AssertionError("final-freeze activation is absent")
    if activation.get("protocol_sha256") != lock.get("protocol_sha256"):
        raise AssertionError("final-freeze activation does not match the protocol")

    output = revision_root / config["execution"]["output_directory"]
    if output.exists():
        raise RuntimeError(f"refusing to overwrite final freeze output: {output}")
    output.mkdir(parents=True)
    affected = build_final_affected_policies(revision_root, config)
    family = build_headline_family(revision_root, package_root, config, affected)
    stability = build_search_stability(revision_root, config)

    affected_path = output / "final_affected_policies_pre_evaluation.json"
    family_path = output / "final_headline_policy_family.csv"
    economic_path = output / "final_economic_evaluation_manifest.csv"
    risk_path = output / "final_risk_family.csv"
    stability_path = output / "search_stability_summary.csv"
    write_json(affected_path, {
        "schema": "raap-final-affected-policies-v1", "status": "FROZEN_PRE_EVALUATION",
        "evaluation_started": False, "records": affected,
    })
    family_fields = list(family[0])
    _write_csv(family_path, family, family_fields)
    economic = [{
        **row,
        "sample_group_id": f"economic_{row['rho']:+.1f}_{row['root_seed']}",
        "sample_namespace": config["future_evaluation"]["economic_confirmation_namespace"],
        "markets": config["future_evaluation"]["economic_markets_per_root_environment"],
    } for row in family]
    _write_csv(economic_path, economic, list(economic[0]))
    risk = [{
        **row,
        "risk_family_size": config["future_evaluation"]["risk_target_count"],
        "familywise_alpha": config["future_evaluation"]["risk_familywise_alpha"],
        "alpha_per_target": config["future_evaluation"]["risk_alpha_per_target"],
        "sample_namespace": config["future_evaluation"]["risk_namespace"],
        "markets": config["future_evaluation"]["risk_markets_per_target"],
    } for row in family]
    _write_csv(risk_path, risk, list(risk[0]))
    _write_csv(stability_path, stability, list(stability[0]))

    receipt = {
        "schema": "raap-final-policy-freeze-receipt-v1",
        "status": "FROZEN_PRE_EVALUATION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": lock["protocol_sha256"],
        "affected_policy_records": len(affected),
        "targeted241_replacements": sum(r["final_precision_points"] == 241 for r in affected),
        "headline_policy_targets": len(family),
        "risk_family_size": len(risk),
        "risk_alpha_per_target": config["future_evaluation"]["risk_alpha_per_target"],
        "search_stopping_threshold_percent": config["search_stopping_rule"]["threshold_percent"],
        "search_stability_pass": True,
        "confirmation_or_risk_samples_generated": False,
        "manuscript_modified": False,
        "outputs": {p.name: sha256_file(p) for p in [affected_path, family_path, economic_path, risk_path, stability_path]},
    }
    write_json(output / "freeze_receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze final RAAP policies and evaluation manifests.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.revision_root.resolve(), args.package_root.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
