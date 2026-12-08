from __future__ import annotations

from pathlib import Path
import sys


REVISION_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REVISION_ROOT.parent / "raap_readonly" / "RAAP_Reproducible_Project_Package_v1.0"
sys.path.insert(0, str(REVISION_ROOT / "code"))

from affected_selection_common import read_json, sha256_file
from build_final_policy_freeze import CONFIG_RELATIVE, RESULT_RELATIVE, build_search_stability
from validate_final_policy_freeze import validate_c1_c3_identity, validate_plan, validate_results


def test_final_freeze_plan_has_approved_counts_and_stops_before_evaluation() -> None:
    report = validate_plan(REVISION_ROOT, PACKAGE_ROOT)
    assert report["affected_policy_records"] == 4630
    assert report["targeted241_replacements"] == 120
    assert report["headline_policy_targets"] == 240
    assert report["risk_family_size"] == 240
    assert report["stopping_threshold_percent"] == 0.2
    assert report["evaluation_started"] is False


def test_final_stopping_rule_is_group_mean_empirical_stability_only() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    stop = config["search_stopping_rule"]
    assert stop["metric"] == "group_mean_relative_selection_objective_improvement"
    assert stop["threshold_fraction"] == 0.002
    assert stop["threshold_percent"] == 0.2
    assert stop["global_optimality_claim"] is False
    assert stop["further_refinement"] is False
    summary = build_search_stability(REVISION_ROOT, config)
    assert len(summary) == 3
    assert max(row["max_group_mean_relative_change_fraction"] for row in summary) < 0.002


def test_c3_one_level_and_full_raap_are_the_c1_policies() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    validate_c1_c3_identity(REVISION_ROOT, config)


def test_final_freeze_protocol_if_present_matches_current_file() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    lock_path = REVISION_ROOT / config["execution"]["protocol_lock"]
    activation_path = REVISION_ROOT / config["execution"]["activation_file"]
    if not lock_path.exists():
        return
    lock = read_json(lock_path)
    activation = read_json(activation_path)
    assert sha256_file(REVISION_ROOT / lock["protocol_file"]) == lock["protocol_sha256"]
    assert activation["protocol_sha256"] == lock["protocol_sha256"]
    assert activation["confirmation_or_risk_sample_generation_authorized"] is False
    assert activation["manuscript_modification_authorized"] is False


def test_final_freeze_results_if_present() -> None:
    if not (REVISION_ROOT / RESULT_RELATIVE / "freeze_receipt.json").exists():
        return
    report = validate_results(REVISION_ROOT, PACKAGE_ROOT)
    assert report["status"] == "PASS_FROZEN_PRE_EVALUATION"
    assert report["affected_policy_records"] == 4630
    assert report["targeted241_replacements"] == 120
    assert report["risk_family_size"] == 240
    assert report["evaluation_started"] is False
