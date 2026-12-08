from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


REVISION_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = (
    REVISION_ROOT.parent
    / "raap_readonly"
    / "RAAP_Reproducible_Project_Package_v1.0"
)
sys.path.insert(0, str(REVISION_ROOT / "code"))
sys.path.insert(0, str(PACKAGE_ROOT / "code" / "src"))

from affected_search_refinement import (
    iid_point_alpha_grid,
    joint_admission_threshold_grid,
    nested_weight_grid,
    nested_weight_sets,
)
from affected_selection_common import read_json, sha256_file
from run_affected_selection_targeted241 import (
    CONFIG_RELATIVE,
    RESULT_RELATIVE,
    build_target_manifest,
    validate_121_to_241_order,
)
from search_grid_refinement import contains_values
from validate_affected_selection_targeted241 import (
    validate_plan,
    validate_results,
)


def test_target_manifest_has_exactly_the_approved_12_groups_and_120_records() -> None:
    report = validate_plan(REVISION_ROOT, PACKAGE_ROOT)
    assert report == {
        "status": "PASS",
        "target_policy_records": 120,
        "campaign_a_policy_records": 50,
        "g3_policy_records": 70,
        "trigger_groups": 12,
        "evaluation_started": False,
    }
    config = dict(read_json(REVISION_ROOT / CONFIG_RELATIVE))
    config["package_root"] = str(PACKAGE_ROOT.resolve())
    manifest = build_target_manifest(REVISION_ROOT, config)
    assert all(row["source_policy_hash_121"] for row in manifest)
    assert len({
        (row["target_task"], row["root_seed"], tuple(sorted(row.items())))
        for row in manifest
    }) == 120


def test_targeted241_config_stops_before_evaluation() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    assert config["sample_access"] == {
        "allowed_phases": ["fit", "selection"],
        "forbidden_phases": ["economic_confirmation", "independent_risk"],
    }
    execution = config["execution"]
    assert execution["stop_after_selected_policy_freeze"] is True
    assert execution["generate_confirmation_sample"] is False
    assert execution["generate_confirmation_seed"] is False
    assert execution["generate_risk_sample"] is False
    assert execution["generate_risk_seed"] is False


def test_121_weight_and_threshold_candidates_are_contained_in_241() -> None:
    from ecr_raap.sla_admission import SLAConfig

    weights121 = nested_weight_sets(0.0, 1.0)[121]
    weights241 = nested_weight_grid(
        0.0, 1.0, 241, parent_points=(31, 61, 121)
    )
    assert set(weights121).issubset(weights241)

    scores = np.linspace(0.01, 12.0, 1600).reshape(100, 16)[:, ::-1]
    iid121 = iid_point_alpha_grid(
        scores, n_buyers=16, eps_design=0.04, refined_points=121
    )
    iid241 = iid_point_alpha_grid(
        scores, n_buyers=16, eps_design=0.04, refined_points=241
    )
    assert contains_values(iid241.values, iid121.values)

    sla = SLAConfig(
        eps_report=0.05, eps_design=0.04,
        k_method="empirical", ucb_conf=None,
    )
    joint121 = joint_admission_threshold_grid(
        scores, n_buyers=16, eps_design=0.04, sla=sla,
        refined_points=121,
    )
    joint241 = joint_admission_threshold_grid(
        scores, n_buyers=16, eps_design=0.04, sla=sla,
        refined_points=241,
    )
    assert contains_values(joint241.values, joint121.values)


def test_nested_order_guard_accepts_tolerance_and_rejects_true_loss() -> None:
    validate_121_to_241_order([
        {"selected_121_selection_J": 10.0,
         "selected_241_selection_J": 10.0 - 5e-13},
        {"selected_121_selection_J": 10.0,
         "selected_241_selection_J": 10.1},
    ])
    with pytest.raises(AssertionError, match="1 record"):
        validate_121_to_241_order([
            {"selected_121_selection_J": 10.0,
             "selected_241_selection_J": 10.0 - 2e-12},
        ])


def test_targeted241_activation_if_present_is_bound_to_current_lock() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    activation_path = REVISION_ROOT / config["execution"]["activation_file"]
    if not activation_path.exists():
        return
    activation = read_json(activation_path)
    lock = read_json(REVISION_ROOT / config["execution"]["protocol_lock"])
    assert activation["status"] == config["execution"]["activation_status"]
    assert activation["protocol_sha256"] == lock["protocol_sha256"]
    assert sha256_file(REVISION_ROOT / lock["protocol_file"]) == lock["protocol_sha256"]


def test_completed_targeted241_results_if_present() -> None:
    result_root = REVISION_ROOT / RESULT_RELATIVE
    if not (result_root / "selected_policies.csv").exists():
        pytest.skip("targeted-241 results have not been generated")
    report = validate_results(REVISION_ROOT)
    assert report["target_policy_records"] == 120
    assert report["groups_checked"] == 12
    assert report["evaluation_started"] is False
