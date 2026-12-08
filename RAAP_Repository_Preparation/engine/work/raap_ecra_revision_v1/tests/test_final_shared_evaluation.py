from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


REVISION_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REVISION_ROOT.parent / "raap_readonly" / "RAAP_Reproducible_Project_Package_v1.0"
sys.path.insert(0, str(REVISION_ROOT / "code"))
sys.path.insert(0, str(PACKAGE_ROOT / "code" / "src"))

from affected_selection_common import read_json, sha256_file
from build_final_shared_evaluation_protocol import CONFIG_RELATIVE, build_economic_seed_plan, build_risk_seed_plan
from final_evaluation_common import evaluate_economic, model_config
from validate_final_shared_evaluation import validate_plan, validate_results


def test_final_evaluation_plan_and_family_sizes() -> None:
    report = validate_plan(REVISION_ROOT, PACKAGE_ROOT)
    assert report["economic_sample_groups"] == 590
    assert report["risk_sample_groups"] == 120
    assert report["risk_family_sizes"] == {
        "headline": 240, "common_shock_correlation_aware": 40, "g3_capacity": 680
    }
    assert report["manuscript_modified"] is False


def test_economic_and_risk_seeds_are_unique_and_separate() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    economic = build_economic_seed_plan(REVISION_ROOT, config)
    risk = build_risk_seed_plan(REVISION_ROOT, config)
    econ_seeds = {row["seed"] for row in economic}
    risk_seeds = {row["seed"] for row in risk}
    assert len(econ_seeds) == 590
    assert len(risk_seeds) == 120
    assert econ_seeds.isdisjoint(risk_seeds)


def test_economic_evaluator_objective_identity_on_all_headline_mechanisms() -> None:
    from ecr_raap.environment import sample_markets

    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    cfg = model_config(config["model_defaults"])
    sample = sample_markets(20, cfg, -0.4, 9917)
    family_path = REVISION_ROOT / config["sources"]["headline_family"]
    import csv
    with family_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    for row in rows:
        if row["policy_class"] in seen:
            continue
        seen.add(row["policy_class"])
        behavior = json.loads(row["behavior_json"])
        out = evaluate_economic(sample, cfg, behavior, lam=6.0, gamma=2.0, omega=1.0)
        assert np.isfinite(out["J"])
        assert out["objective_identity_max_residual"] <= 1e-12
        assert out["buyer_surplus"] >= -1e-10
        assert abs(out["social_welfare"] - (out["J"] + out["buyer_surplus"])) <= 1e-10
    assert len(seen) == 8


def test_protocol_if_present_matches_seed_plans() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    lock_path = REVISION_ROOT / config["execution"]["protocol_lock"]
    if not lock_path.exists():
        return
    lock = read_json(lock_path)
    activation = read_json(REVISION_ROOT / config["execution"]["activation_file"])
    assert sha256_file(REVISION_ROOT / lock["protocol_file"]) == lock["protocol_sha256"]
    assert sha256_file(REVISION_ROOT / "protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv") == lock["economic_seed_plan_sha256"]
    assert sha256_file(REVISION_ROOT / "protocol/FINAL_EVALUATION_RISK_SEED_PLAN.csv") == lock["risk_seed_plan_sha256"]
    assert activation["protocol_sha256"] == lock["protocol_sha256"]


def test_results_if_present() -> None:
    config = read_json(REVISION_ROOT / CONFIG_RELATIVE)
    result = REVISION_ROOT / config["execution"]["output_directory"] / "summary/final_result_brief.json"
    if not result.exists():
        return
    report = validate_results(REVISION_ROOT, PACKAGE_ROOT)
    assert report["status"] == "PASS_COMPLETE"
    assert report["manuscript_modified"] is False
