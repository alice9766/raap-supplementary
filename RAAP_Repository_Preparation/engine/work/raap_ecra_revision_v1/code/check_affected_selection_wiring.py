from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from affected_selection_common import SampleAccessError, SampleAccessRecorder, read_json
from affected_selection_engine import outcome_means
from affected_selection_outputs import atomic_write_json
from affected_selection_sources import (
    c1_reuse_record,
    common_shock_sample_pair,
    deserialize_omega_policy,
    ensure_package_imports,
    explicit_seed_pair,
    historical_hash_bridge,
    one_record,
    read_policy_records,
    require_pair_identity,
    standard_sample_pair,
)


def _assert_j(actual: dict[str, Any], expected: float, label: str) -> None:
    gap = abs(float(outcome_means(actual)["J"]) - float(expected))
    if gap > 1e-10:
        raise AssertionError(f"{label} parent objective gap is {gap:.3g}")


def _evaluate_ranked(
    access: SampleAccessRecorder, sample: Any, cfg: Any, gamma: float,
    policy: Any, lam: float, omega: float, phase: str = "selection",
) -> dict[str, Any]:
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.optimize_omega import evaluate_policy_omega

    prepared = prepare_markets(sample, cfg, float(policy.kappa), float(gamma))
    return access.evaluate(
        phase, evaluate_policy_omega, prepared, policy, float(lam),
        omega=float(omega), cfg=cfg, label="parent-only-ranked-evaluation",
    )


def run_check(revision_root: Path, package_root: Path, output: Path) -> dict[str, Any]:
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets, sample_markets_common_shock
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.splits import market_sample_hash

    from affected_tasks.select_additive_score import _deserialize_parent
    from affected_tasks.select_campaign_a import _source_parent_bundle
    from affected_tasks.select_e3_external import _parent_bundle
    from affected_tasks.select_score_quality import (
        _array_hash, _evaluate_realized, _incident_outcomes, _normal_array,
        _observed_sample, _sorted_realized_exposure, _source_policy,
    )

    access = SampleAccessRecorder()
    checks: list[dict[str, Any]] = []
    hash_bridge_records: list[dict[str, Any]] = []

    # E3: one reference-like and one non-reference design cell.
    e3_cfg = read_json(package_root / "results/current/revision_evidence/RAAP_E3_External_Robustness_Evidence_v1.0/validated_run_20260909_02/CONFIG.json")
    e3_plan = pd.read_csv(package_root / "results/current/revision_evidence/RAAP_E3_External_Robustness_Evidence_v1.0/validated_run_20260909_02/SEED_PLAN.csv")
    e3_parents = read_policy_records(
        package_root / "results/current/revision_evidence/RAAP_E3_External_Robustness_Evidence_v1.0/validated_run_20260909_02/results/selected_policies_pre_confirmation.json",
        "policies",
    )
    e3_cells = {str(cell["cell_id"]): cell for cell in e3_cfg["cells"]}
    chosen_e3 = [e3_plan.iloc[0].to_dict(), e3_plan.iloc[-1].to_dict()]
    for plan in chosen_e3:
        cell = e3_cells[str(plan["cell_id"])]
        model = dict(e3_cfg["model_common"])
        model.update({key: cell[key] for key in (
            "n_buyers", "capacity", "value_mu", "value_sigma"
        )})
        cfg = ModelConfig(**model)
        pair = explicit_seed_pair(
            access=access, sampler=sample_markets,
            fit_args=(int(e3_cfg["fit_markets"]), cfg, float(cell["rho"])),
            selection_args=(int(e3_cfg["selection_markets"]), cfg, float(cell["rho"])),
            fit_seed=int(plan["fit_seed"]), selection_seed=int(plan["selection_seed"]),
            label_prefix=f"check:e3:{plan['cell_id']}",
        )
        source, _, objects = _parent_bundle(e3_parents, str(plan["cell_id"]), int(plan["root_seed"]))
        require_pair_identity(pair, source["RAAP"])
        out = _evaluate_ranked(
            access, pair.selection, cfg, float(e3_cfg["gamma"]), objects["RAAP"],
            float(e3_cfg["lambda"]), float(e3_cfg["omega"]),
        )
        _assert_j(out, source["RAAP"]["selection_J"], "E3")
        checks.append({"task": "e3_external", "target": str(plan["cell_id"]), "status": "PASS"})

    # Campaign A: one non-reused cell.
    campaign_records = read_policy_records(package_root / "data/verification/campaign_a_full_seed_policy.csv")
    root = 2026071201
    cfg = ModelConfig(capacity=8.0)
    pair = standard_sample_pair(
        access=access, root_seed=root, cfg=ModelConfig(capacity=12.0), rho=-0.4,
        fit_markets=800, selection_markets=1800, label_prefix="check:campaign-a",
    )
    require_pair_identity(
        pair,
        c1_reuse_record(
            revision_root, root_seed=root, rho=-0.4, mechanism="RAAP"
        ),
    )
    source, _, objects = _source_parent_bundle(
        campaign_records, root_seed=root, rho=-0.4, capacity=8.0,
        liability_price=6.0,
    )
    out = _evaluate_ranked(access, pair.selection, cfg, 2.0, objects["RAAP"], 6.0, 1.0)
    _assert_j(out, source["RAAP"]["holdout_J"], "Campaign A")
    hash_bridge_records.append({
        "task": "campaign_a", "target": "C=8,rho=-0.4",
        **historical_hash_bridge(
            pair, source["RAAP"],
            actual_parent_selection_j=outcome_means(out)["J"],
            expected_parent_selection_j=float(source["RAAP"]["holdout_J"]),
            selection_hash_field="holdout_hash",
        ),
    })
    checks.append({"task": "campaign_a", "target": "C=8,rho=-0.4", "status": "PASS"})

    # G3: one point-alpha and one empirical/common-shock record.
    g3_cfg = read_json(package_root / "configs/successor/g3_capacity_robustness_formal.json")
    g3_records = read_policy_records(
        package_root / "results_successor/g3_capacity/formal_v1/selected_policies_pre_confirmation.json",
        "policies",
    )
    g3_choices = [
        next(row for row in g3_records if row["root_seed"] == root and row["sla_method"] == "point_alpha" and row["tau"] > 0),
        next(row for row in g3_records if row["root_seed"] == root and row["sla_method"] == "empirical" and row["tau"] > 0),
    ]
    for source in g3_choices:
        cfg = ModelConfig(capacity=float(g3_cfg["capacity"]), quota_floor=float(source["quota_floor"]))
        pair = common_shock_sample_pair(
            access=access, root_seed=root, cfg=ModelConfig(capacity=float(g3_cfg["capacity"])),
            rho=float(source["rho"]), tau=float(source["tau"]),
            fit_markets=int(g3_cfg["fit_markets"]), selection_markets=int(g3_cfg["selection_markets"]),
            label_prefix=f"check:g3:{source['sla_method']}",
        )
        policy = deserialize_omega_policy(source)
        out = _evaluate_ranked(access, pair.selection, cfg, float(g3_cfg["gamma"]), policy, float(g3_cfg["lambda"]), float(source["omega"]))
        _assert_j(out, source["selection_stats"]["J"], "G3")
        hash_bridge_records.append({
            "task": "g3_capacity", "target": source["sla_method"],
            **historical_hash_bridge(
                pair, source,
                actual_parent_selection_j=outcome_means(out)["J"],
                expected_parent_selection_j=float(source["selection_stats"]["J"]),
            ),
        })
        checks.append({"task": "g3_capacity", "target": source["sla_method"], "status": "PASS"})

    # Score quality: one noisy proxy and one incident-informed parent.
    score_rows = read_policy_records(package_root / "results_baseline/score_quality/STEP_7_2_C_SCORE_NOISE_OMEGA1_POLICY_ROWS.csv")
    cfg = ModelConfig(capacity=12.0)
    pair = standard_sample_pair(
        access=access, root_seed=root, cfg=cfg, rho=-0.4,
        fit_markets=800, selection_markets=1800, label_prefix="check:score-quality",
    )
    proxy_source = one_record(score_rows, {
        "root_seed": root, "sigma_score": 0.4,
        "information_set": "score_proxy", "mechanism": "RAAP",
    })
    zseed = int(deterministic_seed(root, "score-noise-holdout"))
    z = access.generate("selection", _normal_array, pair.selection.reliability.shape, zseed, label="score-noise-holdout")
    observed = _observed_sample(pair.selection, 0.4, z, cfg)
    _, proxy_policy = _source_policy(proxy_source, "RAAP")
    proxy_out = _evaluate_ranked(access, observed, cfg, 2.0, proxy_policy, 6.0, 1.0)
    proxy_residual = np.max(np.abs(
        proxy_out["objective"] - (proxy_out["revenue"] - 6.0 * proxy_out["exposure"] - proxy_out["exceedance"])
    ))
    if proxy_residual > 1e-10:
        raise AssertionError("score-proxy objective identity failed")
    incident_source = one_record(score_rows, {
        "root_seed": root, "sigma_score": 0.4,
        "information_set": "incident_informed", "mechanism": "RAAP",
    })
    _, incident_policy = _source_policy(incident_source, "RAAP")
    incident_seed = int(deterministic_seed(root, "incident-holdout"))
    incidents = access.generate(
        "selection", _incident_outcomes, pair.selection, cfg, 2.0, incident_seed,
        label="incident-holdout",
    )
    sorted_incident = _sorted_realized_exposure(observed, incidents, incident_policy.kappa)
    from ecr_raap.mechanism import prepare_markets
    prepared = prepare_markets(observed, cfg, incident_policy.kappa, 2.0)
    incident_out = access.evaluate(
        "selection", _evaluate_realized, prepared, sorted_incident,
        incident_policy, 6.0, 1.0, 12.0, label="incident-parent-only",
    )
    incident_residual = np.max(np.abs(
        incident_out["objective"] - (incident_out["revenue"] - 6.0 * incident_out["exposure"] - incident_out["exceedance"])
    ))
    if incident_residual > 1e-10:
        raise AssertionError("incident-informed objective identity failed")
    checks.append({
        "task": "score_quality", "target": "noisy-proxy+incident",
        "status": "PASS", "noise_hash": _array_hash(z),
        "incident_hash": _array_hash(incidents),
    })

    # Additive score.
    additive_cfg = read_json(package_root / "configs/successor/g1_additive_formal.json")
    additive_records = read_policy_records(
        package_root / "results_successor/g1_additive/formal_v1/selected_policies_pre_confirmation.json",
        "policies",
    )
    source = one_record(additive_records, {"root_seed": root, "rho": -0.4, "policy_class": "exposure_subtracted"})
    pair = standard_sample_pair(
        access=access, root_seed=root, cfg=ModelConfig(capacity=12.0), rho=-0.4,
        fit_markets=800, selection_markets=1800, label_prefix="check:additive",
    )
    require_pair_identity(
        pair,
        c1_reuse_record(
            revision_root, root_seed=root, rho=-0.4, mechanism="RAAP"
        ),
    )
    additive = _deserialize_parent(source)
    from ecr_raap.exposure_subtracted import prepare_exposure_subtracted_markets, evaluate_exposure_subtracted_policy
    prepared_add = prepare_exposure_subtracted_markets(pair.selection, cfg, additive.eta, 6.0, 2.0)
    out = access.evaluate(
        "selection", evaluate_exposure_subtracted_policy, prepared_add, additive,
        6.0, omega=1.0, cfg=cfg, label="additive-parent-only",
    )
    _assert_j(out, source["selection_stats"]["J"], "additive")
    hash_bridge_records.append({
        "task": "additive_score", "target": "rho=-0.4",
        **historical_hash_bridge(
            pair, source,
            actual_parent_selection_j=outcome_means(out)["J"],
            expected_parent_selection_j=float(source["selection_stats"]["J"]),
        ),
    })
    checks.append({"task": "additive_score", "target": "rho=-0.4", "status": "PASS"})

    # Curvature.
    curvature = read_policy_records(package_root / "results_baseline/raw_campaign_outputs/campaign_b1/data/curvature_misspecification_omega1.csv")
    source = one_record(curvature, {"root_seed": root, "true_gamma": 1.5})
    cfg8 = ModelConfig(capacity=8.0)
    pair = standard_sample_pair(
        access=access, root_seed=root, cfg=cfg8, rho=-0.4,
        fit_markets=800, selection_markets=1800, label_prefix="check:curvature",
    )
    require_pair_identity(
        pair,
        c1_reuse_record(
            revision_root, root_seed=root, rho=-0.4, mechanism="RAAP"
        ),
    )
    mapped = {
        "policy_class": "RAAP", "kappa": source["kappa_true_gamma"],
        "reserve": source["reserve_true_gamma"], "reserve_quantile": source["reserve_q_true_gamma"],
        "quota": source["quota_true_gamma"], "fit_objective": source["fit_J_true_gamma"],
        "fit_revenue": 0.0, "fit_exposure": 0.0, "fit_capacity": 0.0,
        "quota_levels": source["quota_levels_true_gamma"],
        "positive_upgrades": source["positive_increments_true_gamma"],
        "no_trade": False, "fit_exceedance": 0.0,
        "fit_exceedance_probability": 0.0, "omega": 1.0, "capacity_limit": 8.0,
    }
    policy = deserialize_omega_policy(mapped)
    out = _evaluate_ranked(access, pair.selection, cfg8, 1.5, policy, 6.0, 1.0)
    _assert_j(out, source["holdout_J_true_gamma"], "curvature")
    hash_bridge_records.append({
        "task": "curvature", "target": "gamma=1.5",
        **historical_hash_bridge(
            pair, source,
            actual_parent_selection_j=outcome_means(out)["J"],
            expected_parent_selection_j=float(source["holdout_J_true_gamma"]),
            selection_hash_field="holdout_hash",
        ),
    })
    checks.append({"task": "curvature", "target": "gamma=1.5", "status": "PASS"})

    # E1 hard cap.
    e1_cfg = read_json(package_root / "results/current/revision_evidence/RAAP_E1_Hard_Cap_Evidence_v1.0/validated_run_20260909_02/CONFIG.json")
    e1_plan = pd.read_csv(package_root / "results/current/revision_evidence/RAAP_E1_Hard_Cap_Evidence_v1.0/validated_run_20260909_02/SEED_PLAN.csv").iloc[0].to_dict()
    e1_records = read_policy_records(
        package_root / "results/current/revision_evidence/RAAP_E1_Hard_Cap_Evidence_v1.0/validated_run_20260909_02/results/selected_policies_pre_confirmation.json",
        "policies",
    )
    source = one_record(e1_records, {"cell_id": str(e1_plan["cell_id"]), "root_seed": int(e1_plan["root_seed"])})
    cfg = ModelConfig(**e1_cfg["model"])
    pair = explicit_seed_pair(
        access=access, sampler=sample_markets,
        fit_args=(int(e1_cfg["fit_markets"]), cfg, float(e1_plan["rho"])),
        selection_args=(int(e1_cfg["selection_markets"]), cfg, float(e1_plan["rho"])),
        fit_seed=int(e1_plan["fit_seed"]), selection_seed=int(e1_plan["selection_seed"]),
        label_prefix="check:e1-hard",
    )
    require_pair_identity(pair, source)
    policy = deserialize_omega_policy(source)
    out = _evaluate_ranked(access, pair.selection, cfg, float(e1_cfg["gamma"]), policy, float(e1_cfg["lambda"]), float(e1_cfg["omega"]))
    _assert_j(out, source["selection_J"], "E1")
    checks.append({"task": "hard_cap", "target": str(e1_plan["cell_id"]), "status": "PASS"})

    # E2: the same cell-root across all three paths, including the allowed selection screen.
    e2_cfg = read_json(package_root / "results/current/revision_evidence/RAAP_E2_Common_Shock_Evidence_v1.0/validated_run_20260909_01/CONFIG.json")
    e2_plan = pd.read_csv(package_root / "results/current/revision_evidence/RAAP_E2_Common_Shock_Evidence_v1.0/validated_run_20260909_01/SEED_PLAN.csv").iloc[0].to_dict()
    scenarios = read_json(package_root / "results/current/revision_evidence/RAAP_E2_Common_Shock_Evidence_v1.0/validated_run_20260909_01/results/selected_policies_pre_verification.json")["scenarios"]
    scenario = one_record(scenarios, {"cell_id": str(e2_plan["cell_id"]), "root_seed": int(e2_plan["root_seed"])})
    cfg = ModelConfig(**e2_cfg["model"])
    pair = explicit_seed_pair(
        access=access, sampler=sample_markets_common_shock,
        fit_args=(int(e2_cfg["fit_markets"]), cfg, float(e2_plan["rho"]), float(e2_plan["tau"])),
        selection_args=(int(e2_cfg["selection_markets"]), cfg, float(e2_plan["rho"]), float(e2_plan["tau"])),
        fit_seed=int(e2_plan["fit_seed"]), selection_seed=int(e2_plan["selection_seed"]),
        hash_method="streaming_market_hash", label_prefix="check:e2-common",
    )
    require_pair_identity(pair, scenario)
    for source in scenario["policies"]:
        policy = deserialize_omega_policy(source)
        phase = "selection_risk_screen" if source["path"] == "correlation_aware_raap" else "selection"
        out = _evaluate_ranked(access, pair.selection, cfg, float(e2_cfg["gamma"]), policy, float(e2_cfg["lambda"]), float(e2_cfg["omega"]), phase=phase)
        _assert_j(out, source["selection_stats"]["J"], f"E2 {source['path']}")
    checks.append({"task": "common_shock", "target": "three-path-parent-only", "status": "PASS"})

    # Exercise allowed read and prove that every forbidden action blocks before callback.
    read_value = access.read("selection", lambda value: value, "selection-read", label="allowed-read")
    if read_value != "selection-read":
        raise AssertionError("allowed read callback did not execute")
    forbidden_callback_count = 0
    def forbidden_callback() -> None:
        nonlocal forbidden_callback_count
        forbidden_callback_count += 1
    for action in ("generate", "read", "evaluate"):
        for phase in ("economic_confirmation", "independent_risk"):
            try:
                access.invoke_action(action, phase, forbidden_callback, label="forbidden-check")
            except SampleAccessError:
                pass
            else:
                raise AssertionError(f"forbidden action was not blocked: {action}/{phase}")
    if forbidden_callback_count != 0:
        raise AssertionError("a forbidden callback executed")
    access.assert_fit_select_only()

    result = {
        "schema": "raap-affected-selection-parent-only-wiring-check-v1",
        "status": "PASS",
        "checks": checks,
        "historical_hash_bridges": hash_bridge_records,
        "search_call_counts": {
            "candidate_generation": 0, "top_candidate_selection": 0,
            "quota_solver": 0, "policy_search": 0,
        },
        "forbidden_callback_count": forbidden_callback_count,
        "sample_actions": access.called_actions(),
        "formal_result_directory_used": False,
        "confirmation_or_independent_risk_evaluated": False,
    }
    atomic_write_json(output, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run parent-only affected-selection wiring checks.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_check(args.revision_root.resolve(), args.package_root.resolve(), args.output.resolve())
    print({"status": result["status"], "checks": len(result["checks"])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
