from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from affected_selection_common import (
    SampleAccessRecorder,
    assert_full_vector_hard_cap,
    read_json,
    sha256_file,
    stable_json_hash,
)
from affected_selection_engine import (
    SelectedSpec,
    build_ranked_nested_data,
    copy_policy_class,
    dedupe_policies,
    evaluate_ranked_policy,
    outcome_means,
    require_parent_candidate, scalar_mapping_key,
    result_record_from_nested,
    run_single_ranked_nested,
)
from affected_selection_outputs import (
    TaskExecutionReceipt, atomic_write_csv, atomic_write_json,
    checkpoint_payload_or_none, validate_nested_selection_order,
    write_checkpoint, write_task_support_files,
)
from affected_selection_sources import (
    deserialize_omega_policy,
    ensure_package_imports,
    explicit_seed_pair,
    one_record,
    ranked_parent_coordinates,
    require_pair_identity,
)


TASK = "common_shock"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    source = read_json(package_root / config["source_config"])
    records = []
    for cell in source["cells"]:
        for root in source["root_seeds"]:
            for path in config["paths"]:
                record = {
                    "task": TASK,
                    "cell_id": str(cell["cell_id"]),
                    "root_seed": int(root),
                    "rho": float(cell["rho"]),
                    "tau": float(cell["tau"]),
                    "policy_class": path,
                    "selection_provenance": "new",
                    "selection_risk_screen": path == "correlation_aware_raap",
                }
                if path == "hard_commitment_cap_raap":
                    record["hard_cap_constraint"] = "sum_full_quota_vector_le_capacity"
                records.append(record)
    return records


def _flatten_parent_records(path: Path) -> list[dict[str, Any]]:
    value = read_json(path)
    return [
        dict(policy)
        for scenario in value["scenarios"]
        for policy in scenario["policies"]
    ]


def _screen_candidate(
    prepared: Any, policy: Any, lam: float, omega: float, cfg: Any,
    confidence: float, eps_report: float,
) -> dict[str, Any]:
    from ecr_raap.capacity_sla import clopper_pearson_upper
    from ecr_raap.optimize_omega import evaluate_policy_omega

    outcomes = evaluate_policy_omega(
        prepared, policy, lam, omega=omega, cfg=cfg
    )
    indicator = np.asarray(outcomes["exceedance_indicator"], dtype=int)
    count = int(indicator.sum())
    upper = float(clopper_pearson_upper(count, indicator.size, conf=confidence))
    return {
        "policy": policy, "outcomes": outcomes,
        "selection_J": float(np.asarray(outcomes["objective"]).mean()),
        "admission": float(np.asarray(outcomes["admission_count"]).mean()),
        "violation_count": count,
        "violation_frequency": float(indicator.mean()),
        "pointwise_upper": upper,
        "screen_pass": bool(upper <= eps_report),
    }


def _choose_screened(items: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [item for item in items if item["screen_pass"]]
    if not eligible:
        raise RuntimeError("no policy passes the correlation-aware selection screen")
    best = max(float(item["selection_J"]) for item in eligible)
    finalists = [item for item in eligible if float(item["selection_J"]) >= best]
    finalists.sort(key=lambda item: (
        float(item["policy"].kappa), -float(item["admission"]),
        int(item["policy"].quota_levels),
        float(item["policy"].reserve_quantile),
    ))
    return finalists[0]


def _select_screened_spec(
    *, spec: int, nested: Any, cfg: Any, lam: float, omega: float,
    parent: Any, access: SampleAccessRecorder, confidence: float,
    eps_report: float, screen_rows: list[dict[str, Any]], metadata: dict[str, Any],
    carryover_policy: Any | None = None,
) -> SelectedSpec:
    from ecr_raap.optimize_omega import candidates_for_table_omega, top_candidates_omega

    finalists: list[dict[str, Any]] = []
    raw_count = 0
    retained_count = 0
    parent_seen = False
    carryover_seen = carryover_policy is None
    for weight in nested.weight_sets[spec]:
        candidates = list(candidates_for_table_omega(
            nested.tables[spec][weight], weight, lam, cfg, True,
            "correlation_aware_raap", omega=omega,
        ))
        raw_count += len(candidates)
        retained = list(top_candidates_omega(candidates, 5))
        if np.isclose(weight, parent.kappa, atol=1e-10, rtol=0.0):
            retained.append(require_parent_candidate(candidates, parent))
            parent_seen = True
        if carryover_policy is not None and np.isclose(
            weight, carryover_policy.kappa, atol=1e-10, rtol=0.0,
        ):
            retained.append(carryover_policy)
            carryover_seen = True
        retained = dedupe_policies(retained)
        retained_count += len(retained)
        scored = [
            access.evaluate(
                "selection_risk_screen", _screen_candidate,
                nested.selection_prepared[
                    scalar_mapping_key(nested.selection_prepared, policy.kappa)
                ],
                policy, lam, omega, cfg,
                confidence, eps_report,
                label=f"correlation-screen-{spec}",
            ) for policy in retained
        ]
        for item in scored:
            screen_rows.append({
                **metadata, "precision_spec": int(spec),
                "kappa": float(item["policy"].kappa),
                "reserve": float(item["policy"].reserve),
                "selection_J": float(item["selection_J"]),
                "selection_violation_count": int(item["violation_count"]),
                "selection_violation_frequency": float(item["violation_frequency"]),
                "selection_pointwise_upper": float(item["pointwise_upper"]),
                "selection_screen_pass": bool(item["screen_pass"]),
            })
        passed = [item for item in scored if item["screen_pass"]]
        if passed:
            finalists.append(_choose_screened(passed))
    if not parent_seen:
        raise AssertionError(f"correlation-aware parent absent from spec={spec}")
    if not carryover_seen:
        raise AssertionError(
            f"correlation-aware carryover weight absent from spec={spec}"
        )
    chosen = _choose_screened(finalists)
    return SelectedSpec(
        spec=int(spec),
        policy=copy_policy_class(chosen["policy"], "correlation_aware_raap"),
        selection_outcomes=chosen["outcomes"],
        raw_candidate_count=raw_count,
        retained_candidate_count=retained_count,
        parent_candidate_retained=True,
    )


def execute_selection(
    *, config: dict[str, Any], revision_root: Path, package_root: Path,
    access: SampleAccessRecorder, protocol_sha256: str, workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets_common_shock
    from ecr_raap.hard_cap import candidates_for_hard_cap_table, hard_cap_residual
    from ecr_raap.optimize_omega import candidates_for_table_omega
    from ecr_raap.sla_admission import MARGIN_ONLY, SLAConfig

    source_config = read_json(package_root / config["source_config"])
    plans = pd.read_csv(package_root / config["source_seed_plan"])
    parents = _flatten_parent_records(package_root / config["parent_policy_source"])
    cfg = ModelConfig(**source_config["model"])
    lam = float(source_config["lambda"])
    omega = float(source_config["omega"])
    gamma = float(source_config["gamma"])
    empirical_sla = SLAConfig(
        eps_report=float(source_config["eps_report"]),
        eps_design=float(source_config["eps_design"]),
        k_method="empirical", ucb_conf=None,
    )
    output = revision_root / "results" / "affected_selection_v1" / TASK
    source_sha = stable_json_hash({
        "source_config": sha256_file(package_root / config["source_config"]),
        "source_seed_plan": sha256_file(package_root / config["source_seed_plan"]),
        "parent_policy_source": sha256_file(package_root / config["parent_policy_source"]),
        "config": config,
    })
    rows: list[dict[str, Any]] = []
    screen_rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    for plan in plans.to_dict("records"):
        target_key = stable_json_hash({
            "cell_id": str(plan["cell_id"]), "root_seed": int(plan["root_seed"])
        })
        checkpoint = output / "runs" / f"{plan['cell_id']}__{int(plan['root_seed'])}.json"
        saved = checkpoint_payload_or_none(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
        )
        if saved is not None:
            rows.extend(saved["records"])
            screen_rows.extend(saved.get("screen_rows", []))
            checkpoints.append(str(checkpoint))
            continue
        group_start = len(rows)
        screen_start = len(screen_rows)
        pair = explicit_seed_pair(
            access=access, sampler=sample_markets_common_shock,
            fit_args=(int(source_config["fit_markets"]), cfg, float(plan["rho"]), float(plan["tau"])),
            selection_args=(int(source_config["selection_markets"]), cfg, float(plan["rho"]), float(plan["tau"])),
            fit_seed=int(plan["fit_seed"]), selection_seed=int(plan["selection_seed"]),
            hash_method="streaming_market_hash",
            label_prefix=f"{TASK}:{plan['cell_id']}:{int(plan['root_seed'])}",
        )
        path_sources = {
            path: one_record(parents, {
                "cell_id": str(plan["cell_id"]), "root_seed": int(plan["root_seed"]),
                "path": path,
            }) for path in config["paths"]
        }
        for source in path_sources.values():
            require_pair_identity(pair, source)
        parent_coords = {
            path: ranked_parent_coordinates(
                source["policy"], policy_class=path,
                source_policy_hash=str(source["policy_hash"]),
            ) for path, source in path_sources.items()
        }
        parent_objects = {
            path: deserialize_omega_policy(source)
            for path, source in path_sources.items()
        }
        nested_iid = build_ranked_nested_data(
            fit=pair.fit, selection=pair.selection, cfg=cfg, gamma=gamma,
            sla=MARGIN_ONLY, threshold_method="iid_binomial",
            eps_design=float(source_config["eps_design"]), upper_quantile=0.995,
        )
        nested_joint = build_ranked_nested_data(
            fit=pair.fit, selection=pair.selection, cfg=cfg, gamma=gamma,
            sla=empirical_sla, threshold_method="joint_admission_count",
            eps_design=float(source_config["eps_design"]), upper_quantile=0.995,
        )
        nested_hard = build_ranked_nested_data(
            fit=pair.fit, selection=pair.selection, cfg=cfg, gamma=gamma,
            sla=MARGIN_ONLY, threshold_method="hard_cap",
            eps_design=float(source_config["eps_design"]), upper_quantile=0.995,
        )
        def standard_candidates(table, weight):
            return candidates_for_table_omega(
                table, weight, lam, cfg, True, "independence_calibrated_raap",
                omega=omega,
            )
        standard = run_single_ranked_nested(
            nested=nested_iid, cfg=cfg, liability_price=lam, omega=omega,
            parent=parent_coords["independence_calibrated_raap"],
            parent_object=parent_objects["independence_calibrated_raap"],
            access=access, candidate_builder=standard_candidates,
            output_policy_class="independence_calibrated_raap", top_per_weight=5,
        )
        def hard_candidates(table, weight):
            pool = candidates_for_hard_cap_table(
                table, weight, lam, cfg, policy_class="hard_commitment_cap_raap",
                omega=omega,
            )
            for policy in pool:
                if not policy.no_trade:
                    assert_full_vector_hard_cap(policy.quota, cfg.capacity)
                    if hard_cap_residual(policy.quota, cfg) > 1e-10:
                        raise AssertionError("common-shock hard-cap residual is positive")
            return pool
        hard = run_single_ranked_nested(
            nested=nested_hard, cfg=cfg, liability_price=lam, omega=omega,
            parent=parent_coords["hard_commitment_cap_raap"],
            parent_object=parent_objects["hard_commitment_cap_raap"],
            access=access, candidate_builder=hard_candidates,
            output_policy_class="hard_commitment_cap_raap", top_per_weight=5,
        )
        screen_meta = {
            "task": TASK, "cell_id": str(plan["cell_id"]),
            "root_seed": int(plan["root_seed"]), "rho": float(plan["rho"]),
            "tau": float(plan["tau"]), "path": "correlation_aware_raap",
        }
        corr_61 = _select_screened_spec(
            spec=61, nested=nested_joint, cfg=cfg, lam=lam, omega=omega,
            parent=parent_coords["correlation_aware_raap"], access=access,
            confidence=float(source_config["selection_confidence"]),
            eps_report=float(source_config["eps_report"]),
            screen_rows=screen_rows, metadata=screen_meta,
        )
        corr_121 = _select_screened_spec(
            spec=121, nested=nested_joint, cfg=cfg, lam=lam, omega=omega,
            parent=parent_coords["correlation_aware_raap"], access=access,
            confidence=float(source_config["selection_confidence"]),
            eps_report=float(source_config["eps_report"]),
            screen_rows=screen_rows, metadata=screen_meta,
            carryover_policy=corr_61.policy,
        )
        corr_selected = {61: corr_61, 121: corr_121}
        corr_parent_out = evaluate_ranked_policy(
            access, "selection", nested_joint.selection_prepared,
            parent_objects["correlation_aware_raap"], lam, omega, cfg,
        )
        corr_final = corr_selected[121].policy
        corr_fit = evaluate_ranked_policy(
            access, "fit", nested_joint.fit_prepared, corr_final, lam, omega, cfg,
        )
        correlation = {
            "parent_selection": outcome_means(corr_parent_out),
            "selected_61": corr_selected[61], "selected_121": corr_selected[121],
            "fit_outcomes_121": corr_fit,
            "candidate_origin_121": nested_joint.grids[121][corr_final.kappa].origin_for(corr_final.reserve),
        }
        results = {
            "independence_calibrated_raap": standard,
            "correlation_aware_raap": correlation,
            "hard_commitment_cap_raap": hard,
        }
        for path, result in results.items():
            precision = result_record_from_nested(result)
            source = path_sources[path]
            if abs(
                precision["parent_31_selection_J"] - float(source["selection_stats"]["J"])
            ) > 1e-9:
                raise AssertionError(f"common-shock parent selection objective mismatch: {path}")
            record = {
                "task": TASK, "cell_id": str(plan["cell_id"]),
                "root_seed": int(plan["root_seed"]), "rho": float(plan["rho"]),
                "tau": float(plan["tau"]), "policy_class": path,
                "selection_risk_screen": path == "correlation_aware_raap",
                "selection_provenance": "new", "fit_seed": pair.fit_seed,
                "selection_seed": pair.selection_seed, "fit_hash": pair.fit_hash,
                "selection_hash": pair.selection_hash,
                "source_policy_hash": str(source["policy_hash"]), **precision,
            }
            if path == "hard_commitment_cap_raap":
                quota = precision["policy_121"]["quota"]
                assert_full_vector_hard_cap(quota, cfg.capacity)
                record.update({
                    "hard_cap_constraint": "sum_full_quota_vector_le_capacity",
                    "full_quota_sum_121": float(sum(quota)),
                    "full_quota_residual_121": max(0.0, float(sum(quota))-cfg.capacity),
                })
            rows.append(record)
        write_checkpoint(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
            records=rows[group_start:], extra={"screen_rows": screen_rows[screen_start:]},
        )
        checkpoints.append(str(checkpoint))
    if len(rows) != int(config["target_policy_records"]):
        raise AssertionError("common-shock target-policy count mismatch")
    frame = pd.DataFrame(rows)
    review = bool(frame.groupby(["tau", "policy_class"])[
        "relative_change_61_to_121"
    ].mean().gt(0.001).any())
    status = "REFINEMENT_REVIEW_REQUIRED" if review else "FROZEN_PRE_EVALUATION"
    validate_nested_selection_order(rows, task=TASK)
    selected_path = output / "selected_policies.csv"
    precision_path = output / "selection_precision.csv"
    frozen_path = output / "selected_policies_pre_evaluation.json"
    actions_path = output / "sample_action_manifest.csv"
    screen_path = output / "selection_risk_screen.csv"
    atomic_write_csv(selected_path, rows)
    atomic_write_csv(precision_path, rows)
    atomic_write_csv(screen_path, screen_rows)
    atomic_write_csv(actions_path, access.called_actions())
    atomic_write_json(frozen_path, {
        "schema": "raap-affected-selected-policies-v1", "task": TASK,
        "status": status, "evaluation_started": False, "records": rows,
    })
    support = write_task_support_files(
        output, task=TASK, rows=rows, access_actions=access.called_actions(),
        status=status, expected_target=int(config["target_policy_records"]),
        expected_new=int(config["new_policy_selections"]),
        expected_reused=int(config["reused_target_policy_records"]),
    )
    return TaskExecutionReceipt(
        task=TASK, status=status, target_policy_records=len(rows),
        new_policy_selections=len(rows), reused_target_policy_records=0,
        checkpoint_files=checkpoints,
        output_files=[str(selected_path), str(precision_path), str(frozen_path), str(actions_path), str(screen_path), *support],
        sample_actions=access.called_actions(), refinement_review_required=review,
    )
