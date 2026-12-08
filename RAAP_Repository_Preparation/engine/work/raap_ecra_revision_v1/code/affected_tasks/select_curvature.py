from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from affected_selection_common import SampleAccessRecorder, sha256_file, stable_json_hash
from affected_selection_engine import (
    build_ranked_nested_data,
    evaluate_ranked_policy,
    outcome_means,
    result_record_from_nested,
    run_single_ranked_nested,
)
from affected_selection_outputs import (
    TaskExecutionReceipt, atomic_write_csv, atomic_write_json,
    checkpoint_records_or_none, validate_nested_selection_order,
    write_checkpoint, write_task_support_files,
)
from affected_selection_sources import (
    c1_reuse_record,
    deserialize_omega_policy,
    ensure_package_imports,
    historical_hash_bridge,
    one_record,
    ranked_parent_coordinates,
    read_policy_records,
    require_pair_identity,
    standard_sample_pair,
)

TASK = "curvature"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    del package_root
    roots = range(
        int(config["root_seed_start"]),
        int(config["root_seed_start"]) + int(config["root_seeds"]),
    )
    return [
        {
            "task": TASK,
            "root_seed": int(root),
            "rho": float(config["rho"]),
            "capacity": float(config["capacity"]),
            "design_gamma": float(gamma),
            "policy_class": "RAAP",
            "selection_provenance": "new",
        }
        for root in roots
        for gamma in config["true_gamma"]
    ]


def execute_selection(
    *, config: dict[str, Any], revision_root: Path, package_root: Path,
    access: SampleAccessRecorder, protocol_sha256: str, workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.optimize_omega import candidates_for_table_omega
    from ecr_raap.sla_admission import MARGIN_ONLY

    parents = read_policy_records(package_root / config["parent_policy_source"])
    cfg = ModelConfig(capacity=float(config["capacity"]))
    output = revision_root / "results" / "affected_selection_v1" / TASK
    source_sha = stable_json_hash({
        "parent_policy_source": sha256_file(package_root / config["parent_policy_source"]),
        "config": config,
    })
    rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    roots = range(
        int(config["root_seed_start"]),
        int(config["root_seed_start"]) + int(config["root_seeds"]),
    )
    for root_seed in roots:
        target_key = stable_json_hash({"root_seed": int(root_seed)})
        checkpoint = output / "runs" / f"root_{int(root_seed)}.json"
        saved = checkpoint_records_or_none(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
        )
        if saved is not None:
            rows.extend(saved)
            checkpoints.append(str(checkpoint))
            continue
        group_start = len(rows)
        pair = standard_sample_pair(
            access=access, root_seed=int(root_seed), cfg=cfg,
            rho=float(config["rho"]), fit_markets=800, selection_markets=1800,
            label_prefix=f"{TASK}:{root_seed}",
        )
        c1_identity = c1_reuse_record(
            revision_root, root_seed=int(root_seed), rho=float(config["rho"]),
            mechanism="RAAP",
        )
        require_pair_identity(pair, c1_identity)
        for gamma in config["true_gamma"]:
            source = one_record(parents, {
                "root_seed": int(root_seed), "true_gamma": float(gamma),
            })
            mapped = {
                "policy_class": "RAAP", "kappa": source["kappa_true_gamma"],
                "reserve": source["reserve_true_gamma"],
                "reserve_quantile": source["reserve_q_true_gamma"],
                "quota": source["quota_true_gamma"],
                "fit_objective": source["fit_J_true_gamma"],
                "fit_revenue": 0.0, "fit_exposure": 0.0,
                "fit_capacity": 0.0,
                "quota_levels": source["quota_levels_true_gamma"],
                "positive_upgrades": source["positive_increments_true_gamma"],
                "no_trade": False, "fit_exceedance": 0.0,
                "fit_exceedance_probability": 0.0,
                "omega": config["omega"], "capacity_limit": config["capacity"],
            }
            parent = ranked_parent_coordinates(mapped, policy_class="RAAP")
            parent_object = deserialize_omega_policy(mapped)
            nested = build_ranked_nested_data(
                fit=pair.fit, selection=pair.selection, cfg=cfg,
                gamma=float(gamma), sla=MARGIN_ONLY,
                threshold_method="iid_binomial", eps_design=MARGIN_ONLY.eps_design,
                upper_quantile=0.995,
            )
            def candidates(table, weight):
                return candidates_for_table_omega(
                    table, weight, float(config["lambda"]), cfg, True, "RAAP",
                    omega=float(config["omega"]),
                )
            parent_out = evaluate_ranked_policy(
                access, "selection", nested.selection_prepared, parent_object,
                float(config["lambda"]), float(config["omega"]), cfg,
            )
            bridge = historical_hash_bridge(
                pair, source,
                actual_parent_selection_j=outcome_means(parent_out)["J"],
                expected_parent_selection_j=float(source["holdout_J_true_gamma"]),
                selection_hash_field="holdout_hash",
                tolerance=float(
                    config["historical_hash_bridge"][
                        "parent_selection_objective_tolerance"
                    ]
                ),
            )
            result = run_single_ranked_nested(
                nested=nested, cfg=cfg, liability_price=float(config["lambda"]),
                omega=float(config["omega"]), parent=parent,
                parent_object=parent_object, access=access,
                candidate_builder=candidates, output_policy_class="RAAP",
                top_per_weight=5,
            )
            precision = result_record_from_nested(result)
            if abs(
                precision["parent_31_selection_J"] - float(source["holdout_J_true_gamma"])
            ) > 1e-9:
                raise AssertionError("curvature parent selection objective mismatch")
            rows.append({
                "task": TASK, "root_seed": int(root_seed),
                "rho": float(config["rho"]), "capacity": float(config["capacity"]),
                "design_gamma": float(gamma), "policy_class": "RAAP",
                "selection_provenance": "new", "fit_seed": pair.fit_seed,
                "selection_seed": pair.selection_seed, "fit_hash": pair.fit_hash,
                "selection_hash": pair.selection_hash,
                "source_policy_hash": stable_json_hash({
                    "kappa": mapped["kappa"], "reserve": mapped["reserve"],
                    "quota": mapped["quota"], "gamma": float(gamma),
                }),
                **bridge,
                **precision,
            })
        write_checkpoint(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
            records=rows[group_start:],
        )
        checkpoints.append(str(checkpoint))
    if len(rows) != int(config["target_policy_records"]):
        raise AssertionError("curvature target-policy count mismatch")
    frame = pd.DataFrame(rows)
    review = bool(frame.groupby("design_gamma")["relative_change_61_to_121"].mean().gt(0.001).any())
    status = "REFINEMENT_REVIEW_REQUIRED" if review else "FROZEN_PRE_EVALUATION"
    validate_nested_selection_order(rows, task=TASK)
    selected_path = output / "selected_policies.csv"
    precision_path = output / "selection_precision.csv"
    frozen_path = output / "selected_policies_pre_evaluation.json"
    actions_path = output / "sample_action_manifest.csv"
    atomic_write_csv(selected_path, rows)
    atomic_write_csv(precision_path, rows)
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
        output_files=[str(selected_path), str(precision_path), str(frozen_path), str(actions_path), *support],
        sample_actions=access.called_actions(), refinement_review_required=review,
    )
