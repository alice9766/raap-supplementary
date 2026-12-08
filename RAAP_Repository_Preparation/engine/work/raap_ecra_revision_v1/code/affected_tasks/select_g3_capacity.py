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
from affected_selection_common import read_json
from affected_selection_registry import g3_design_cells
from affected_selection_sources import (
    c1_reuse_record,
    common_shock_sample_pair,
    deserialize_omega_policy,
    ensure_package_imports,
    historical_hash_bridge,
    one_record,
    ranked_parent_coordinates,
    read_policy_records,
    require_pair_identity,
)


TASK = "g3_capacity"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    source = read_json(package_root / config["source_config"])
    records = []
    for rho, tau, sla_method, quota_floor, omega in g3_design_cells(source):
        reused = (
            tau == 0.0
            and sla_method == "point_alpha"
            and quota_floor == 0.5
            and omega == 1.0
            and rho in {-0.4, 0.0, 0.4}
        )
        for root in source["root_seeds"]:
            records.append({
                "task": TASK,
                "root_seed": int(root),
                "rho": rho,
                "tau": tau,
                "sla_method": sla_method,
                "quota_floor": quota_floor,
                "omega": omega,
                "policy_class": "RAAP",
                "selection_provenance": "reused_c1" if reused else "new",
            })
    return records


def execute_selection(
    *, config: dict[str, Any], revision_root: Path, package_root: Path,
    access: SampleAccessRecorder, protocol_sha256: str, workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.optimize_omega import candidates_for_table_omega
    from ecr_raap.sla_admission import MARGIN_ONLY, SLAConfig

    source_config = read_json(package_root / config["source_config"])
    parent_records = read_policy_records(
        package_root / config["parent_policy_source"], "policies"
    )
    cells = g3_design_cells(source_config)
    output = revision_root / "results" / "affected_selection_v1" / TASK
    source_sha = stable_json_hash({
        "source_config": sha256_file(package_root / config["source_config"]),
        "parent_policy_source": sha256_file(package_root / config["parent_policy_source"]),
        "c1_source": sha256_file(revision_root / config["reuse"]["source"]),
        "config": config,
    })
    rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    groups = sorted({(cell[0], cell[1]) for cell in cells})
    for root_seed in source_config["root_seeds"]:
        for rho, tau in groups:
            target_key = stable_json_hash({
                "root_seed": int(root_seed), "rho": float(rho), "tau": float(tau)
            })
            checkpoint = output / "runs" / f"root_{root_seed}_rho_{rho:+.1f}_tau_{tau:.1f}.json"
            saved = checkpoint_records_or_none(
                checkpoint, protocol_sha256=protocol_sha256,
                target_key_sha256=target_key, source_sha256=source_sha,
            )
            if saved is not None:
                rows.extend(saved)
                checkpoints.append(str(checkpoint))
                continue
            group_start = len(rows)
            base_cfg = ModelConfig(capacity=float(source_config["capacity"]))
            pair = common_shock_sample_pair(
                access=access, root_seed=int(root_seed), cfg=base_cfg,
                rho=float(rho), tau=float(tau),
                fit_markets=int(source_config["fit_markets"]),
                selection_markets=int(source_config["selection_markets"]),
                label_prefix=f"{TASK}:{root_seed}:{rho:+.1f}:{tau:.1f}",
            )
            if tau == 0.0 and rho in {-0.4, 0.0, 0.4}:
                c1_identity = c1_reuse_record(
                    revision_root, root_seed=int(root_seed), rho=float(rho),
                    mechanism="RAAP",
                )
                require_pair_identity(pair, c1_identity)
            method_cells = [cell for cell in cells if cell[0] == rho and cell[1] == tau]
            nested_by_method = {}
            for method in sorted({cell[2] for cell in method_cells}):
                sla = MARGIN_ONLY if method == "point_alpha" else SLAConfig(
                    eps_report=0.05, eps_design=0.04,
                    k_method="empirical", ucb_conf=None,
                )
                nested_by_method[method] = build_ranked_nested_data(
                    fit=pair.fit, selection=pair.selection, cfg=base_cfg,
                    gamma=float(source_config["gamma"]), sla=sla,
                    threshold_method=(
                        "iid_binomial" if method == "point_alpha"
                        else "joint_admission_count"
                    ), eps_design=0.04, upper_quantile=0.995,
                )
            for _, _, method, quota_floor, omega in method_cells:
                metadata = {
                    "task": TASK, "root_seed": int(root_seed),
                    "rho": float(rho), "tau": float(tau),
                    "sla_method": str(method), "quota_floor": float(quota_floor),
                    "omega": float(omega), "policy_class": "RAAP",
                }
                reused = (
                    tau == 0.0 and method == "point_alpha"
                    and quota_floor == 0.5 and omega == 1.0
                    and rho in {-0.4, 0.0, 0.4}
                )
                if reused:
                    record = c1_reuse_record(
                        revision_root, root_seed=int(root_seed), rho=float(rho),
                        mechanism="RAAP",
                    )
                    require_pair_identity(pair, record)
                    rows.append({**metadata, **record})
                    continue
                source = one_record(parent_records, {
                    "root_seed": int(root_seed), "rho": float(rho),
                    "tau": float(tau), "sla_method": str(method),
                    "quota_floor": float(quota_floor), "omega": float(omega),
                })
                parent_raw = source["policy"]
                parent = ranked_parent_coordinates(parent_raw, policy_class="RAAP")
                parent_object = deserialize_omega_policy(source)
                cfg = ModelConfig(
                    capacity=float(source_config["capacity"]),
                    quota_floor=float(quota_floor),
                )
                parent_out = evaluate_ranked_policy(
                    access, "selection", nested_by_method[method].selection_prepared,
                    parent_object, float(source_config["lambda"]), float(omega), cfg,
                )
                bridge = historical_hash_bridge(
                    pair, source,
                    actual_parent_selection_j=outcome_means(parent_out)["J"],
                    expected_parent_selection_j=float(source["selection_stats"]["J"]),
                    tolerance=float(config["historical_hash_bridge"]["parent_selection_objective_tolerance"]),
                )
                def candidates(table, weight, _cfg=cfg, _omega=omega):
                    return candidates_for_table_omega(
                        table, weight, float(source_config["lambda"]), _cfg,
                        True, "RAAP", omega=float(_omega),
                    )
                result = run_single_ranked_nested(
                    nested=nested_by_method[method], cfg=cfg,
                    liability_price=float(source_config["lambda"]),
                    omega=float(omega), parent=parent,
                    parent_object=parent_object, access=access,
                    candidate_builder=candidates, output_policy_class="RAAP",
                    top_per_weight=5,
                )
                precision = result_record_from_nested(result)
                if abs(
                    precision["parent_31_selection_J"]
                    - float(source["selection_stats"]["J"])
                ) > 1e-9:
                    raise AssertionError("G3 parent selection objective mismatch")
                rows.append({
                    **metadata, "selection_provenance": "new",
                    "fit_seed": pair.fit_seed, "selection_seed": pair.selection_seed,
                    "fit_hash": pair.fit_hash, "selection_hash": pair.selection_hash,
                    "source_policy_hash": parent.source_policy_hash,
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
        raise AssertionError("G3 target-policy count mismatch")
    new_count = sum(row["selection_provenance"] == "new" for row in rows)
    precision_rows = [{key: row[key] for key in (
        "task", "root_seed", "rho", "tau", "sla_method", "quota_floor",
        "omega", "policy_class", "relative_change_31_to_121",
        "relative_change_61_to_121",
    )} for row in rows]
    frame = pd.DataFrame(precision_rows)
    group_fields = ["rho", "tau", "sla_method", "quota_floor", "omega", "policy_class"]
    review = bool((frame.groupby(group_fields)["relative_change_61_to_121"].mean() > 0.001).any())
    status = "REFINEMENT_REVIEW_REQUIRED" if review else "FROZEN_PRE_EVALUATION"
    validate_nested_selection_order(rows, task=TASK)
    selected_path = output / "selected_policies.csv"
    precision_path = output / "selection_precision.csv"
    frozen_path = output / "selected_policies_pre_evaluation.json"
    actions_path = output / "sample_action_manifest.csv"
    atomic_write_csv(selected_path, rows)
    atomic_write_csv(precision_path, precision_rows)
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
        new_policy_selections=new_count,
        reused_target_policy_records=len(rows) - new_count,
        checkpoint_files=checkpoints,
        output_files=[str(selected_path), str(precision_path), str(frozen_path), str(actions_path), *support],
        sample_actions=access.called_actions(), refinement_review_required=review,
    )
