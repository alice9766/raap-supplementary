from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from affected_search_refinement import nested_threshold_grids
from affected_selection_common import SampleAccessRecorder, sha256_file, stable_json_hash
from affected_selection_engine import (
    build_ranked_nested_data,
    evaluate_ranked_policy,
    outcome_means,
    result_record_from_nested,
    run_four_class_nested,
)
from affected_selection_outputs import (
    TaskExecutionReceipt, atomic_write_csv, atomic_write_json,
    checkpoint_records_or_none, validate_nested_selection_order,
    write_checkpoint, write_task_support_files,
)
from affected_selection_registry import campaign_a_design_cells
from affected_selection_sources import (
    c1_reuse_record,
    deserialize_fixed_policy,
    deserialize_omega_policy,
    ensure_package_imports,
    historical_hash_bridge,
    one_record,
    posted_parent_coordinates,
    ranked_parent_coordinates,
    read_policy_records,
    require_pair_identity,
    standard_sample_pair,
)


TASK = "campaign_a"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    del package_root
    roots = range(
        int(config["root_seed_start"]),
        int(config["root_seed_start"]) + int(config["root_seeds"]),
    )
    records = []
    for rho, capacity, liability_price in campaign_a_design_cells(config):
        reused = (
            capacity == 12.0
            and liability_price == 6.0
            and rho in {-0.4, 0.0, 0.4}
        )
        for root in roots:
            for policy_class in config["policy_classes"]:
                records.append({
                    "task": TASK,
                    "root_seed": int(root),
                    "rho": rho,
                    "capacity": capacity,
                    "lambda": liability_price,
                    "omega": 1.0,
                    "gamma": 2.0,
                    "policy_class": policy_class,
                    "selection_provenance": "reused_c1" if reused else "new",
                })
    return records


def _source_parent_bundle(
    records: list[dict[str, Any]],
    *, root_seed: int, rho: float, capacity: float, liability_price: float,
):
    source = {
        name: one_record(records, {
            "root_seed": int(root_seed), "rho": float(rho),
            "capacity": float(capacity), "lam": float(liability_price),
            "mechanism": name, "omega": 1.0,
        })
        for name in ("RAAP", "rank_allowance", "reputation_uniform", "posted_price")
    }
    parents = {
        name: ranked_parent_coordinates(
            source[name], policy_class=name, quota_field="quota_vector",
            source_policy_hash=None,
        )
        for name in ("RAAP", "rank_allowance", "reputation_uniform")
    }
    parents["posted_price"] = posted_parent_coordinates(
        source["posted_price"], quota_field="quota_vector"
    )
    objects = {
        name: deserialize_omega_policy(source[name])
        for name in ("RAAP", "rank_allowance", "reputation_uniform")
    }
    objects["posted_price"] = deserialize_fixed_policy(source["posted_price"])
    return source, parents, objects


def execute_selection(
    *, config: dict[str, Any], revision_root: Path, package_root: Path,
    access: SampleAccessRecorder, protocol_sha256: str, workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.sla_admission import MARGIN_ONLY

    source_records = read_policy_records(
        package_root / config["parent_policy_source"]
    )
    output = revision_root / "results" / "affected_selection_v1" / TASK
    source_sha = stable_json_hash({
        "parent_policy_source": sha256_file(package_root / config["parent_policy_source"]),
        "config": config,
    })
    cells = campaign_a_design_cells(config)
    rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    for root_seed in range(
        int(config["root_seed_start"]),
        int(config["root_seed_start"]) + int(config["root_seeds"]),
    ):
        for rho in sorted({cell[0] for cell in cells}):
            target_key = stable_json_hash({"root_seed": root_seed, "rho": rho})
            checkpoint = output / "runs" / f"root_{root_seed}_rho_{rho:+.1f}.json"
            saved = checkpoint_records_or_none(
                checkpoint, protocol_sha256=protocol_sha256,
                target_key_sha256=target_key, source_sha256=source_sha,
            )
            if saved is not None:
                rows.extend(saved)
                checkpoints.append(str(checkpoint))
                continue
            group_start = len(rows)
            sampling_cfg = ModelConfig(capacity=12.0)
            pair = standard_sample_pair(
                access=access, root_seed=root_seed, cfg=sampling_cfg, rho=rho,
                fit_markets=800, selection_markets=1800,
                label_prefix=f"{TASK}:{root_seed}:{rho:+.1f}",
            )
            if rho in {-0.4, 0.0, 0.4}:
                c1_identity = c1_reuse_record(
                    revision_root, root_seed=root_seed, rho=rho, mechanism="RAAP"
                )
                require_pair_identity(pair, c1_identity)
            nested_data = build_ranked_nested_data(
                fit=pair.fit, selection=pair.selection, cfg=sampling_cfg,
                gamma=2.0, sla=MARGIN_ONLY, threshold_method="iid_binomial",
                eps_design=0.04, upper_quantile=0.995,
            )
            posted_grids = nested_threshold_grids(
                pair.fit.valuation, n_buyers=sampling_cfg.n_buyers,
                eps_design=0.04, method="iid_binomial", sla=MARGIN_ONLY,
                upper_quantile=0.995,
            )
            for _, capacity, liability_price in [c for c in cells if c[0] == rho]:
                metadata = {
                    "task": TASK, "root_seed": root_seed, "rho": rho,
                    "capacity": capacity, "lambda": liability_price,
                    "omega": 1.0, "gamma": 2.0,
                }
                reused = (
                    capacity == 12.0 and liability_price == 6.0
                    and rho in {-0.4, 0.0, 0.4}
                )
                if reused:
                    for mechanism in config["policy_classes"]:
                        record = c1_reuse_record(
                            revision_root, root_seed=root_seed, rho=rho,
                            mechanism=mechanism,
                        )
                        require_pair_identity(pair, record)
                        rows.append({**metadata, "policy_class": mechanism, **record})
                    continue
                cfg = ModelConfig(capacity=float(capacity))
                source, parents, objects = _source_parent_bundle(
                    source_records, root_seed=root_seed, rho=rho,
                    capacity=capacity, liability_price=liability_price,
                )
                bridge: dict[str, dict[str, Any]] = {}
                for mechanism in ("RAAP", "rank_allowance", "reputation_uniform"):
                    parent_out = evaluate_ranked_policy(
                        access, "selection", nested_data.selection_prepared,
                        objects[mechanism], liability_price, 1.0, cfg,
                    )
                    bridge[mechanism] = historical_hash_bridge(
                        pair, source[mechanism],
                        actual_parent_selection_j=outcome_means(parent_out)["J"],
                        expected_parent_selection_j=float(source[mechanism]["holdout_J"]),
                        selection_hash_field="holdout_hash",
                        tolerance=float(config["historical_hash_bridge"]["parent_selection_objective_tolerance"]),
                    )
                from ecr_raap.baselines_omega import evaluate_fixed_plan_omega
                posted_out = access.evaluate(
                    "selection", evaluate_fixed_plan_omega,
                    pair.selection, cfg, 2.0, objects["posted_price"],
                    liability_price, 1.0, label="campaign-parent-posted-bridge",
                )
                bridge["posted_price"] = historical_hash_bridge(
                    pair, source["posted_price"],
                    actual_parent_selection_j=outcome_means(posted_out)["J"],
                    expected_parent_selection_j=float(source["posted_price"]["holdout_J"]),
                    selection_hash_field="holdout_hash",
                    tolerance=float(config["historical_hash_bridge"]["parent_selection_objective_tolerance"]),
                )
                nested = run_four_class_nested(
                    pair=pair, cfg=cfg, gamma=2.0,
                    liability_price=liability_price, omega=1.0, sla=MARGIN_ONLY,
                    threshold_method="iid_binomial", parents=parents,
                    parent_objects=objects, access=access, top_per_weight=5,
                    upper_quantile=0.995, ranked_nested=nested_data,
                    posted_grids=posted_grids,
                )
                for mechanism, result in nested.items():
                    precision = result_record_from_nested(result)
                    if abs(
                        precision["parent_31_selection_J"]
                        - float(source[mechanism]["holdout_J"])
                    ) > 1e-9:
                        raise AssertionError("Campaign A parent selection mismatch")
                    rows.append({
                        **metadata, "policy_class": mechanism,
                        "selection_provenance": "new",
                        "fit_seed": pair.fit_seed,
                        "selection_seed": pair.selection_seed,
                        "fit_hash": pair.fit_hash,
                        "selection_hash": pair.selection_hash,
                        "source_policy_hash": parents[mechanism].source_policy_hash,
                        **bridge[mechanism],
                        **precision,
                    })
            group_rows = rows[group_start:]
            write_checkpoint(
                checkpoint, protocol_sha256=protocol_sha256,
                target_key_sha256=target_key, source_sha256=source_sha,
                records=group_rows,
            )
            checkpoints.append(str(checkpoint))
    if len(rows) != int(config["target_policy_records"]):
        raise AssertionError("Campaign A target-policy count mismatch")
    new_count = sum(row["selection_provenance"] == "new" for row in rows)
    reused_count = len(rows) - new_count
    precision = [{
        key: row[key] for key in (
            "task", "root_seed", "rho", "capacity", "lambda", "policy_class",
            "relative_change_31_to_121", "relative_change_61_to_121",
        )
    } for row in rows]
    frame = pd.DataFrame(precision)
    review = bool((frame.groupby(["rho", "capacity", "lambda", "policy_class"])[
        "relative_change_61_to_121"
    ].mean() > 0.001).any())
    status = "REFINEMENT_REVIEW_REQUIRED" if review else "FROZEN_PRE_EVALUATION"
    validate_nested_selection_order(rows, task=TASK)
    selected_path = output / "selected_policies.csv"
    precision_path = output / "selection_precision.csv"
    frozen_path = output / "selected_policies_pre_evaluation.json"
    actions_path = output / "sample_action_manifest.csv"
    atomic_write_csv(selected_path, rows)
    atomic_write_csv(precision_path, precision)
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
        reused_target_policy_records=reused_count,
        checkpoint_files=checkpoints,
        output_files=[str(selected_path), str(precision_path), str(frozen_path), str(actions_path), *support],
        sample_actions=access.called_actions(),
        refinement_review_required=review,
    )
