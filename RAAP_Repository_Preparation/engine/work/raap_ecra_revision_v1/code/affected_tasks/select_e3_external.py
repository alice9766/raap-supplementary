from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from affected_selection_common import SampleAccessRecorder, read_json, sha256_file, stable_json_hash
from affected_selection_engine import result_record_from_nested, run_four_class_nested
from affected_selection_outputs import (
    TaskExecutionReceipt,
    atomic_write_csv,
    atomic_write_json,
    checkpoint_is_reusable,
    validate_nested_selection_order,
    write_task_support_files,
)
from affected_selection_sources import (
    deserialize_fixed_policy,
    deserialize_omega_policy,
    ensure_package_imports,
    explicit_seed_pair,
    one_record,
    posted_parent_coordinates,
    ranked_parent_coordinates,
    read_policy_records,
    require_pair_identity,
)


TASK = "e3_external"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    source = read_json(package_root / config["source_config"])
    return [
        {
            "task": TASK,
            "cell_id": str(cell["cell_id"]),
            "root_seed": int(root),
            "rho": float(cell["rho"]),
            "policy_class": policy_class,
            "selection_provenance": "new",
            "sample_namespace_policy": config["sample_namespace_policy"],
        }
        for cell in source["cells"]
        for root in source["root_seeds"]
        for policy_class in config["policy_classes"]
    ]


def _parent_bundle(records: list[dict[str, Any]], cell_id: str, root_seed: int):
    source = {
        name: one_record(records, {
            "cell_id": str(cell_id), "root_seed": int(root_seed), "policy_class": name
        })
        for name in ("RAAP", "rank_allowance", "reputation_uniform", "posted_price")
    }
    coordinates = {
        name: ranked_parent_coordinates(source[name], policy_class=name)
        for name in ("RAAP", "rank_allowance", "reputation_uniform")
    }
    coordinates["posted_price"] = posted_parent_coordinates(source["posted_price"])
    objects = {
        name: deserialize_omega_policy(source[name])
        for name in ("RAAP", "rank_allowance", "reputation_uniform")
    }
    objects["posted_price"] = deserialize_fixed_policy(source["posted_price"])
    return source, coordinates, objects


def execute_selection(
    *,
    config: dict[str, Any],
    revision_root: Path,
    package_root: Path,
    access: SampleAccessRecorder,
    protocol_sha256: str,
    workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.sla_admission import MARGIN_ONLY

    source_config_path = package_root / config["source_config"]
    seed_plan_path = package_root / config["source_seed_plan"]
    parent_path = package_root / config["parent_policy_source"]
    source_config = read_json(source_config_path)
    seed_plan = pd.read_csv(seed_plan_path)
    parent_records = read_policy_records(parent_path, "policies")
    cells = {str(row["cell_id"]): row for row in source_config["cells"]}
    source_sha = stable_json_hash({
        "config": sha256_file(source_config_path),
        "seed_plan": sha256_file(seed_plan_path),
        "parents": sha256_file(parent_path),
    })
    output = revision_root / "results" / "affected_selection_v1" / TASK
    all_rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    for plan in seed_plan.to_dict("records"):
        cell_id = str(plan["cell_id"])
        root_seed = int(plan["root_seed"])
        target_key = stable_json_hash({"cell_id": cell_id, "root_seed": root_seed})
        checkpoint = output / "runs" / f"{cell_id}__{root_seed}.json"
        if checkpoint_is_reusable(
            checkpoint,
            protocol_sha256=protocol_sha256,
            target_key_sha256=target_key,
            source_sha256=source_sha,
        ):
            saved = read_json(checkpoint)
            all_rows.extend(saved["records"])
            checkpoints.append(str(checkpoint))
            continue
        if checkpoint.exists():
            raise FileExistsError(
                f"refusing to overwrite E3 checkpoint with a different identity: {checkpoint}"
            )
        cell = cells[cell_id]
        model = dict(source_config["model_common"])
        model.update({
            "n_buyers": int(cell["n_buyers"]),
            "capacity": float(cell["capacity"]),
            "value_mu": float(cell["value_mu"]),
            "value_sigma": float(cell["value_sigma"]),
        })
        cfg = ModelConfig(**model)
        pair = explicit_seed_pair(
            access=access,
            sampler=sample_markets,
            fit_args=(int(source_config["fit_markets"]), cfg, float(cell["rho"])),
            selection_args=(
                int(source_config["selection_markets"]), cfg, float(cell["rho"])
            ),
            fit_seed=int(plan["fit_seed"]),
            selection_seed=int(plan["selection_seed"]),
            label_prefix=f"{TASK}:{cell_id}:{root_seed}",
        )
        source, parents, parent_objects = _parent_bundle(
            parent_records, cell_id, root_seed
        )
        require_pair_identity(pair, source["RAAP"])
        nested = run_four_class_nested(
            pair=pair,
            cfg=cfg,
            gamma=float(source_config["gamma"]),
            liability_price=float(source_config["lambda"]),
            omega=float(source_config["omega"]),
            sla=MARGIN_ONLY,
            threshold_method="iid_binomial",
            parents=parents,
            parent_objects=parent_objects,
            access=access,
            top_per_weight=5,
            upper_quantile=0.995,
        )
        rows: list[dict[str, Any]] = []
        for name, result in nested.items():
            precision = result_record_from_nested(result)
            if abs(precision["parent_31_selection_J"] - float(source[name]["selection_J"])) > 1e-9:
                raise AssertionError(f"E3 parent selection objective mismatch: {cell_id}, {root_seed}, {name}")
            rows.append({
                "task": TASK,
                "cell_id": cell_id,
                "root_seed": root_seed,
                "rho": float(cell["rho"]),
                "n_buyers": int(cell["n_buyers"]),
                "capacity": float(cell["capacity"]),
                "value_mu": float(cell["value_mu"]),
                "value_sigma": float(cell["value_sigma"]),
                "policy_class": name,
                "selection_provenance": "new",
                "fit_seed": pair.fit_seed,
                "selection_seed": pair.selection_seed,
                "fit_hash": pair.fit_hash,
                "selection_hash": pair.selection_hash,
                "source_policy_hash": source[name].get("policy_hash"),
                **precision,
            })
        checkpoint_value = {
            "schema": "raap-affected-selection-checkpoint-v1",
            "protocol_sha256": protocol_sha256,
            "source_sha256": source_sha,
            "target_key_sha256": target_key,
            "records": rows,
        }
        atomic_write_json(checkpoint, checkpoint_value)
        checkpoints.append(str(checkpoint))
        all_rows.extend(rows)
    if len(all_rows) != int(config["target_policy_records"]):
        raise AssertionError("E3 selected-policy record count mismatch")
    precision_rows = [{
        "task": row["task"], "cell_id": row["cell_id"],
        "policy_class": row["policy_class"], "root_seed": row["root_seed"],
        "relative_change_31_to_121": row["relative_change_31_to_121"],
        "relative_change_61_to_121": row["relative_change_61_to_121"],
    } for row in all_rows]
    precision_frame = pd.DataFrame(precision_rows)
    review = bool((precision_frame.groupby(["cell_id", "policy_class"])[
        "relative_change_61_to_121"
    ].mean() > 0.001).any())
    status = "REFINEMENT_REVIEW_REQUIRED" if review else "FROZEN_PRE_EVALUATION"
    validate_nested_selection_order(rows, task=TASK)
    selected_path = output / "selected_policies.csv"
    precision_path = output / "selection_precision.csv"
    frozen_path = output / "selected_policies_pre_evaluation.json"
    actions_path = output / "sample_action_manifest.csv"
    atomic_write_csv(selected_path, all_rows)
    atomic_write_csv(precision_path, precision_rows)
    atomic_write_csv(actions_path, access.called_actions())
    atomic_write_json(frozen_path, {
        "schema": "raap-affected-selected-policies-v1",
        "task": TASK,
        "status": status,
        "evaluation_started": False,
        "records": all_rows,
    })
    support = write_task_support_files(
        output, task=TASK, rows=all_rows, access_actions=access.called_actions(),
        status=status, expected_target=int(config["target_policy_records"]),
        expected_new=int(config["new_policy_selections"]),
        expected_reused=int(config["reused_target_policy_records"]),
    )
    return TaskExecutionReceipt(
        task=TASK,
        status=status,
        target_policy_records=len(all_rows),
        new_policy_selections=len(all_rows),
        reused_target_policy_records=0,
        checkpoint_files=checkpoints,
        output_files=[str(selected_path), str(precision_path), str(frozen_path), str(actions_path), *support],
        sample_actions=access.called_actions(),
        refinement_review_required=review,
    )
