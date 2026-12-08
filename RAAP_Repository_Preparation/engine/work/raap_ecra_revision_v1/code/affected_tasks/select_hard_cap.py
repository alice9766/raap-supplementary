from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from affected_selection_common import SampleAccessRecorder, assert_full_vector_hard_cap, read_json, sha256_file, stable_json_hash
from affected_selection_engine import (
    build_ranked_nested_data,
    result_record_from_nested,
    run_single_ranked_nested,
)
from affected_selection_outputs import (
    TaskExecutionReceipt, atomic_write_csv, atomic_write_json,
    checkpoint_records_or_none, validate_nested_selection_order,
    write_checkpoint, write_task_support_files,
)
from affected_selection_sources import (
    deserialize_omega_policy,
    ensure_package_imports,
    explicit_seed_pair,
    one_record,
    ranked_parent_coordinates,
    read_policy_records,
    require_pair_identity,
)


TASK = "hard_cap"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    source = read_json(package_root / config["source_config"])
    return [
        {
            "task": TASK,
            "cell_id": str(cell["cell_id"]),
            "root_seed": int(root),
            "rho": float(cell["rho"]),
            "policy_class": "hard_commitment_cap_raap",
            "hard_cap_constraint": "sum_full_quota_vector_le_capacity",
            "selection_provenance": "new",
        }
        for cell in source["cells"]
        for root in source["root_seeds"]
    ]


def execute_selection(
    *, config: dict[str, Any], revision_root: Path, package_root: Path,
    access: SampleAccessRecorder, protocol_sha256: str, workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.hard_cap import candidates_for_hard_cap_table, hard_cap_residual
    from ecr_raap.sla_admission import MARGIN_ONLY

    source_config = read_json(package_root / config["source_config"])
    plans = pd.read_csv(package_root / config["source_seed_plan"])
    parents = read_policy_records(
        package_root / config["parent_policy_source"], "policies"
    )
    cfg = ModelConfig(**source_config["model"])
    output = revision_root / "results" / "affected_selection_v1" / TASK
    source_sha = stable_json_hash({
        "source_config": sha256_file(package_root / config["source_config"]),
        "source_seed_plan": sha256_file(package_root / config["source_seed_plan"]),
        "parent_policy_source": sha256_file(package_root / config["parent_policy_source"]),
        "config": config,
    })
    rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    for plan in plans.to_dict("records"):
        target_key = stable_json_hash({
            "cell_id": str(plan["cell_id"]), "root_seed": int(plan["root_seed"])
        })
        checkpoint = output / "runs" / f"{plan['cell_id']}__{int(plan['root_seed'])}.json"
        saved = checkpoint_records_or_none(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
        )
        if saved is not None:
            rows.extend(saved)
            checkpoints.append(str(checkpoint))
            continue
        group_start = len(rows)
        pair = explicit_seed_pair(
            access=access, sampler=sample_markets,
            fit_args=(int(source_config["fit_markets"]), cfg, float(plan["rho"])),
            selection_args=(
                int(source_config["selection_markets"]), cfg, float(plan["rho"])
            ), fit_seed=int(plan["fit_seed"]),
            selection_seed=int(plan["selection_seed"]),
            label_prefix=f"{TASK}:{plan['cell_id']}:{int(plan['root_seed'])}",
        )
        source = one_record(parents, {
            "cell_id": str(plan["cell_id"]), "root_seed": int(plan["root_seed"])
        })
        require_pair_identity(pair, source)
        parent = ranked_parent_coordinates(
            source, policy_class="hard_commitment_cap_raap"
        )
        parent_object = deserialize_omega_policy(source)
        nested = build_ranked_nested_data(
            fit=pair.fit, selection=pair.selection, cfg=cfg,
            gamma=float(source_config["gamma"]), sla=MARGIN_ONLY,
            threshold_method="hard_cap", eps_design=0.04,
            upper_quantile=0.995,
        )
        def candidates(table, weight):
            pool = candidates_for_hard_cap_table(
                table, weight, float(source_config["lambda"]), cfg,
                policy_class="hard_commitment_cap_raap",
                omega=float(source_config["omega"]),
            )
            for policy in pool:
                if not policy.no_trade:
                    assert_full_vector_hard_cap(policy.quota, cfg.capacity)
                    if hard_cap_residual(policy.quota, cfg) > 1e-10:
                        raise AssertionError("source hard-cap residual is positive")
            return pool
        result = run_single_ranked_nested(
            nested=nested, cfg=cfg,
            liability_price=float(source_config["lambda"]),
            omega=float(source_config["omega"]), parent=parent,
            parent_object=parent_object, access=access,
            candidate_builder=candidates,
            output_policy_class="hard_commitment_cap_raap", top_per_weight=5,
        )
        precision = result_record_from_nested(result)
        if abs(
            precision["parent_31_selection_J"] - float(source["selection_J"])
        ) > 1e-9:
            raise AssertionError("E1 parent selection objective mismatch")
        final_quota = precision["policy_121"]["quota"]
        assert_full_vector_hard_cap(final_quota, cfg.capacity)
        rows.append({
            "task": TASK, "cell_id": str(plan["cell_id"]),
            "root_seed": int(plan["root_seed"]), "rho": float(plan["rho"]),
            "policy_class": "hard_commitment_cap_raap",
            "hard_cap_constraint": "sum_full_quota_vector_le_capacity",
            "full_quota_sum_121": float(sum(final_quota)),
            "full_quota_residual_121": max(0.0, float(sum(final_quota)) - cfg.capacity),
            "selection_provenance": "new", "fit_seed": pair.fit_seed,
            "selection_seed": pair.selection_seed, "fit_hash": pair.fit_hash,
            "selection_hash": pair.selection_hash,
            "source_policy_hash": source.get("policy_hash"), **precision,
        })
        write_checkpoint(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
            records=rows[group_start:],
        )
        checkpoints.append(str(checkpoint))
    if len(rows) != int(config["target_policy_records"]):
        raise AssertionError("E1 hard-cap target-policy count mismatch")
    review = bool(pd.DataFrame(rows).groupby(["rho"])[
        "relative_change_61_to_121"
    ].mean().gt(0.001).any())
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
