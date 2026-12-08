from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from affected_exposure_subtracted_grid import estimate_exposure_subtracted_on_grid
from affected_search_refinement import nested_threshold_grids, nested_weight_sets
from affected_selection_common import SampleAccessRecorder, read_json, sha256_file, stable_json_hash
from affected_selection_engine import outcome_means, scalar_mapping_key, serialize_policy
from affected_selection_outputs import (
    TaskExecutionReceipt, atomic_write_csv, atomic_write_json,
    checkpoint_records_or_none, validate_nested_selection_order,
    write_checkpoint, write_task_support_files,
)
from affected_selection_sources import (
    c1_reuse_record,
    ensure_package_imports,
    historical_hash_bridge,
    one_record,
    read_policy_records,
    require_pair_identity,
    standard_sample_pair,
)

TASK = "additive_score"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    del package_root
    roots = range(2026071201, 2026071201 + int(config["root_seeds"]))
    return [
        {
            "task": TASK,
            "root_seed": int(root),
            "rho": float(rho),
            "policy_class": "exposure_subtracted",
            "selection_provenance": "new",
        }
        for rho in config["rho"]
        for root in roots
    ]


def _deserialize_parent(record: dict[str, Any]) -> Any:
    from ecr_raap.exposure_subtracted import ExposureSubtractedPolicy

    return ExposureSubtractedPolicy(
        policy_class=str(record["policy_class"]), eta=float(record["eta"]),
        theta=float(record["theta"]), reserve=float(record["reserve"]),
        reserve_quantile=float(record["reserve_quantile"]),
        quota=np.asarray(record["quota"], dtype=float),
        fit_objective=float(record["fit_objective"]),
        fit_revenue=float(record["fit_revenue"]),
        fit_exposure=float(record["fit_exposure"]),
        fit_capacity=float(record["fit_capacity"]),
        quota_levels=int(record["quota_levels"]),
        positive_upgrades=int(record["positive_upgrades"]),
        no_trade=bool(record["no_trade"]),
        fit_exceedance=float(record["fit_exceedance"]),
        fit_exceedance_probability=float(record["fit_exceedance_probability"]),
        omega=float(record["omega"]), capacity_limit=float(record["capacity_limit"]),
    )


def _same_parent(policy: Any, parent: Any) -> bool:
    return (
        np.isclose(float(policy.eta), float(parent.eta), atol=1e-10, rtol=0.0)
        and np.isclose(float(policy.reserve), float(parent.reserve), atol=1e-10, rtol=0.0)
        and np.allclose(policy.quota, parent.quota, atol=1e-10, rtol=0.0)
    )


def _select_spec(
    *, spec: int, etas: tuple[float, ...], tables: dict[float, Any],
    selection_prepared: dict[float, Any], parent: Any, cfg: Any, lam: float,
    omega: float, access: SampleAccessRecorder,
) -> tuple[Any, dict[str, Any], int, int]:
    from ecr_raap.exposure_subtracted import (
        candidates_for_exposure_subtracted_table,
        select_exposure_subtracted_on_holdout,
        top_exposure_subtracted_candidates,
    )

    finalists: list[Any] = []
    raw_count = 0
    retained_count = 0
    parent_seen = False
    for eta in etas:
        candidates = list(candidates_for_exposure_subtracted_table(
            tables[eta], eta, lam, cfg, tiered=True, omega=omega
        ))
        raw_count += len(candidates)
        retained = list(top_exposure_subtracted_candidates(candidates, 5))
        if np.isclose(eta, float(parent.eta), atol=1e-10, rtol=0.0):
            matches = [policy for policy in candidates if _same_parent(policy, parent)]
            if len(matches) != 1:
                raise AssertionError(
                    f"expected one generated additive parent candidate; found {len(matches)}"
                )
            retained.append(matches[0])
            parent_seen = True
        unique = {(
            round(float(p.eta), 12), round(float(p.reserve), 12),
            tuple(round(float(x), 12) for x in np.asarray(p.quota))
        ): p for p in retained}
        retained = list(unique.values())
        retained_count += len(retained)
        selected, _ = access.evaluate(
            "selection", select_exposure_subtracted_on_holdout,
            retained, selection_prepared, lam, omega=omega, cfg=cfg,
            tolerance_fraction=0.0, label=f"additive-{spec}-within-eta",
        )
        finalists.append(selected)
    if not parent_seen:
        raise AssertionError(f"additive parent eta is absent from {spec}-point grid")
    selected, outcomes = access.evaluate(
        "selection", select_exposure_subtracted_on_holdout,
        finalists, selection_prepared, lam, omega=omega, cfg=cfg,
        tolerance_fraction=0.0, label=f"additive-{spec}-global",
    )
    return selected, outcomes, raw_count, retained_count


def execute_selection(
    *, config: dict[str, Any], revision_root: Path, package_root: Path,
    access: SampleAccessRecorder, protocol_sha256: str, workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.exposure_subtracted import (
        evaluate_exposure_subtracted_policy,
        prepare_exposure_subtracted_markets,
    )
    from ecr_raap.sla_admission import MARGIN_ONLY

    source_config = read_json(package_root / config["source_config"])
    parents = read_policy_records(package_root / config["parent_policy_source"], "policies")
    cfg = ModelConfig(capacity=float(source_config["capacity"]))
    lam = float(source_config["lambda"])
    omega = float(source_config["omega"])
    gamma = float(source_config["gamma"])
    eta_sets = nested_weight_sets(0.0, 4.0)
    output = revision_root / "results" / "affected_selection_v1" / TASK
    source_sha = stable_json_hash({
        "source_config": sha256_file(package_root / config["source_config"]),
        "parent_policy_source": sha256_file(package_root / config["parent_policy_source"]),
        "config": config,
    })
    rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    for root_seed in source_config["root_seeds"]:
        for rho in source_config["rho"]:
            target_key = stable_json_hash({"root_seed": int(root_seed), "rho": float(rho)})
            checkpoint = output / "runs" / f"root_{int(root_seed)}_rho_{float(rho):+.1f}.json"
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
                access=access, root_seed=int(root_seed), cfg=cfg, rho=float(rho),
                fit_markets=int(source_config["fit_markets"]),
                selection_markets=int(source_config["selection_markets"]),
                label_prefix=f"{TASK}:{root_seed}:{float(rho):+.1f}",
            )
            source = one_record(parents, {
                "root_seed": int(root_seed), "rho": float(rho),
                "policy_class": "exposure_subtracted",
            })
            c1_identity = c1_reuse_record(
                revision_root, root_seed=int(root_seed), rho=float(rho),
                mechanism="RAAP",
            )
            require_pair_identity(pair, c1_identity)
            parent = _deserialize_parent(source)
            fit_prepared = {
                eta: prepare_exposure_subtracted_markets(
                    pair.fit, cfg, eta, lam, gamma
                ) for eta in eta_sets[121]
            }
            selection_prepared = {
                eta: prepare_exposure_subtracted_markets(
                    pair.selection, cfg, eta, lam, gamma
                ) for eta in eta_sets[121]
            }
            tables: dict[int, dict[float, Any]] = {61: {}, 121: {}}
            grids: dict[int, dict[float, Any]] = {61: {}, 121: {}}
            for eta in eta_sets[121]:
                nested = nested_threshold_grids(
                    fit_prepared[eta].sorted_scores, n_buyers=cfg.n_buyers,
                    eps_design=MARGIN_ONLY.eps_design, method="iid_binomial",
                    sla=MARGIN_ONLY, upper_quantile=0.995,
                )
                for spec in (61, 121):
                    if eta in eta_sets[spec]:
                        grid = nested.as_mapping()[spec]
                        grids[spec][eta] = grid
                        tables[spec][eta] = estimate_exposure_subtracted_on_grid(
                            fit_prepared[eta], grid, sla=MARGIN_ONLY
                        )
            parent_out = access.evaluate(
                "selection", evaluate_exposure_subtracted_policy,
                selection_prepared[scalar_mapping_key(selection_prepared, parent.eta)],
                parent, lam, omega=omega, cfg=cfg,
                label="additive-parent-selection-bridge",
            )
            bridge = historical_hash_bridge(
                pair, source,
                actual_parent_selection_j=outcome_means(parent_out)["J"],
                expected_parent_selection_j=float(source["selection_stats"]["J"]),
                tolerance=float(config["historical_hash_bridge"]["parent_selection_objective_tolerance"]),
            )
            selected: dict[int, tuple[Any, dict[str, Any], int, int]] = {}
            for spec in (61, 121):
                selected[spec] = _select_spec(
                    spec=spec, etas=eta_sets[spec], tables=tables[spec],
                    selection_prepared=selection_prepared, parent=parent,
                    cfg=cfg, lam=lam, omega=omega, access=access,
                )
            final = selected[121][0]
            fit_out = access.evaluate(
                "fit", evaluate_exposure_subtracted_policy,
                fit_prepared[final.eta], final, lam, omega=omega, cfg=cfg,
                label="additive-final-fit",
            )
            parent_j = outcome_means(parent_out)["J"]
            j61 = outcome_means(selected[61][1])["J"]
            j121 = outcome_means(selected[121][1])["J"]
            if abs(parent_j - float(source["selection_stats"]["J"])) > 1e-9:
                raise AssertionError("additive parent selection objective mismatch")
            policy61 = serialize_policy(selected[61][0])
            policy121 = serialize_policy(final)
            rows.append({
                "task": TASK, "root_seed": int(root_seed), "rho": float(rho),
                "policy_class": "exposure_subtracted", "selection_provenance": "new",
                "fit_seed": pair.fit_seed, "selection_seed": pair.selection_seed,
                "fit_hash": pair.fit_hash, "selection_hash": pair.selection_hash,
                "source_policy_hash": stable_json_hash({
                    "eta": source["eta"], "reserve": source["reserve"],
                    "quota": source["quota"],
                }),
                **bridge,
                "parent_31_selection_J": parent_j,
                "selected_61_selection_J": j61, "selected_121_selection_J": j121,
                "relative_change_31_to_121": (j121-parent_j)/max(abs(parent_j), 1e-12),
                "relative_change_61_to_121": (j121-j61)/max(abs(j61), 1e-12),
                "continue_threshold_fraction": 0.001,
                "continue_refinement_record": (j121-j61)/max(abs(j61), 1e-12) > 0.001,
                "policy_61": policy61, "policy_121": policy121,
                "fit_121": outcome_means(fit_out),
                "selection_61": outcome_means(selected[61][1]),
                "selection_121": outcome_means(selected[121][1]),
                "raw_candidate_count_61": selected[61][2],
                "raw_candidate_count_121": selected[121][2],
                "retained_candidate_count_61": selected[61][3],
                "retained_candidate_count_121": selected[121][3],
                "parent_candidate_retained_61": True,
                "parent_candidate_retained_121": True,
                "candidate_origin_121": grids[121][final.eta].origin_for(final.reserve),
            })
            write_checkpoint(
                checkpoint, protocol_sha256=protocol_sha256,
                target_key_sha256=target_key, source_sha256=source_sha,
                records=rows[group_start:],
            )
            checkpoints.append(str(checkpoint))
    if len(rows) != int(config["target_policy_records"]):
        raise AssertionError("additive target-policy count mismatch")
    frame = pd.DataFrame(rows)
    review = bool(frame.groupby("rho")["relative_change_61_to_121"].mean().gt(0.001).any())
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
