from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from affected_search_refinement import (
    iid_point_alpha_grid,
    joint_admission_threshold_grid,
    nested_threshold_grids,
    nested_weight_grid,
    nested_weight_sets,
)
from affected_selection_common import (
    SampleAccessRecorder,
    read_json,
    sha256_file,
    stable_json_hash,
)
from affected_selection_engine import (
    ParentPolicyCoordinates,
    SelectedSpec,
    evaluate_ranked_policy,
    outcome_means,
    select_posted_spec,
    select_single_ranked_spec,
    serialize_policy,
)
from affected_selection_outputs import (
    atomic_write_csv,
    atomic_write_json,
    checkpoint_payload_or_none,
    write_checkpoint,
)
from affected_selection_sources import (
    common_shock_sample_pair,
    deserialize_fixed_policy,
    deserialize_omega_policy,
    ensure_package_imports,
    one_record,
    posted_parent_coordinates,
    ranked_parent_coordinates,
    require_pair_identity,
    standard_sample_pair,
)
from search_grid_refinement import contains_values, estimate_coefficients_on_grid


CONFIG_RELATIVE = Path("configs/affected_selection_targeted241_v1.json")
RESULT_RELATIVE = Path("results/affected_selection_241_v1")


@dataclass(frozen=True)
class Ranked241Data:
    kappas: tuple[float, ...]
    fit_prepared: dict[float, Any]
    selection_prepared: dict[float, Any]
    grids: dict[float, Any]
    tables: dict[float, Any]


def _same(left: Any, right: Any) -> bool:
    if isinstance(right, float):
        return bool(np.isclose(float(left), right, atol=1e-12, rtol=0.0))
    return left == right


def _matching_rows(
    records: Sequence[Mapping[str, Any]], criteria: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return [
        dict(row) for row in records
        if all(_same(row.get(key), value) for key, value in criteria.items())
    ]


def _task_group_fields(task: str) -> tuple[str, ...]:
    if task == "campaign_a":
        return ("rho", "capacity", "lambda", "policy_class")
    if task == "g3_capacity":
        return (
            "rho", "tau", "sla_method", "quota_floor", "omega",
            "policy_class",
        )
    raise KeyError(task)


def build_target_manifest(
    revision_root: Path, config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    sources = config["sources"]
    rows: list[dict[str, Any]] = []
    for task in ("campaign_a", "g3_capacity"):
        source_key = (
            "campaign_a_selected_policies"
            if task == "campaign_a"
            else "g3_selected_policies"
        )
        frozen = read_json(revision_root / sources[source_key])
        if frozen.get("evaluation_started") is not False:
            raise AssertionError(f"{task} source is not pre-evaluation")
        records = frozen.get("records")
        if not isinstance(records, list):
            raise TypeError(f"{task} frozen policy records are invalid")
        fields = _task_group_fields(task)
        roots = config[task].get("root_seeds")
        if roots is None:
            g3_source = read_json(
                Path(config["package_root"]) / config[task]["source_config"]
            )
            roots = g3_source["root_seeds"]
        for group in config[task]["trigger_groups"]:
            criteria = {field: group[field] for field in fields}
            matched = _matching_rows(records, criteria)
            if len(matched) != len(roots):
                raise AssertionError(
                    f"{task} trigger group has {len(matched)} records, "
                    f"expected {len(roots)}: {criteria}"
                )
            actual_mean = float(np.mean([
                float(row["relative_change_61_to_121"]) for row in matched
            ]))
            expected_mean = float(group["mean_relative_change_61_to_121"])
            if abs(actual_mean - expected_mean) > 1e-12:
                raise AssertionError(f"{task} trigger mean changed: {criteria}")
            if actual_mean <= float(
                config["mean_selection_objective_improvement_trigger_fraction"]
            ):
                raise AssertionError(f"{task} group no longer triggers: {criteria}")
            for root_seed in roots:
                source = one_record(matched, {"root_seed": int(root_seed)})
                rows.append({
                    "target_task": task,
                    "root_seed": int(root_seed),
                    **criteria,
                    "source_mean_relative_change_61_to_121": actual_mean,
                    "source_policy_hash_121": str(
                        source["policy_121"]["policy_hash"]
                    ),
                })
    keys = [stable_json_hash(row) for row in rows]
    if len(rows) != int(config["target_policy_records"]):
        raise AssertionError("targeted-241 policy count mismatch")
    if len(set(keys)) != len(keys):
        raise AssertionError("targeted-241 target manifest contains duplicates")
    return rows


def _grid_for_scores(
    scores: np.ndarray,
    *,
    n_buyers: int,
    eps_design: float,
    method: str,
    sla: Any,
    points: int,
    upper_quantile: float,
) -> Any:
    if method == "iid_binomial":
        return iid_point_alpha_grid(
            scores,
            n_buyers=int(n_buyers),
            eps_design=float(eps_design),
            refined_points=int(points),
            upper_quantile=float(upper_quantile),
        )
    if method == "joint_admission_count":
        return joint_admission_threshold_grid(
            scores,
            n_buyers=int(n_buyers),
            eps_design=float(eps_design),
            sla=sla,
            refined_points=int(points),
            upper_quantile=float(upper_quantile),
        )
    raise ValueError(f"unsupported targeted-241 threshold method: {method}")


def _build_ranked_241_data(
    *,
    fit: Any,
    selection: Any,
    cfg: Any,
    gamma: float,
    sla: Any,
    method: str,
    kappas: Sequence[float],
    eps_design: float,
    upper_quantile: float,
) -> Ranked241Data:
    from ecr_raap.mechanism import prepare_markets

    ordered = tuple(sorted(set(float(round(value, 12)) for value in kappas)))
    fit_prepared = {
        kappa: prepare_markets(fit, cfg, kappa, float(gamma))
        for kappa in ordered
    }
    selection_prepared = {
        kappa: prepare_markets(selection, cfg, kappa, float(gamma))
        for kappa in ordered
    }
    grids: dict[float, Any] = {}
    tables: dict[float, Any] = {}
    for kappa in ordered:
        scores = np.asarray(fit_prepared[kappa].sorted_scores, dtype=float)
        parent_grid = _grid_for_scores(
            scores,
            n_buyers=int(cfg.n_buyers),
            eps_design=float(eps_design),
            method=method,
            sla=sla,
            points=121,
            upper_quantile=float(upper_quantile),
        )
        grid = _grid_for_scores(
            scores,
            n_buyers=int(cfg.n_buyers),
            eps_design=float(eps_design),
            method=method,
            sla=sla,
            points=241,
            upper_quantile=float(upper_quantile),
        )
        if not contains_values(grid.values, parent_grid.values):
            raise AssertionError("121-point thresholds are absent from 241 points")
        grids[kappa] = grid
        tables[kappa] = estimate_coefficients_on_grid(
            fit_prepared[kappa], grid, sla=sla
        )
    return Ranked241Data(
        kappas=ordered,
        fit_prepared=fit_prepared,
        selection_prepared=selection_prepared,
        grids=grids,
        tables=tables,
    )


def _base_precision_record(
    *,
    source: Mapping[str, Any],
    selected: SelectedSpec,
    parent_selection: Mapping[str, Any],
    fit_outcomes: Mapping[str, Any],
    candidate_origin: str,
    threshold_fraction: float,
) -> dict[str, Any]:
    j121 = float(outcome_means(parent_selection)["J"])
    j241 = float(outcome_means(selected.selection_outcomes)["J"])
    expected = float(source["selected_121_selection_J"])
    if abs(j121 - expected) > 1e-10:
        raise AssertionError("121-point selected policy objective changed")
    if j241 < j121 - 1e-12:
        raise AssertionError("241-point selection is worse than its 121-point parent")
    relative = float((j241 - j121) / max(abs(j121), 1e-12))
    return {
        "search_version": "targeted241",
        "selection_provenance": "new",
        "selected_121_selection_J": j121,
        "selected_241_selection_J": j241,
        "relative_change_121_to_241": relative,
        "continue_threshold_fraction": float(threshold_fraction),
        "continue_refinement_record": bool(relative > float(threshold_fraction)),
        "policy_121": dict(source["policy_121"]),
        "policy_241": serialize_policy(selected.policy),
        "selection_121": outcome_means(parent_selection),
        "selection_241": outcome_means(selected.selection_outcomes),
        "fit_241": outcome_means(fit_outcomes),
        "raw_candidate_count_241": int(selected.raw_candidate_count),
        "retained_candidate_count_241": int(selected.retained_candidate_count),
        "parent_candidate_retained_241": bool(
            selected.parent_candidate_retained
        ),
        "candidate_origin_241": str(candidate_origin),
        "source_policy_hash_121": str(source["policy_121"]["policy_hash"]),
    }


def validate_121_to_241_order(
    rows: Sequence[Mapping[str, Any]], *, atol: float = 1e-12
) -> None:
    violations = [
        row for row in rows
        if float(row["selected_241_selection_J"])
        < float(row["selected_121_selection_J"]) - float(atol)
    ]
    if violations:
        raise AssertionError(
            "targeted-241 nested selection ordering failed for "
            f"{len(violations)} record(s)"
        )


def _run_campaign_group(
    *,
    revision_root: Path,
    config: Mapping[str, Any],
    root_seed: int,
    rho: float,
    groups: Sequence[Mapping[str, Any]],
    source_records: Sequence[Mapping[str, Any]],
    access: SampleAccessRecorder,
    protocol_sha256: str,
) -> list[dict[str, Any]]:
    from ecr_raap.baselines_omega import evaluate_fixed_plan_omega
    from ecr_raap.config import ModelConfig
    from ecr_raap.optimize_omega import candidates_for_table_omega
    from ecr_raap.sla_admission import MARGIN_ONLY

    settings = config["campaign_a"]
    cfg = ModelConfig(capacity=12.0)
    pair = standard_sample_pair(
        access=access,
        root_seed=int(root_seed),
        cfg=cfg,
        rho=float(rho),
        fit_markets=int(settings["fit_markets"]),
        selection_markets=int(settings["selection_markets"]),
        label_prefix=f"targeted241:campaign:{root_seed}:{rho:+.1f}",
    )
    rows: list[dict[str, Any]] = []
    ranked_data: Ranked241Data | None = None
    posted_parent_grid = nested_threshold_grids(
        np.asarray(pair.fit.valuation, dtype=float),
        n_buyers=int(cfg.n_buyers),
        eps_design=float(settings["eps_design"]),
        method="iid_binomial",
        sla=MARGIN_ONLY,
        upper_quantile=float(config["threshold_quantile_upper"]),
    ).grid121
    posted_grid = _grid_for_scores(
        np.asarray(pair.fit.valuation, dtype=float),
        n_buyers=int(cfg.n_buyers),
        eps_design=float(settings["eps_design"]),
        method="iid_binomial",
        sla=MARGIN_ONLY,
        points=int(config["threshold_quantile_points"]),
        upper_quantile=float(config["threshold_quantile_upper"]),
    )
    if not contains_values(posted_grid.values, posted_parent_grid.values):
        raise AssertionError("posted 121-point thresholds are absent from 241 points")
    for group in groups:
        criteria = {
            "root_seed": int(root_seed),
            "rho": float(rho),
            "capacity": float(group["capacity"]),
            "lambda": float(group["lambda"]),
            "policy_class": str(group["policy_class"]),
        }
        source = one_record(source_records, criteria)
        require_pair_identity(pair, source)
        mechanism = str(group["policy_class"])
        liability_price = float(group["lambda"])
        metadata = {
            "target_task": "campaign_a",
            "root_seed": int(root_seed),
            "rho": float(rho),
            "capacity": float(group["capacity"]),
            "lambda": liability_price,
            "omega": float(settings["omega"]),
            "gamma": float(settings["gamma"]),
            "policy_class": mechanism,
            "fit_seed": pair.fit_seed,
            "selection_seed": pair.selection_seed,
            "fit_hash": pair.fit_hash,
            "selection_hash": pair.selection_hash,
            "protocol_sha256": protocol_sha256,
        }
        if mechanism == "posted_price":
            parent_policy = deserialize_fixed_policy(source["policy_121"])
            parent = posted_parent_coordinates(source["policy_121"])
            parent_out = access.evaluate(
                "selection",
                evaluate_fixed_plan_omega,
                pair.selection,
                cfg,
                float(settings["gamma"]),
                parent_policy,
                liability_price,
                float(settings["omega"]),
                label="targeted241:campaign:posted-parent",
            )
            selected = select_posted_spec(
                spec=241,
                fit=pair.fit,
                selection=pair.selection,
                grid=posted_grid,
                cfg=cfg,
                gamma=float(settings["gamma"]),
                liability_price=liability_price,
                omega=float(settings["omega"]),
                sla=MARGIN_ONLY,
                parent=parent,
                access=access,
                carryover_policy=parent_policy,
            )
            fit_out = access.evaluate(
                "fit",
                evaluate_fixed_plan_omega,
                pair.fit,
                cfg,
                float(settings["gamma"]),
                selected.policy,
                liability_price,
                float(settings["omega"]),
                label="targeted241:campaign:posted-fit",
            )
            origin = posted_grid.origin_for(float(selected.policy.price))
        elif mechanism == "rank_allowance":
            if ranked_data is None:
                ranked_data = _build_ranked_241_data(
                    fit=pair.fit,
                    selection=pair.selection,
                    cfg=cfg,
                    gamma=float(settings["gamma"]),
                    sla=MARGIN_ONLY,
                    method="iid_binomial",
                    kappas=(0.0,),
                    eps_design=float(settings["eps_design"]),
                    upper_quantile=float(config["threshold_quantile_upper"]),
                )
            parent_policy = deserialize_omega_policy(source["policy_121"])
            parent = ranked_parent_coordinates(
                source["policy_121"], policy_class=mechanism
            )
            parent_out = evaluate_ranked_policy(
                access,
                "selection",
                ranked_data.selection_prepared,
                parent_policy,
                liability_price,
                float(settings["omega"]),
                cfg,
            )

            def candidates(table: Any, weight: float) -> list[Any]:
                return candidates_for_table_omega(
                    table,
                    weight,
                    liability_price,
                    cfg,
                    True,
                    mechanism,
                    omega=float(settings["omega"]),
                )

            selected = select_single_ranked_spec(
                spec=241,
                kappas=ranked_data.kappas,
                tables=ranked_data.tables,
                selection_prepared=ranked_data.selection_prepared,
                cfg=cfg,
                liability_price=liability_price,
                omega=float(settings["omega"]),
                top_per_weight=int(config["top_thresholds_per_kappa"]),
                parent=parent,
                access=access,
                candidate_builder=candidates,
                output_policy_class=mechanism,
                carryover_policy=parent_policy,
            )
            fit_out = evaluate_ranked_policy(
                access,
                "fit",
                ranked_data.fit_prepared,
                selected.policy,
                liability_price,
                float(settings["omega"]),
                cfg,
            )
            origin = ranked_data.grids[float(selected.policy.kappa)].origin_for(
                float(selected.policy.reserve)
            )
        else:
            raise ValueError(f"unsupported Campaign A trigger class: {mechanism}")
        rows.append({
            **metadata,
            **_base_precision_record(
                source=source,
                selected=selected,
                parent_selection=parent_out,
                fit_outcomes=fit_out,
                candidate_origin=origin,
                threshold_fraction=float(
                    config["mean_selection_objective_improvement_trigger_fraction"]
                ),
            ),
        })
    return rows


def _run_g3_group(
    *,
    revision_root: Path,
    package_root: Path,
    config: Mapping[str, Any],
    root_seed: int,
    rho: float,
    tau: float,
    groups: Sequence[Mapping[str, Any]],
    source_records: Sequence[Mapping[str, Any]],
    access: SampleAccessRecorder,
    protocol_sha256: str,
) -> list[dict[str, Any]]:
    del revision_root
    from ecr_raap.config import ModelConfig
    from ecr_raap.optimize_omega import candidates_for_table_omega
    from ecr_raap.sla_admission import MARGIN_ONLY, SLAConfig

    settings = config["g3_capacity"]
    source_config = read_json(package_root / settings["source_config"])
    base_cfg = ModelConfig(capacity=float(source_config["capacity"]))
    pair = common_shock_sample_pair(
        access=access,
        root_seed=int(root_seed),
        cfg=base_cfg,
        rho=float(rho),
        tau=float(tau),
        fit_markets=int(source_config["fit_markets"]),
        selection_markets=int(source_config["selection_markets"]),
        label_prefix=f"targeted241:g3:{root_seed}:{rho:+.1f}:{tau:.1f}",
    )
    parent_weights = nested_weight_sets(
        float(config["kappa_min"]), float(config["kappa_max"])
    )[121]
    kappas = nested_weight_grid(
        float(config["kappa_min"]),
        float(config["kappa_max"]),
        int(config["kappa_points"]),
        parent_points=(31, 61, 121),
    )
    if not set(parent_weights).issubset(kappas):
        raise AssertionError("121-point weights are absent from 241 points")
    data_by_method: dict[str, Ranked241Data] = {}
    sla_by_method: dict[str, Any] = {}
    for method_name in sorted({str(group["sla_method"]) for group in groups}):
        sla = MARGIN_ONLY if method_name == "point_alpha" else SLAConfig(
            eps_report=0.05,
            eps_design=0.04,
            k_method="empirical",
            ucb_conf=None,
        )
        method = (
            "iid_binomial" if method_name == "point_alpha"
            else "joint_admission_count"
        )
        sla_by_method[method_name] = sla
        data_by_method[method_name] = _build_ranked_241_data(
            fit=pair.fit,
            selection=pair.selection,
            cfg=base_cfg,
            gamma=float(source_config["gamma"]),
            sla=sla,
            method=method,
            kappas=kappas,
            eps_design=float(sla.eps_design),
            upper_quantile=float(config["threshold_quantile_upper"]),
        )
    rows: list[dict[str, Any]] = []
    for group in groups:
        criteria = {
            "root_seed": int(root_seed),
            "rho": float(rho),
            "tau": float(tau),
            "sla_method": str(group["sla_method"]),
            "quota_floor": float(group["quota_floor"]),
            "omega": float(group["omega"]),
            "policy_class": "RAAP",
        }
        source = one_record(source_records, criteria)
        require_pair_identity(pair, source)
        method_name = str(group["sla_method"])
        data = data_by_method[method_name]
        cfg = ModelConfig(
            capacity=float(source_config["capacity"]),
            quota_floor=float(group["quota_floor"]),
        )
        liability_price = float(source_config["lambda"])
        omega = float(group["omega"])
        parent_policy = deserialize_omega_policy(source["policy_121"])
        parent = ranked_parent_coordinates(
            source["policy_121"], policy_class="RAAP"
        )
        parent_out = evaluate_ranked_policy(
            access,
            "selection",
            data.selection_prepared,
            parent_policy,
            liability_price,
            omega,
            cfg,
        )

        def candidates(table: Any, weight: float) -> list[Any]:
            return candidates_for_table_omega(
                table,
                weight,
                liability_price,
                cfg,
                True,
                "RAAP",
                omega=omega,
            )

        selected = select_single_ranked_spec(
            spec=241,
            kappas=data.kappas,
            tables=data.tables,
            selection_prepared=data.selection_prepared,
            cfg=cfg,
            liability_price=liability_price,
            omega=omega,
            top_per_weight=int(config["top_thresholds_per_kappa"]),
            parent=parent,
            access=access,
            candidate_builder=candidates,
            output_policy_class="RAAP",
            carryover_policy=parent_policy,
        )
        fit_out = evaluate_ranked_policy(
            access,
            "fit",
            data.fit_prepared,
            selected.policy,
            liability_price,
            omega,
            cfg,
        )
        origin = data.grids[float(selected.policy.kappa)].origin_for(
            float(selected.policy.reserve)
        )
        rows.append({
            "target_task": "g3_capacity",
            **criteria,
            "fit_seed": pair.fit_seed,
            "selection_seed": pair.selection_seed,
            "fit_hash": pair.fit_hash,
            "selection_hash": pair.selection_hash,
            "protocol_sha256": protocol_sha256,
            **_base_precision_record(
                source=source,
                selected=selected,
                parent_selection=parent_out,
                fit_outcomes=fit_out,
                candidate_origin=origin,
                threshold_fraction=float(
                    config["mean_selection_objective_improvement_trigger_fraction"]
                ),
            ),
        })
    return rows


def _require_protocol(
    revision_root: Path, config: Mapping[str, Any]
) -> str:
    execution = config["execution"]
    lock_path = revision_root / execution["protocol_lock"]
    lock = read_json(lock_path)
    if lock.get("status") != "LOCKED_BEFORE_TARGETED241_RESULTS":
        raise PermissionError("targeted-241 protocol lock is invalid")
    protocol_path = revision_root / str(lock["protocol_file"])
    protocol_sha256 = sha256_file(protocol_path)
    if protocol_sha256 != str(lock["protocol_sha256"]):
        raise PermissionError("targeted-241 protocol hash changed")
    protocol = read_json(protocol_path)
    for relative, expected in protocol["implementation_hashes"].items():
        if sha256_file(revision_root / relative) != str(expected):
            raise PermissionError(f"targeted-241 implementation changed: {relative}")
    source_manifest_path = revision_root / str(protocol["source_hash_manifest"])
    if sha256_file(source_manifest_path) != str(
        protocol["source_hash_manifest_sha256"]
    ):
        raise PermissionError("targeted-241 source manifest changed")
    for path_text, expected in read_json(source_manifest_path)["files"].items():
        if sha256_file(Path(path_text)) != str(expected):
            raise PermissionError(f"targeted-241 source changed: {path_text}")
    activation = read_json(revision_root / execution["activation_file"])
    if activation.get("status") != execution["activation_status"]:
        raise PermissionError("targeted-241 execution is not activated")
    if activation.get("protocol_sha256") != protocol_sha256:
        raise PermissionError("targeted-241 activation is bound to another protocol")
    return protocol_sha256


def execute(
    revision_root: Path, package_root: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    ensure_package_imports(package_root)
    protocol_sha256 = _require_protocol(revision_root, config)
    output = revision_root / RESULT_RELATIVE
    sources = config["sources"]
    campaign_records = read_json(
        revision_root / sources["campaign_a_selected_policies"]
    )["records"]
    g3_records = read_json(
        revision_root / sources["g3_selected_policies"]
    )["records"]
    source_sha = stable_json_hash({
        "config": sha256_file(revision_root / CONFIG_RELATIVE),
        "campaign": sha256_file(
            revision_root / sources["campaign_a_selected_policies"]
        ),
        "g3": sha256_file(revision_root / sources["g3_selected_policies"]),
        "g3_source_config": sha256_file(
            package_root / config["g3_capacity"]["source_config"]
        ),
    })
    access = SampleAccessRecorder()
    rows: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    sample_actions: list[dict[str, Any]] = []

    campaign_groups = config["campaign_a"]["trigger_groups"]
    for root_seed in config["campaign_a"]["root_seeds"]:
        for rho in sorted({float(group["rho"]) for group in campaign_groups}):
            groups = [
                group for group in campaign_groups
                if np.isclose(float(group["rho"]), rho, atol=1e-12, rtol=0.0)
            ]
            target_key = stable_json_hash({
                "target_task": "campaign_a",
                "root_seed": int(root_seed),
                "rho": float(rho),
            })
            checkpoint = output / "runs" / (
                f"campaign_root_{int(root_seed)}_rho_{rho:+.1f}.json"
            )
            payload = checkpoint_payload_or_none(
                checkpoint,
                protocol_sha256=protocol_sha256,
                target_key_sha256=target_key,
                source_sha256=source_sha,
            )
            if payload is None:
                action_start = len(access.called_actions())
                saved = _run_campaign_group(
                    revision_root=revision_root,
                    config=config,
                    root_seed=int(root_seed),
                    rho=float(rho),
                    groups=groups,
                    source_records=campaign_records,
                    access=access,
                    protocol_sha256=protocol_sha256,
                )
                checkpoint_actions = access.called_actions()[action_start:]
                write_checkpoint(
                    checkpoint,
                    protocol_sha256=protocol_sha256,
                    target_key_sha256=target_key,
                    source_sha256=source_sha,
                    records=saved,
                    extra={"sample_actions": checkpoint_actions},
                )
            else:
                saved = payload.get("records")
                checkpoint_actions = payload.get("sample_actions")
                if not isinstance(saved, list) or not isinstance(
                    checkpoint_actions, list
                ):
                    raise TypeError(
                        f"targeted-241 checkpoint payload is invalid: {checkpoint}"
                    )
            rows.extend(saved)
            sample_actions.extend(dict(row) for row in checkpoint_actions)
            checkpoints.append(str(checkpoint.resolve()))

    g3_groups = config["g3_capacity"]["trigger_groups"]
    g3_source = read_json(
        package_root / config["g3_capacity"]["source_config"]
    )
    for root_seed in g3_source["root_seeds"]:
        for tau in sorted({float(group["tau"]) for group in g3_groups}):
            groups = [
                group for group in g3_groups
                if np.isclose(float(group["tau"]), tau, atol=1e-12, rtol=0.0)
            ]
            rho = float(groups[0]["rho"])
            target_key = stable_json_hash({
                "target_task": "g3_capacity",
                "root_seed": int(root_seed),
                "rho": rho,
                "tau": float(tau),
            })
            checkpoint = output / "runs" / (
                f"g3_root_{int(root_seed)}_rho_{rho:+.1f}_tau_{tau:.1f}.json"
            )
            payload = checkpoint_payload_or_none(
                checkpoint,
                protocol_sha256=protocol_sha256,
                target_key_sha256=target_key,
                source_sha256=source_sha,
            )
            if payload is None:
                action_start = len(access.called_actions())
                saved = _run_g3_group(
                    revision_root=revision_root,
                    package_root=package_root,
                    config=config,
                    root_seed=int(root_seed),
                    rho=rho,
                    tau=float(tau),
                    groups=groups,
                    source_records=g3_records,
                    access=access,
                    protocol_sha256=protocol_sha256,
                )
                checkpoint_actions = access.called_actions()[action_start:]
                write_checkpoint(
                    checkpoint,
                    protocol_sha256=protocol_sha256,
                    target_key_sha256=target_key,
                    source_sha256=source_sha,
                    records=saved,
                    extra={"sample_actions": checkpoint_actions},
                )
            else:
                saved = payload.get("records")
                checkpoint_actions = payload.get("sample_actions")
                if not isinstance(saved, list) or not isinstance(
                    checkpoint_actions, list
                ):
                    raise TypeError(
                        f"targeted-241 checkpoint payload is invalid: {checkpoint}"
                    )
            rows.extend(saved)
            sample_actions.extend(dict(row) for row in checkpoint_actions)
            checkpoints.append(str(checkpoint.resolve()))

    if len(rows) != int(config["target_policy_records"]):
        raise AssertionError("targeted-241 output count mismatch")
    validate_121_to_241_order(
        rows, atol=float(config["nested_selection_order_atol"])
    )
    allowed_phases = set(config["sample_access"]["allowed_phases"])
    if any(
        not bool(row.get("called")) or row.get("phase") not in allowed_phases
        for row in sample_actions
    ):
        raise AssertionError("targeted-241 checkpoint contains a forbidden action")
    frame = pd.DataFrame(rows)
    summaries: list[dict[str, Any]] = []
    for task in ("campaign_a", "g3_capacity"):
        task_frame = frame[frame["target_task"] == task]
        fields = list(_task_group_fields(task))
        grouped = task_frame.groupby(fields, as_index=False).agg(
            mean_relative_change_121_to_241=(
                "relative_change_121_to_241", "mean"
            ),
            min_relative_change_121_to_241=(
                "relative_change_121_to_241", "min"
            ),
            max_relative_change_121_to_241=(
                "relative_change_121_to_241", "max"
            ),
            policy_records=("root_seed", "size"),
        )
        summaries.extend(grouped.to_dict("records"))
    threshold = float(
        config["mean_selection_objective_improvement_trigger_fraction"]
    )
    further = [
        row for row in summaries
        if float(row["mean_relative_change_121_to_241"]) > threshold
    ]
    status = (
        "FURTHER_REFINEMENT_REVIEW_REQUIRED"
        if further else "FROZEN_PRE_EVALUATION"
    )
    selected_path = output / "selected_policies.csv"
    precision_path = output / "selection_precision.csv"
    summary_path = output / "group_refinement_summary.csv"
    actions_path = output / "sample_action_manifest.csv"
    frozen_path = output / "selected_policies_pre_evaluation.json"
    validation_path = output / "validation.json"
    receipt_path = output / "execution_receipt.json"
    atomic_write_csv(selected_path, rows)
    atomic_write_csv(precision_path, rows)
    atomic_write_csv(summary_path, summaries)
    atomic_write_csv(actions_path, sample_actions)
    atomic_write_json(frozen_path, {
        "schema": "raap-affected-selected-policies-targeted241-v1",
        "status": status,
        "evaluation_started": False,
        "records": rows,
        "group_refinement_summary": summaries,
    })
    validation = {
        "schema": "raap-affected-selection-targeted241-validation-v1",
        "status": status,
        "evaluation_started": False,
        "target_policy_records": len(rows),
        "new_policy_selections": len(rows),
        "reused_target_policy_records": 0,
        "groups_checked": len(summaries),
        "groups_requiring_further_review": len(further),
        "nested_selection_order_records_checked": len(rows),
        "nested_selection_order_verified": True,
        "forbidden_actions_called": False,
        "sample_action_count": len(sample_actions),
        "protocol_sha256": protocol_sha256,
    }
    atomic_write_json(validation_path, validation)
    receipt = {
        **validation,
        "schema": "raap-affected-selection-targeted241-execution-v1",
        "checkpoint_files": checkpoints,
        "output_files": [
            str(path.resolve()) for path in (
                selected_path, precision_path, summary_path, actions_path,
                frozen_path, validation_path,
            )
        ],
        "sample_actions": sample_actions,
    }
    receipt["receipt_sha256"] = stable_json_hash(receipt)
    atomic_write_json(receipt_path, receipt)
    return validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the approved Campaign A and G3 targeted 241-point refinement."
    )
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    revision_root = args.revision_root.resolve()
    package_root = args.package_root.resolve()
    config = read_json(revision_root / CONFIG_RELATIVE)
    config = dict(config)
    config["package_root"] = str(package_root)
    manifest = build_target_manifest(revision_root, config)
    plan = {
        "status": "PLANNED_NOT_EXECUTED",
        "target_policy_records": len(manifest),
        "campaign_a_policy_records": sum(
            row["target_task"] == "campaign_a" for row in manifest
        ),
        "g3_policy_records": sum(
            row["target_task"] == "g3_capacity" for row in manifest
        ),
        "trigger_groups": 12,
    }
    if args.execute:
        plan = execute(revision_root, package_root, config)
    print(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
