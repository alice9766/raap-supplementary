from __future__ import annotations

from pathlib import Path
from typing import Any

from dataclasses import replace
import hashlib
import json
import numpy as np
import pandas as pd

from affected_selection_common import SampleAccessRecorder, sha256_file, stable_json_hash
from affected_selection_engine import (
    build_ranked_nested_data,
    copy_policy_class,
    dedupe_policies,
    evaluate_ranked_policy,
    outcome_means,
    require_parent_candidate, scalar_mapping_key,
    select_ranked_classes_spec,
    serialize_policy,
)
from affected_selection_outputs import (
    TaskExecutionReceipt, atomic_write_csv, atomic_write_json,
    checkpoint_payload_or_none, validate_nested_selection_order,
    write_checkpoint, write_task_support_files,
)
from affected_selection_sources import (
    c1_reuse_record,
    deserialize_omega_policy,
    ensure_package_imports,
    one_record,
    ranked_parent_coordinates,
    read_policy_records,
    require_pair_identity,
    standard_sample_pair,
)

TASK = "score_quality"


def target_records(config: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    del package_root
    roots = range(
        int(config["root_seed_start"]),
        int(config["root_seed_start"]) + int(config["root_seeds"]),
    )
    records = []
    for root in roots:
        records.append({
            "task": TASK,
            "root_seed": int(root),
            "rho": -0.4,
            "information_set": "score_proxy",
            "policy_class": "posted_price",
            "sigma_score": None,
            "selection_provenance": "reused_c1",
        })
        for sigma in config["sigma_score"]:
            for policy_class in ("RAAP", "rank_allowance", "reputation_uniform"):
                records.append({
                    "task": TASK,
                    "root_seed": int(root),
                    "rho": -0.4,
                    "sigma_score": float(sigma),
                    "information_set": "score_proxy",
                    "policy_class": policy_class,
                    "selection_provenance": (
                        "reused_c1" if float(sigma) == 0.0 else "new"
                    ),
                })
            for policy_class in ("RAAP", "rank_allowance"):
                records.append({
                    "task": TASK,
                    "root_seed": int(root),
                    "rho": -0.4,
                    "sigma_score": float(sigma),
                    "information_set": "incident_informed",
                    "policy_class": policy_class,
                    "selection_provenance": "new",
                })
    return records


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _normal_array(shape: tuple[int, ...], seed: int) -> np.ndarray:
    return np.random.default_rng(int(seed)).standard_normal(shape)


def _observed_sample(samples: Any, sigma: float, innovation: np.ndarray, cfg: Any) -> Any:
    if float(sigma) == 0.0:
        return samples
    reliability = np.asarray(samples.reliability, dtype=float)
    proxy = reliability * np.exp(float(sigma) * innovation - 0.5 * float(sigma) ** 2)
    return replace(samples, reliability=np.clip(proxy, cfg.reliability_floor, 1.0))


def _incident_outcomes(samples: Any, cfg: Any, gamma: float, seed: int) -> np.ndarray:
    from ecr_raap.environment import exposure_per_unit

    probability = exposure_per_unit(samples.reliability, cfg, gamma)
    return (np.random.default_rng(int(seed)).random(probability.shape) < probability).astype(float)


def _sorted_realized_exposure(observed: Any, outcomes: np.ndarray, weight: float) -> np.ndarray:
    scores = np.asarray(observed.reliability, dtype=float) ** float(weight) * np.asarray(
        observed.valuation, dtype=float
    )
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(np.asarray(outcomes, dtype=float), order, axis=1)


def _outcome_calibrated_table(prepared: Any, table: Any, sorted_outcomes: np.ndarray) -> Any:
    exposure = np.empty_like(table.exposure)
    for row, reserve in enumerate(table.reserve):
        admitted = prepared.sorted_scores >= float(reserve)
        exposure[row] = (sorted_outcomes * admitted).mean(axis=0)
    return replace(table, exposure=exposure)


def _evaluate_realized(
    prepared: Any, sorted_outcomes: np.ndarray, policy: Any,
    lam: float, omega: float, capacity: float,
) -> dict[str, np.ndarray]:
    from ecr_raap.mechanism import per_market_payment_coefficients

    if policy.no_trade:
        zero = np.zeros(prepared.markets)
        return {
            "revenue": zero.copy(), "exposure": zero.copy(),
            "objective": zero.copy(), "admission_count": zero.copy(),
            "realized_quota": zero.copy(), "exceedance": zero.copy(),
            "exceedance_indicator": zero.copy(),
        }
    admitted = prepared.sorted_scores >= float(policy.reserve)
    quota = np.asarray(policy.quota, dtype=float)
    revenue = per_market_payment_coefficients(prepared, policy.reserve) @ quota
    exposure = (sorted_outcomes * admitted) @ quota
    realized = admitted @ quota
    excess = np.maximum(realized - float(capacity), 0.0)
    return {
        "revenue": revenue, "exposure": exposure,
        "objective": revenue - float(lam) * exposure - float(omega) * excess,
        "admission_count": admitted.sum(axis=1).astype(float),
        "realized_quota": realized, "exceedance": excess,
        "exceedance_indicator": (realized > float(capacity)).astype(float),
    }


def _select_realized(
    candidates: list[Any], prepared: dict[float, Any],
    sorted_outcomes: dict[float, np.ndarray], lam: float, omega: float,
    capacity: float,
) -> tuple[Any, dict[str, np.ndarray]]:
    scored = []
    for policy in candidates:
        out = _evaluate_realized(
            prepared[float(policy.kappa)], sorted_outcomes[float(policy.kappa)],
            policy, lam, omega, capacity,
        )
        scored.append((policy, out, float(np.asarray(out["objective"]).mean())))
    best = max(item[2] for item in scored)
    eligible = [item for item in scored if item[2] >= best]
    eligible.sort(key=lambda item: (
        float(item[0].kappa), -float(np.asarray(item[1]["admission_count"]).mean()),
        int(item[0].quota_levels), float(item[0].reserve_quantile),
    ))
    return eligible[0][0], eligible[0][1]


def _mapped_parent_incident_inputs(
    prepared: dict[float, Any],
    sorted_outcomes: dict[float, np.ndarray],
    kappa: float,
) -> tuple[Any, np.ndarray]:
    prepared_key = scalar_mapping_key(prepared, kappa)
    outcomes_key = scalar_mapping_key(sorted_outcomes, kappa)
    return prepared[prepared_key], sorted_outcomes[outcomes_key]


def _source_policy(row: dict[str, Any], policy_class: str) -> tuple[Any, Any]:
    mapped = {
        "policy_class": policy_class, "kappa": row["kappa"],
        "reserve": row["reserve"], "reserve_quantile": row["reserve_quantile"],
        "quota": row["quota_vector"], "fit_objective": 0.0,
        "fit_revenue": 0.0, "fit_exposure": 0.0, "fit_capacity": 0.0,
        "quota_levels": row["positive_service_levels"],
        "positive_upgrades": row["positive_increments"], "no_trade": False,
        "fit_exceedance": 0.0, "fit_exceedance_probability": 0.0,
        "omega": row["omega"], "capacity_limit": row["capacity"],
    }
    return ranked_parent_coordinates(mapped, policy_class=policy_class), deserialize_omega_policy(mapped)


def _incident_select_spec(
    *, spec: int, nested: Any, tables: dict[float, Any],
    selection_incidents: dict[float, np.ndarray], parents: dict[str, Any],
    cfg: Any, lam: float, omega: float, access: SampleAccessRecorder,
    carryover_policies: dict[str, Any] | None = None,
) -> dict[str, tuple[Any, dict[str, Any], int, int]]:
    from ecr_raap.optimize_omega import candidates_for_table_omega, top_candidates_omega

    carryover_policies = carryover_policies or {}
    unknown_carryovers = set(carryover_policies).difference(parents)
    if unknown_carryovers:
        raise KeyError(f"unknown incident carryover policy classes: {unknown_carryovers}")
    result: dict[str, tuple[Any, dict[str, Any], int, int]] = {}
    for policy_class, active in (
        ("RAAP", nested.weight_sets[spec]), ("rank_allowance", (0.0,)),
    ):
        finalists: list[Any] = []
        raw_count = 0
        retained_count = 0
        parent_seen = False
        for weight in active:
            candidates = list(candidates_for_table_omega(
                tables[float(weight)], float(weight), lam, cfg, True,
                f"{policy_class}_outcome_calibrated", omega=omega,
            ))
            raw_count += len(candidates)
            retained = list(top_candidates_omega(candidates, 5))
            if np.isclose(weight, parents[policy_class].kappa, atol=1e-10, rtol=0.0):
                retained.append(require_parent_candidate(candidates, parents[policy_class]))
                parent_seen = True
            retained = dedupe_policies(retained)
            retained_count += len(retained)
            policy, _ = access.evaluate(
                "selection", _select_realized, retained,
                nested.selection_prepared, selection_incidents, lam, omega,
                cfg.capacity, label=f"incident-{policy_class}-{spec}-within-weight",
            )
            finalists.append(policy)
        if not parent_seen:
            raise AssertionError(f"incident parent absent for {policy_class}, spec={spec}")
        finalist_pool = dedupe_policies(finalists)
        selection_pool = dedupe_policies(
            finalist_pool
            + ([] if policy_class not in carryover_policies else [
                carryover_policies[policy_class]
            ])
        )
        retained_count += len(selection_pool) - len(finalist_pool)
        policy, outcomes = access.evaluate(
            "selection", _select_realized, selection_pool,
            nested.selection_prepared, selection_incidents, lam, omega,
            cfg.capacity, label=f"incident-{policy_class}-{spec}-global",
        )
        result[policy_class] = (
            copy_policy_class(policy, policy_class), outcomes, raw_count, retained_count
        )
    return result


def execute_selection(
    *, config: dict[str, Any], revision_root: Path, package_root: Path,
    access: SampleAccessRecorder, protocol_sha256: str, workers: int = 1,
) -> TaskExecutionReceipt:
    del workers
    ensure_package_imports(package_root)
    from ecr_raap.config import ModelConfig
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.sla_admission import MARGIN_ONLY

    cfg = ModelConfig(capacity=12.0)
    rho, lam, omega, gamma = -0.4, 6.0, 1.0, 2.0
    parents = read_policy_records(package_root / config["parent_policy_source"])
    roots = range(
        int(config["root_seed_start"]),
        int(config["root_seed_start"]) + int(config["root_seeds"]),
    )
    output = revision_root / "results" / "affected_selection_v1" / TASK
    source_sha = stable_json_hash({
        "parent_policy_source": sha256_file(package_root / config["parent_policy_source"]),
        "c1_source": sha256_file(revision_root / config["reuse"]["source"]),
        "config": config,
    })
    rows: list[dict[str, Any]] = []
    artifact_hashes: list[dict[str, Any]] = []
    checkpoints: list[str] = []
    for root_seed in roots:
        target_key = stable_json_hash({"root_seed": int(root_seed)})
        checkpoint = output / "runs" / f"root_{int(root_seed)}.json"
        saved = checkpoint_payload_or_none(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
        )
        if saved is not None:
            rows.extend(saved["records"])
            artifact_hashes.extend(saved.get("artifact_hashes", []))
            checkpoints.append(str(checkpoint))
            continue
        group_start = len(rows)
        artifact_start = len(artifact_hashes)
        pair = standard_sample_pair(
            access=access, root_seed=int(root_seed), cfg=cfg, rho=rho,
            fit_markets=800, selection_markets=1800,
            label_prefix=f"{TASK}:{root_seed}:latent",
        )
        latent_c1 = c1_reuse_record(
            revision_root, root_seed=int(root_seed), rho=rho, mechanism="RAAP"
        )
        require_pair_identity(pair, latent_c1)
        posted = c1_reuse_record(
            revision_root, root_seed=int(root_seed), rho=rho, mechanism="posted_price"
        )
        require_pair_identity(pair, posted)
        rows.append({
            "task": TASK, "root_seed": int(root_seed), "rho": rho,
            "information_set": "score_proxy", "sigma_score": None,
            "policy_class": "posted_price", **posted,
        })
        zfit_seed = int(deterministic_seed(int(root_seed), "score-noise-fit"))
        zselection_seed = int(deterministic_seed(int(root_seed), "score-noise-holdout"))
        zfit = access.generate(
            "fit", _normal_array, pair.fit.reliability.shape, zfit_seed,
            label="score-noise-fit",
        )
        zselection = access.generate(
            "selection", _normal_array, pair.selection.reliability.shape,
            zselection_seed, label="score-noise-holdout",
        )
        incident_fit_seed = int(deterministic_seed(int(root_seed), "incident-fit"))
        incident_selection_seed = int(deterministic_seed(int(root_seed), "incident-holdout"))
        incidents_fit = access.generate(
            "fit", _incident_outcomes, pair.fit, cfg, gamma, incident_fit_seed,
            label="incident-fit",
        )
        incidents_selection = access.generate(
            "selection", _incident_outcomes, pair.selection, cfg, gamma,
            incident_selection_seed, label="incident-holdout",
        )
        artifact_hashes.extend([
            {"root_seed": int(root_seed), "artifact": "score-noise-fit", "sha256": _array_hash(zfit)},
            {"root_seed": int(root_seed), "artifact": "score-noise-holdout", "sha256": _array_hash(zselection)},
            {"root_seed": int(root_seed), "artifact": "incident-fit", "sha256": _array_hash(incidents_fit)},
            {"root_seed": int(root_seed), "artifact": "incident-holdout", "sha256": _array_hash(incidents_selection)},
        ])
        for sigma in config["sigma_score"]:
            sigma = float(sigma)
            if sigma == 0.0:
                for mechanism in ("RAAP", "rank_allowance", "reputation_uniform"):
                    reused = c1_reuse_record(
                        revision_root, root_seed=int(root_seed), rho=rho,
                        mechanism=mechanism,
                    )
                    require_pair_identity(pair, reused)
                    rows.append({
                        "task": TASK, "root_seed": int(root_seed), "rho": rho,
                        "sigma_score": sigma, "information_set": "score_proxy",
                        "policy_class": mechanism, **reused,
                    })
            observed_fit = _observed_sample(pair.fit, sigma, zfit, cfg)
            observed_selection = _observed_sample(pair.selection, sigma, zselection, cfg)
            nested = build_ranked_nested_data(
                fit=observed_fit, selection=observed_selection, cfg=cfg,
                gamma=gamma, sla=MARGIN_ONLY, threshold_method="iid_binomial",
                eps_design=MARGIN_ONLY.eps_design, upper_quantile=0.995,
            )
            if sigma > 0.0:
                proxy_parents: dict[str, Any] = {}
                proxy_objects: dict[str, Any] = {}
                proxy_sources: dict[str, dict[str, Any]] = {}
                for mechanism in ("RAAP", "rank_allowance", "reputation_uniform"):
                    source = one_record(parents, {
                        "root_seed": int(root_seed), "sigma_score": sigma,
                        "information_set": "score_proxy", "mechanism": mechanism,
                    })
                    proxy_sources[mechanism] = source
                    proxy_parents[mechanism], proxy_objects[mechanism] = _source_policy(source, mechanism)
                selected_61 = select_ranked_classes_spec(
                    spec=61, kappas=nested.weight_sets[61],
                    tables=nested.tables[61],
                    selection_prepared=nested.selection_prepared, cfg=cfg,
                    liability_price=lam, omega=omega, top_per_weight=5,
                    parents=proxy_parents, access=access,
                )
                selected_121 = select_ranked_classes_spec(
                    spec=121, kappas=nested.weight_sets[121],
                    tables=nested.tables[121],
                    selection_prepared=nested.selection_prepared, cfg=cfg,
                    liability_price=lam, omega=omega, top_per_weight=5,
                    parents=proxy_parents, access=access,
                    carryover_policies={
                        mechanism: selected_61[mechanism].policy
                        for mechanism in proxy_parents
                    },
                )
                selected = {61: selected_61, 121: selected_121}
                for mechanism in ("RAAP", "rank_allowance", "reputation_uniform"):
                    parent_out = evaluate_ranked_policy(
                        access, "selection", nested.selection_prepared,
                        proxy_objects[mechanism], lam, omega, cfg,
                    )
                    final = selected[121][mechanism].policy
                    fit_out = evaluate_ranked_policy(
                        access, "fit", nested.fit_prepared, final, lam, omega, cfg,
                    )
                    parent_j = outcome_means(parent_out)["J"]
                    j61 = outcome_means(selected[61][mechanism].selection_outcomes)["J"]
                    j121 = outcome_means(selected[121][mechanism].selection_outcomes)["J"]
                    rows.append({
                        "task": TASK, "root_seed": int(root_seed), "rho": rho,
                        "sigma_score": sigma, "information_set": "score_proxy",
                        "policy_class": mechanism, "selection_provenance": "new",
                        "fit_seed": pair.fit_seed, "selection_seed": pair.selection_seed,
                        "fit_hash": pair.fit_hash, "selection_hash": pair.selection_hash,
                        "score_fit_hash": _array_hash(observed_fit.reliability),
                        "score_selection_hash": _array_hash(observed_selection.reliability),
                        "source_policy_hash": stable_json_hash({
                            "kappa": proxy_sources[mechanism]["kappa"],
                            "reserve": proxy_sources[mechanism]["reserve"],
                            "quota": proxy_sources[mechanism]["quota_vector"],
                        }),
                        "parent_31_selection_J": parent_j,
                        "selected_61_selection_J": j61,
                        "selected_121_selection_J": j121,
                        "relative_change_31_to_121": (j121-parent_j)/max(abs(parent_j), 1e-12),
                        "relative_change_61_to_121": (j121-j61)/max(abs(j61), 1e-12),
                        "continue_threshold_fraction": 0.001,
                        "continue_refinement_record": (j121-j61)/max(abs(j61), 1e-12) > 0.001,
                        "policy_61": serialize_policy(selected[61][mechanism].policy),
                        "policy_121": serialize_policy(final), "fit_121": outcome_means(fit_out),
                        "selection_61": outcome_means(selected[61][mechanism].selection_outcomes),
                        "selection_121": outcome_means(selected[121][mechanism].selection_outcomes),
                        "parent_candidate_retained_61": True,
                        "parent_candidate_retained_121": True,
                        "candidate_origin_121": nested.grids[121][final.kappa].origin_for(final.reserve),
                    })
            fit_incidents = {
                weight: _sorted_realized_exposure(observed_fit, incidents_fit, weight)
                for weight in nested.weight_sets[121]
            }
            selection_incidents = {
                weight: _sorted_realized_exposure(observed_selection, incidents_selection, weight)
                for weight in nested.weight_sets[121]
            }
            incident_tables = {
                spec: {
                    weight: _outcome_calibrated_table(
                        nested.fit_prepared[weight], nested.tables[spec][weight],
                        fit_incidents[weight],
                    ) for weight in nested.weight_sets[spec]
                } for spec in (61, 121)
            }
            incident_parents: dict[str, Any] = {}
            incident_objects: dict[str, Any] = {}
            incident_sources: dict[str, dict[str, Any]] = {}
            for mechanism in ("RAAP", "rank_allowance"):
                source = one_record(parents, {
                    "root_seed": int(root_seed), "sigma_score": sigma,
                    "information_set": "incident_informed", "mechanism": mechanism,
                })
                incident_sources[mechanism] = source
                incident_parents[mechanism], incident_objects[mechanism] = _source_policy(source, mechanism)
            incident_selected_61 = _incident_select_spec(
                spec=61, nested=nested, tables=incident_tables[61],
                selection_incidents=selection_incidents,
                parents=incident_parents, cfg=cfg, lam=lam, omega=omega,
                access=access,
            )
            incident_selected_121 = _incident_select_spec(
                spec=121, nested=nested, tables=incident_tables[121],
                selection_incidents=selection_incidents,
                parents=incident_parents, cfg=cfg, lam=lam, omega=omega,
                access=access,
                carryover_policies={
                    mechanism: incident_selected_61[mechanism][0]
                    for mechanism in incident_parents
                },
            )
            incident_selected = {
                61: incident_selected_61,
                121: incident_selected_121,
            }
            for mechanism in ("RAAP", "rank_allowance"):
                parent_prepared, parent_incidents = _mapped_parent_incident_inputs(
                    nested.selection_prepared,
                    selection_incidents,
                    incident_objects[mechanism].kappa,
                )
                parent_out = access.evaluate(
                    "selection", _evaluate_realized,
                    parent_prepared, parent_incidents,
                    incident_objects[mechanism], lam, omega, cfg.capacity,
                    label="incident-parent-selection",
                )
                final = incident_selected[121][mechanism][0]
                fit_out = access.evaluate(
                    "fit", _evaluate_realized, nested.fit_prepared[final.kappa],
                    fit_incidents[final.kappa], final, lam, omega, cfg.capacity,
                    label="incident-final-fit",
                )
                parent_j = outcome_means(parent_out)["J"]
                j61 = outcome_means(incident_selected[61][mechanism][1])["J"]
                j121 = outcome_means(incident_selected[121][mechanism][1])["J"]
                rows.append({
                    "task": TASK, "root_seed": int(root_seed), "rho": rho,
                    "sigma_score": sigma, "information_set": "incident_informed",
                    "policy_class": mechanism, "selection_provenance": "new",
                    "fit_seed": pair.fit_seed, "selection_seed": pair.selection_seed,
                    "fit_hash": pair.fit_hash, "selection_hash": pair.selection_hash,
                    "incident_fit_hash": _array_hash(incidents_fit),
                    "incident_selection_hash": _array_hash(incidents_selection),
                    "source_policy_hash": stable_json_hash({
                        "kappa": incident_sources[mechanism]["kappa"],
                        "reserve": incident_sources[mechanism]["reserve"],
                        "quota": incident_sources[mechanism]["quota_vector"],
                    }),
                    "parent_31_selection_J": parent_j,
                    "selected_61_selection_J": j61, "selected_121_selection_J": j121,
                    "relative_change_31_to_121": (j121-parent_j)/max(abs(parent_j), 1e-12),
                    "relative_change_61_to_121": (j121-j61)/max(abs(j61), 1e-12),
                    "continue_threshold_fraction": 0.001,
                    "continue_refinement_record": (j121-j61)/max(abs(j61), 1e-12) > 0.001,
                    "policy_61": serialize_policy(incident_selected[61][mechanism][0]),
                    "policy_121": serialize_policy(final), "fit_121": outcome_means(fit_out),
                    "selection_61": outcome_means(incident_selected[61][mechanism][1]),
                    "selection_121": outcome_means(incident_selected[121][mechanism][1]),
                    "parent_candidate_retained_61": True,
                    "parent_candidate_retained_121": True,
                    "candidate_origin_121": nested.grids[121][final.kappa].origin_for(final.reserve),
                })
        write_checkpoint(
            checkpoint, protocol_sha256=protocol_sha256,
            target_key_sha256=target_key, source_sha256=source_sha,
            records=rows[group_start:],
            extra={"artifact_hashes": artifact_hashes[artifact_start:]},
        )
        checkpoints.append(str(checkpoint))
    if len(rows) != int(config["unique_target_policy_records"]):
        raise AssertionError("score-quality target-policy count mismatch")
    new_count = sum(row["selection_provenance"] == "new" for row in rows)
    frame = pd.DataFrame([row for row in rows if row["selection_provenance"] == "new"])
    review = bool(frame.groupby(["sigma_score", "information_set", "policy_class"])[
        "relative_change_61_to_121"
    ].mean().gt(0.001).any())
    status = "REFINEMENT_REVIEW_REQUIRED" if review else "FROZEN_PRE_EVALUATION"
    validate_nested_selection_order(rows, task=TASK)
    selected_path = output / "selected_policies.csv"
    precision_path = output / "selection_precision.csv"
    frozen_path = output / "selected_policies_pre_evaluation.json"
    actions_path = output / "sample_action_manifest.csv"
    artifact_path = output / "selection_artifact_hashes.csv"
    atomic_write_csv(selected_path, rows)
    atomic_write_csv(precision_path, rows)
    atomic_write_csv(actions_path, access.called_actions())
    atomic_write_csv(artifact_path, artifact_hashes)
    atomic_write_json(frozen_path, {
        "schema": "raap-affected-selected-policies-v1", "task": TASK,
        "status": status, "evaluation_started": False, "records": rows,
    })
    support = write_task_support_files(
        output, task=TASK, rows=rows, access_actions=access.called_actions(),
        status=status, expected_target=int(config["unique_target_policy_records"]),
        expected_new=int(config["new_policy_selections"]),
        expected_reused=int(config["reused_target_policy_records"]),
    )
    return TaskExecutionReceipt(
        task=TASK, status=status, target_policy_records=len(rows),
        new_policy_selections=new_count, reused_target_policy_records=len(rows)-new_count,
        checkpoint_files=checkpoints,
        output_files=[str(selected_path), str(precision_path), str(frozen_path), str(actions_path), str(artifact_path), *support],
        sample_actions=access.called_actions(), refinement_review_required=review,
    )
