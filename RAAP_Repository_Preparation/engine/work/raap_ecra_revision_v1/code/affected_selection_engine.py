from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from affected_selection_common import SampleAccessRecorder, stable_json_hash


@dataclass(frozen=True)
class ParentPolicyCoordinates:
    policy_class: str
    quota: np.ndarray
    kappa: float | None = None
    reserve: float | None = None
    posted_price: float | None = None
    source_policy_hash: str | None = None


@dataclass(frozen=True)
class SelectedSpec:
    spec: int
    policy: Any
    selection_outcomes: dict[str, Any]
    raw_candidate_count: int
    retained_candidate_count: int
    parent_candidate_retained: bool


@dataclass(frozen=True)
class RankedNestedData:
    weight_sets: dict[int, tuple[float, ...]]
    fit_prepared: dict[float, Any]
    selection_prepared: dict[float, Any]
    tables: dict[int, dict[float, Any]]
    grids: dict[int, dict[float, Any]]


def _same_number(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if np.isinf(float(left)) or np.isinf(float(right)):
        return float(left) == float(right)
    return bool(np.isclose(float(left), float(right), atol=1e-10, rtol=0.0))


def scalar_mapping_key(mapping: Mapping[float, Any], value: float) -> float:
    target = float(value)
    if target in mapping:
        return target
    matches = [
        float(key) for key in mapping
        if _same_number(float(key), target)
    ]
    if len(matches) != 1:
        raise KeyError(
            f"expected one scalar key matching {target:.17g}; found {len(matches)}"
        )
    return matches[0]


def policy_matches_parent(policy: Any, parent: ParentPolicyCoordinates) -> bool:
    if parent.posted_price is not None:
        price = getattr(policy, "price", None)
        quota = np.asarray([getattr(policy, "quota", np.nan)], dtype=float)
        return _same_number(price, parent.posted_price) and bool(
            np.allclose(quota, parent.quota, atol=1e-10, rtol=0.0)
        )
    return (
        _same_number(getattr(policy, "kappa", None), parent.kappa)
        and _same_number(getattr(policy, "reserve", None), parent.reserve)
        and np.allclose(
            np.asarray(getattr(policy, "quota"), dtype=float),
            np.asarray(parent.quota, dtype=float),
            atol=1e-10,
            rtol=0.0,
        )
    )


def require_parent_candidate(
    candidates: Sequence[Any], parent: ParentPolicyCoordinates
) -> Any:
    matches = [
        policy for policy in dedupe_policies(candidates)
        if policy_matches_parent(policy, parent)
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected one generated parent candidate for {parent.policy_class}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _policy_key(policy: Any) -> tuple[Any, ...]:
    quota = tuple(float(round(x, 12)) for x in np.asarray(policy.quota, dtype=float).ravel())
    return (
        type(policy).__name__,
        float(round(float(getattr(policy, "kappa", 0.0)), 12)),
        float(round(float(getattr(policy, "reserve", getattr(policy, "price", np.inf))), 12)),
        quota,
    )


def dedupe_policies(policies: Sequence[Any]) -> list[Any]:
    store: dict[tuple[Any, ...], Any] = {}
    for policy in policies:
        store.setdefault(_policy_key(policy), policy)
    return list(store.values())


def _subset_table(table: Any, full_values: np.ndarray, subset_values: np.ndarray) -> Any:
    from dataclasses import replace as dataclass_replace

    indices: list[int] = []
    for value in np.asarray(subset_values, dtype=float):
        exact = np.flatnonzero(np.asarray(full_values) == value)
        if exact.size != 1:
            close = np.flatnonzero(np.isclose(
                np.asarray(full_values), value, atol=0.0, rtol=1e-14
            ))
            if close.size != 1:
                raise AssertionError(f"nested threshold row not found: {value}")
            exact = close
        indices.append(int(exact[0]))
    take = np.asarray(indices, dtype=int)
    return dataclass_replace(
        table,
        reserve=np.asarray(table.reserve)[take],
        reserve_quantile=np.asarray(table.reserve_quantile)[take],
        revenue=np.asarray(table.revenue)[take],
        exposure=np.asarray(table.exposure)[take],
        admission=np.asarray(table.admission)[take],
        admission_rate=np.asarray(table.admission_rate)[take],
        admitted_counts=np.asarray(table.admitted_counts)[take],
        alpha_hat=np.asarray(table.alpha_hat)[take],
        k_eps=np.asarray(table.k_eps)[take],
    )


def build_ranked_nested_data(
    *,
    fit: Any,
    selection: Any,
    cfg: Any,
    gamma: float,
    sla: Any,
    threshold_method: str,
    eps_design: float,
    upper_quantile: float = 0.995,
) -> RankedNestedData:
    from affected_search_refinement import nested_threshold_grids, nested_weight_sets
    from ecr_raap.mechanism import prepare_markets
    from search_grid_refinement import estimate_coefficients_on_grid

    weights = nested_weight_sets(0.0, 1.0)
    all_weights = weights[121]
    fit_prepared = {
        weight: prepare_markets(fit, cfg, weight, float(gamma))
        for weight in all_weights
    }
    selection_prepared = {
        weight: prepare_markets(selection, cfg, weight, float(gamma))
        for weight in all_weights
    }
    tables: dict[int, dict[float, Any]] = {61: {}, 121: {}}
    grids: dict[int, dict[float, Any]] = {61: {}, 121: {}}
    for weight in all_weights:
        nested = nested_threshold_grids(
            np.asarray(fit_prepared[weight].sorted_scores),
            n_buyers=int(cfg.n_buyers),
            eps_design=float(eps_design),
            method=str(threshold_method),
            sla=sla,
            upper_quantile=float(upper_quantile),
        )
        full_grid = nested.grid121
        full_table = estimate_coefficients_on_grid(
            fit_prepared[weight], full_grid, sla=sla
        )
        tables[121][weight] = full_table
        grids[121][weight] = full_grid
        if weight in weights[61]:
            tables[61][weight] = _subset_table(
                full_table, full_grid.values, nested.grid61.values
            )
            grids[61][weight] = nested.grid61
    return RankedNestedData(
        weight_sets=weights,
        fit_prepared=fit_prepared,
        selection_prepared=selection_prepared,
        tables=tables,
        grids=grids,
    )


def copy_policy_class(policy: Any, policy_class: str) -> Any:
    if not hasattr(policy, "policy_class"):
        return policy
    return replace(policy, policy_class=str(policy_class))


def outcome_means(outcomes: Mapping[str, Any]) -> dict[str, float]:
    fields = {
        "J": "objective",
        "R": "revenue",
        "L": "exposure",
        "O": "exceedance",
        "admission": "admission_count",
        "commitment": "realized_quota",
    }
    result: dict[str, float] = {}
    for target, source in fields.items():
        if source in outcomes:
            result[target] = float(np.asarray(outcomes[source], dtype=float).mean())
    return result


def serialize_policy(policy: Any) -> dict[str, Any]:
    if hasattr(policy, "price"):
        value = {
            "policy_kind": "posted",
            "policy_class": "posted_price",
            "posted_price": float(policy.price),
            "posted_price_quantile": float(policy.price_quantile),
            "quota": [float(policy.quota)],
            "posted_k_epsilon": int(policy.k_eps_fit),
            "fit_objective": float(policy.fit_objective),
            "fit_revenue": float(policy.fit_revenue),
            "fit_exposure": float(policy.fit_exposure),
            "no_trade": bool(policy.no_trade),
        }
    elif hasattr(policy, "eta"):
        value = {
            "policy_kind": "exposure_subtracted",
            "policy_class": str(policy.policy_class),
            "eta": float(policy.eta),
            "theta": float(policy.theta),
            "reserve": float(policy.reserve),
            "reserve_quantile": float(policy.reserve_quantile),
            "quota": np.asarray(policy.quota, dtype=float).tolist(),
            "quota_sum": float(np.asarray(policy.quota, dtype=float).sum()),
            "quota_levels": int(policy.quota_levels),
            "positive_upgrades": int(policy.positive_upgrades),
            "fit_objective": float(policy.fit_objective),
            "fit_revenue": float(policy.fit_revenue),
            "fit_exposure": float(policy.fit_exposure),
            "fit_capacity": float(policy.fit_capacity),
            "fit_exceedance": float(getattr(policy, "fit_exceedance", 0.0)),
            "fit_exceedance_probability": float(
                getattr(policy, "fit_exceedance_probability", 0.0)
            ),
            "omega": float(getattr(policy, "omega", 0.0)),
            "capacity_limit": float(getattr(policy, "capacity_limit", np.nan)),
            "no_trade": bool(policy.no_trade),
        }
    else:
        value = {
            "policy_kind": "ranked",
            "policy_class": str(policy.policy_class),
            "kappa": float(policy.kappa),
            "reserve": float(policy.reserve),
            "reserve_quantile": float(policy.reserve_quantile),
            "quota": np.asarray(policy.quota, dtype=float).tolist(),
            "quota_sum": float(np.asarray(policy.quota, dtype=float).sum()),
            "quota_levels": int(policy.quota_levels),
            "positive_upgrades": int(policy.positive_upgrades),
            "fit_objective": float(policy.fit_objective),
            "fit_revenue": float(policy.fit_revenue),
            "fit_exposure": float(policy.fit_exposure),
            "fit_capacity": float(policy.fit_capacity),
            "fit_exceedance": float(getattr(policy, "fit_exceedance", 0.0)),
            "fit_exceedance_probability": float(
                getattr(policy, "fit_exceedance_probability", 0.0)
            ),
            "omega": float(getattr(policy, "omega", 0.0)),
            "capacity_limit": float(getattr(policy, "capacity_limit", np.nan)),
            "no_trade": bool(policy.no_trade),
        }
    value["policy_hash"] = stable_json_hash(value)
    return value


def evaluate_ranked_policy(
    access: SampleAccessRecorder,
    phase: str,
    prepared: Mapping[float, Any],
    policy: Any,
    liability_price: float,
    omega: float,
    cfg: Any,
) -> dict[str, Any]:
    from ecr_raap.optimize_omega import evaluate_policy_omega

    return access.evaluate(
        phase,
        evaluate_policy_omega,
        prepared[scalar_mapping_key(prepared, float(policy.kappa))],
        policy,
        float(liability_price),
        omega=float(omega),
        cfg=cfg,
        label=f"ranked-policy:{phase}",
    )


def select_single_ranked_spec(
    *,
    spec: int,
    kappas: Sequence[float],
    tables: Mapping[float, Any],
    selection_prepared: Mapping[float, Any],
    cfg: Any,
    liability_price: float,
    omega: float,
    top_per_weight: int,
    parent: ParentPolicyCoordinates,
    access: SampleAccessRecorder,
    candidate_builder: Callable[[Any, float], list[Any]],
    output_policy_class: str,
    carryover_policy: Any | None = None,
) -> SelectedSpec:
    from ecr_raap.optimize_omega import select_on_holdout_omega, top_candidates_omega

    finalists: list[Any] = []
    raw_count = 0
    retained_count = 0
    parent_found = False
    for weight in kappas:
        candidates = list(candidate_builder(tables[float(weight)], float(weight)))
        raw_count += len(candidates)
        retained = list(top_candidates_omega(candidates, int(top_per_weight)))
        if _same_number(float(weight), parent.kappa):
            parent_candidate = require_parent_candidate(candidates, parent)
            retained.append(parent_candidate)
            parent_found = True
        retained = dedupe_policies(retained)
        retained_count += len(retained)
        selected, _ = access.evaluate(
            "selection",
            select_on_holdout_omega,
            retained,
            selection_prepared,
            float(liability_price),
            omega=float(omega),
            cfg=cfg,
            tolerance_fraction=0.0,
            label=f"select-{output_policy_class}-{spec}-within-weight",
        )
        finalists.append(selected)
    if not parent_found:
        raise AssertionError(f"parent weight is absent from {spec}-point grid")
    finalist_pool = dedupe_policies(finalists)
    selection_pool = dedupe_policies(
        finalist_pool + ([] if carryover_policy is None else [carryover_policy])
    )
    retained_count += len(selection_pool) - len(finalist_pool)
    selected, outcomes = access.evaluate(
        "selection",
        select_on_holdout_omega,
        selection_pool,
        selection_prepared,
        float(liability_price),
        omega=float(omega),
        cfg=cfg,
        tolerance_fraction=0.0,
        label=f"select-{output_policy_class}-{spec}-global",
    )
    return SelectedSpec(
        spec=int(spec),
        policy=copy_policy_class(selected, output_policy_class),
        selection_outcomes=outcomes,
        raw_candidate_count=raw_count,
        retained_candidate_count=retained_count,
        parent_candidate_retained=True,
    )


def select_ranked_classes_spec(
    *,
    spec: int,
    kappas: Sequence[float],
    tables: Mapping[float, Any],
    selection_prepared: Mapping[float, Any],
    cfg: Any,
    liability_price: float,
    omega: float,
    top_per_weight: int,
    parents: Mapping[str, ParentPolicyCoordinates],
    access: SampleAccessRecorder,
    carryover_policies: Mapping[str, Any] | None = None,
) -> dict[str, SelectedSpec]:
    from ecr_raap.optimize_omega import (
        candidates_for_table_omega,
        select_on_holdout_omega,
        top_candidates_omega,
    )

    carryover_policies = carryover_policies or {}
    unknown_carryovers = set(carryover_policies).difference(parents)
    if unknown_carryovers:
        raise KeyError(f"unknown carryover policy classes: {unknown_carryovers}")
    per_class: dict[str, list[Any]] = {
        "RAAP": [],
        "reputation_uniform": [],
    }
    raw = {"RAAP": 0, "rank_allowance": 0, "reputation_uniform": 0}
    retained_counts = dict(raw)
    rank_result: SelectedSpec | None = None
    parent_seen = {name: False for name in parents}
    for weight in kappas:
        tiered = list(candidates_for_table_omega(
            tables[float(weight)], float(weight), float(liability_price), cfg,
            True, "RAAP", omega=float(omega),
        ))
        uniform = list(candidates_for_table_omega(
            tables[float(weight)], float(weight), float(liability_price), cfg,
            False, "reputation_uniform", omega=float(omega),
        ))
        raw["RAAP"] += len(tiered) + len(uniform)
        raw["reputation_uniform"] += len(uniform)
        tiered_top = list(top_candidates_omega(tiered, int(top_per_weight)))
        uniform_top = list(top_candidates_omega(uniform, int(top_per_weight)))

        if _same_number(float(weight), parents["RAAP"].kappa):
            tiered_and_uniform = tiered + uniform
            tiered_top.append(require_parent_candidate(tiered_and_uniform, parents["RAAP"]))
            parent_seen["RAAP"] = True
        if _same_number(float(weight), parents["reputation_uniform"].kappa):
            uniform_top.append(require_parent_candidate(
                uniform, parents["reputation_uniform"]
            ))
            parent_seen["reputation_uniform"] = True

        raap_pool = dedupe_policies(tiered_top + uniform_top)
        uniform_pool = dedupe_policies(uniform_top)
        retained_counts["RAAP"] += len(raap_pool)
        retained_counts["reputation_uniform"] += len(uniform_pool)
        raap_weight, _ = access.evaluate(
            "selection", select_on_holdout_omega, raap_pool,
            selection_prepared, float(liability_price), omega=float(omega),
            cfg=cfg, tolerance_fraction=0.0,
            label=f"select-RAAP-{spec}-within-weight",
        )
        uniform_weight, _ = access.evaluate(
            "selection", select_on_holdout_omega, uniform_pool,
            selection_prepared, float(liability_price), omega=float(omega),
            cfg=cfg, tolerance_fraction=0.0,
            label=f"select-reputation-uniform-{spec}-within-weight",
        )
        per_class["RAAP"].append(raap_weight)
        per_class["reputation_uniform"].append(uniform_weight)

        if np.isclose(float(weight), 0.0, atol=1e-12, rtol=0.0):
            raw["rank_allowance"] = len(tiered)
            rank_top = list(top_candidates_omega(tiered, int(top_per_weight)))
            rank_top.append(require_parent_candidate(tiered, parents["rank_allowance"]))
            if "rank_allowance" in carryover_policies:
                rank_top.append(carryover_policies["rank_allowance"])
            rank_top = dedupe_policies(rank_top)
            parent_seen["rank_allowance"] = True
            retained_counts["rank_allowance"] = len(rank_top)
            rank_policy, rank_outcomes = access.evaluate(
                "selection", select_on_holdout_omega, rank_top,
                selection_prepared, float(liability_price), omega=float(omega),
                cfg=cfg, tolerance_fraction=0.0,
                label=f"select-rank-allowance-{spec}",
            )
            rank_result = SelectedSpec(
                spec=int(spec),
                policy=copy_policy_class(rank_policy, "rank_allowance"),
                selection_outcomes=rank_outcomes,
                raw_candidate_count=raw["rank_allowance"],
                retained_candidate_count=retained_counts["rank_allowance"],
                parent_candidate_retained=True,
            )

    if not all(parent_seen.values()) or rank_result is None:
        raise AssertionError(f"not every ranked parent was retained: {parent_seen}")
    result: dict[str, SelectedSpec] = {"rank_allowance": rank_result}
    for name in ("RAAP", "reputation_uniform"):
        finalist_pool = dedupe_policies(per_class[name])
        selection_pool = dedupe_policies(
            finalist_pool
            + ([] if name not in carryover_policies else [carryover_policies[name]])
        )
        retained_counts[name] += len(selection_pool) - len(finalist_pool)
        policy, outcomes = access.evaluate(
            "selection", select_on_holdout_omega,
            selection_pool, selection_prepared,
            float(liability_price), omega=float(omega), cfg=cfg,
            tolerance_fraction=0.0, label=f"select-{name}-{spec}-global",
        )
        result[name] = SelectedSpec(
            spec=int(spec),
            policy=copy_policy_class(policy, name),
            selection_outcomes=outcomes,
            raw_candidate_count=raw[name],
            retained_candidate_count=retained_counts[name],
            parent_candidate_retained=True,
        )
    return result


def select_posted_spec(
    *,
    spec: int,
    fit: Any,
    selection: Any,
    grid: Any,
    cfg: Any,
    gamma: float,
    liability_price: float,
    omega: float,
    sla: Any,
    parent: ParentPolicyCoordinates,
    access: SampleAccessRecorder,
    carryover_policy: Any | None = None,
) -> SelectedSpec:
    from ecr_raap.baselines_omega import (
        fit_fixed_plan_candidates_omega_grid,
        select_fixed_plan_on_holdout_omega,
    )
    from search_grid_refinement import fixed_plan_grid_from_refined

    fixed_grid = fixed_plan_grid_from_refined(grid)
    candidates_by_omega, _, _ = fit_fixed_plan_candidates_omega_grid(
        fit, cfg, float(gamma), float(liability_price), sla, (float(omega),), fixed_grid
    )
    candidates = list(candidates_by_omega[float(omega)])
    parent_candidate = require_parent_candidate(candidates, parent)
    pool = dedupe_policies(
        candidates + [parent_candidate]
        + ([] if carryover_policy is None else [carryover_policy])
    )
    selected, outcomes = access.evaluate(
        "selection", select_fixed_plan_on_holdout_omega,
        pool, selection, cfg, float(gamma), float(liability_price), float(omega),
        label=f"select-posted-{spec}",
    )
    return SelectedSpec(
        spec=int(spec),
        policy=selected,
        selection_outcomes=outcomes,
        raw_candidate_count=len(candidates),
        retained_candidate_count=len(pool),
        parent_candidate_retained=True,
    )


def run_four_class_nested(
    *,
    pair: Any,
    cfg: Any,
    gamma: float,
    liability_price: float,
    omega: float,
    sla: Any,
    threshold_method: str,
    parents: Mapping[str, ParentPolicyCoordinates],
    parent_objects: Mapping[str, Any],
    access: SampleAccessRecorder,
    top_per_weight: int = 5,
    upper_quantile: float = 0.995,
    ranked_nested: RankedNestedData | None = None,
    posted_grids: Any | None = None,
) -> dict[str, dict[str, Any]]:
    from affected_search_refinement import nested_threshold_grids
    from ecr_raap.baselines_omega import evaluate_fixed_plan_omega

    nested = ranked_nested or build_ranked_nested_data(
        fit=pair.fit, selection=pair.selection, cfg=cfg, gamma=float(gamma),
        sla=sla, threshold_method=threshold_method,
        eps_design=float(sla.eps_design), upper_quantile=float(upper_quantile),
    )
    ranked_parents = {name: parents[name] for name in (
        "RAAP", "rank_allowance", "reputation_uniform"
    )}
    ranked_61 = select_ranked_classes_spec(
        spec=61,
        kappas=nested.weight_sets[61],
        tables=nested.tables[61],
        selection_prepared=nested.selection_prepared,
        cfg=cfg,
        liability_price=float(liability_price),
        omega=float(omega),
        top_per_weight=int(top_per_weight),
        parents=ranked_parents,
        access=access,
    )
    ranked_121 = select_ranked_classes_spec(
        spec=121,
        kappas=nested.weight_sets[121],
        tables=nested.tables[121],
        selection_prepared=nested.selection_prepared,
        cfg=cfg,
        liability_price=float(liability_price),
        omega=float(omega),
        top_per_weight=int(top_per_weight),
        parents=ranked_parents,
        access=access,
        carryover_policies={
            name: ranked_61[name].policy for name in ranked_parents
        },
    )
    ranked_by_spec = {61: ranked_61, 121: ranked_121}
    posted_grids = posted_grids or nested_threshold_grids(
        np.asarray(pair.fit.valuation, dtype=float), n_buyers=int(cfg.n_buyers),
        eps_design=float(sla.eps_design), method=threshold_method, sla=sla,
        upper_quantile=float(upper_quantile),
    )
    posted_61 = select_posted_spec(
        spec=61,
        fit=pair.fit,
        selection=pair.selection,
        grid=posted_grids.as_mapping()[61],
        cfg=cfg,
        gamma=float(gamma),
        liability_price=float(liability_price),
        omega=float(omega),
        sla=sla,
        parent=parents["posted_price"],
        access=access,
    )
    posted_121 = select_posted_spec(
        spec=121,
        fit=pair.fit,
        selection=pair.selection,
        grid=posted_grids.as_mapping()[121],
        cfg=cfg,
        gamma=float(gamma),
        liability_price=float(liability_price),
        omega=float(omega),
        sla=sla,
        parent=parents["posted_price"],
        access=access,
        carryover_policy=posted_61.policy,
    )
    posted_by_spec = {61: posted_61, 121: posted_121}

    result: dict[str, dict[str, Any]] = {}
    for name in ("RAAP", "rank_allowance", "reputation_uniform"):
        parent_out = evaluate_ranked_policy(
            access, "selection", nested.selection_prepared,
            parent_objects[name], float(liability_price), float(omega), cfg,
        )
        final_policy = ranked_by_spec[121][name].policy
        fit_out = evaluate_ranked_policy(
            access, "fit", nested.fit_prepared, final_policy,
            float(liability_price), float(omega), cfg,
        )
        result[name] = {
            "parent_selection": outcome_means(parent_out),
            "selected_61": ranked_by_spec[61][name],
            "selected_121": ranked_by_spec[121][name],
            "fit_outcomes_121": fit_out,
            "candidate_origin_121": nested.grids[121][
                float(final_policy.kappa)
            ].origin_for(float(final_policy.reserve)),
        }
    posted_parent_out = access.evaluate(
        "selection", evaluate_fixed_plan_omega,
        pair.selection, cfg, float(gamma), parent_objects["posted_price"],
        float(liability_price), float(omega), label="posted-parent-selection",
    )
    posted_final = posted_by_spec[121].policy
    posted_fit_out = access.evaluate(
        "fit", evaluate_fixed_plan_omega,
        pair.fit, cfg, float(gamma), posted_final,
        float(liability_price), float(omega), label="posted-final-fit",
    )
    result["posted_price"] = {
        "parent_selection": outcome_means(posted_parent_out),
        "selected_61": posted_by_spec[61],
        "selected_121": posted_by_spec[121],
        "fit_outcomes_121": posted_fit_out,
        "candidate_origin_121": posted_grids.grid121.origin_for(
            float(posted_final.price)
        ),
    }
    return result


def result_record_from_nested(
    result: Mapping[str, Any],
    *,
    continue_threshold_fraction: float = 0.001,
) -> dict[str, Any]:
    selected61: SelectedSpec = result["selected_61"]
    selected121: SelectedSpec = result["selected_121"]
    parent_j = float(result["parent_selection"]["J"])
    j61 = float(outcome_means(selected61.selection_outcomes)["J"])
    j121 = float(outcome_means(selected121.selection_outcomes)["J"])
    denominator31 = max(abs(parent_j), 1e-12)
    denominator61 = max(abs(j61), 1e-12)
    return {
        "parent_31_selection_J": parent_j,
        "selected_61_selection_J": j61,
        "selected_121_selection_J": j121,
        "relative_change_31_to_121": float((j121 - parent_j) / denominator31),
        "relative_change_61_to_121": float((j121 - j61) / denominator61),
        "continue_threshold_fraction": float(continue_threshold_fraction),
        "continue_refinement_record": bool(
            (j121 - j61) / denominator61 > float(continue_threshold_fraction)
        ),
        "policy_61": serialize_policy(selected61.policy),
        "policy_121": serialize_policy(selected121.policy),
        "fit_121": outcome_means(result["fit_outcomes_121"]),
        "selection_61": outcome_means(selected61.selection_outcomes),
        "selection_121": outcome_means(selected121.selection_outcomes),
        "raw_candidate_count_61": int(selected61.raw_candidate_count),
        "raw_candidate_count_121": int(selected121.raw_candidate_count),
        "retained_candidate_count_61": int(selected61.retained_candidate_count),
        "retained_candidate_count_121": int(selected121.retained_candidate_count),
        "parent_candidate_retained_61": bool(selected61.parent_candidate_retained),
        "parent_candidate_retained_121": bool(selected121.parent_candidate_retained),
        "candidate_origin_121": str(result["candidate_origin_121"]),
    }


def run_single_ranked_nested(
    *,
    nested: RankedNestedData,
    cfg: Any,
    liability_price: float,
    omega: float,
    parent: ParentPolicyCoordinates,
    parent_object: Any,
    access: SampleAccessRecorder,
    candidate_builder: Callable[[Any, float], list[Any]],
    output_policy_class: str,
    top_per_weight: int = 5,
) -> dict[str, Any]:
    selected_61 = select_single_ranked_spec(
        spec=61, kappas=nested.weight_sets[61],
        tables=nested.tables[61],
        selection_prepared=nested.selection_prepared, cfg=cfg,
        liability_price=float(liability_price), omega=float(omega),
        top_per_weight=int(top_per_weight), parent=parent, access=access,
        candidate_builder=candidate_builder,
        output_policy_class=output_policy_class,
    )
    selected_121 = select_single_ranked_spec(
        spec=121, kappas=nested.weight_sets[121],
        tables=nested.tables[121],
        selection_prepared=nested.selection_prepared, cfg=cfg,
        liability_price=float(liability_price), omega=float(omega),
        top_per_weight=int(top_per_weight), parent=parent, access=access,
        candidate_builder=candidate_builder,
        output_policy_class=output_policy_class,
        carryover_policy=selected_61.policy,
    )
    selected = {61: selected_61, 121: selected_121}
    parent_out = evaluate_ranked_policy(
        access, "selection", nested.selection_prepared, parent_object,
        float(liability_price), float(omega), cfg,
    )
    final_policy = selected[121].policy
    fit_out = evaluate_ranked_policy(
        access, "fit", nested.fit_prepared, final_policy,
        float(liability_price), float(omega), cfg,
    )
    return {
        "parent_selection": outcome_means(parent_out),
        "selected_61": selected[61],
        "selected_121": selected[121],
        "fit_outcomes_121": fit_out,
        "candidate_origin_121": nested.grids[121][
            float(final_policy.kappa)
        ].origin_for(float(final_policy.reserve)),
    }
