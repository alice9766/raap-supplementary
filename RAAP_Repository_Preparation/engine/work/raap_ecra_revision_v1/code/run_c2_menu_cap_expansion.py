from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rho_tag(rho: float) -> str:
    return f"{'m' if rho < 0 else 'p'}{abs(float(rho)):.1f}".replace(".", "p")


def unique_policies(policies: list) -> list:
    unique = {}
    for policy in policies:
        old = unique.get(policy.policy_hash)
        if old is None or policy.fit_objective > old.fit_objective:
            unique[policy.policy_hash] = policy
    return sorted(
        unique.values(),
        key=lambda policy: (
            -policy.fit_objective,
            policy.effective_tiers,
            policy.design_violation,
            policy.policy_hash,
        ),
    )


def policy_set_digest(policies: list) -> str:
    payload = "\n".join(sorted({policy.policy_hash for policy in policies}))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def search_config(common: dict, budget: dict):
    from ecr_raap.score_tiered_menu_cap_expansion import ScoreTieredSearchConfig

    return ScoreTieredSearchConfig(
        threshold_points=int(common["threshold_points"]),
        threshold_upper_quantile=float(common["threshold_upper_quantile"]),
        max_tiers=int(common["max_tiers"]),
        exhaustive_tiers=int(common["exhaustive_tiers"]),
        adaptive_parent_keep=int(budget["adaptive_parent_keep"]),
        coarse_allowance_step=float(common["coarse_allowance_step"]),
        refine_steps=tuple(float(x) for x in common["refine_steps"]),
        load_bins=int(common["load_bins"]),
        coarse_keep_per_load_bin=int(common["coarse_keep_per_load_bin"]),
        coarse_global_keep_per_tier=int(common["coarse_global_keep_per_tier"]),
        group_finalists=int(common["group_finalists"]),
        joint_partial_keep=int(budget["joint_partial_keep"]),
        joint_finalists=int(budget["joint_finalists"]),
        eps_design=float(common["epsilon_design"]),
    )


def outcome_stats(out: dict[str, np.ndarray]) -> dict[str, float]:
    objective = np.asarray(out["objective"], dtype=float)
    revenue = np.asarray(out["revenue"], dtype=float)
    exposure = np.asarray(out["exposure"], dtype=float)
    excess = np.asarray(out["exceedance"], dtype=float)
    realized = np.asarray(out["realized_quota"], dtype=float)
    admission = np.asarray(out["admission_count"], dtype=float)
    indicator = np.asarray(out["exceedance_indicator"], dtype=float)
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "O": float(excess.mean()),
        "mean_realized_quota": float(realized.mean()),
        "mean_admission": float(admission.mean()),
        "violation_rate": float(indicator.mean()),
        "objective_identity_max_residual": float(np.max(np.abs(
            objective - (revenue - 6.0 * exposure - excess)
        ))),
    }


def serialize_group(menu) -> dict:
    return {
        "group_index": int(menu.group_index),
        "thresholds": np.asarray(menu.thresholds, dtype=float).tolist(),
        "threshold_quantiles": np.asarray(menu.threshold_quantiles, dtype=float).tolist(),
        "threshold_indices": np.asarray(menu.threshold_indices, dtype=int).tolist(),
        "allowances": np.asarray(menu.allowances, dtype=float).tolist(),
        "total_prices": np.asarray(menu.total_prices, dtype=float).tolist(),
        "fit_objective": float(menu.fit_objective),
        "fit_revenue": float(menu.fit_revenue),
        "fit_exposure": float(menu.fit_exposure),
        "fit_expected_excess": float(menu.fit_expected_excess),
        "fit_expected_load": float(menu.fit_expected_load),
        "design_violation": float(menu.design_violation),
        "source": str(menu.source),
        "no_trade": bool(menu.no_trade),
    }


def serialize_policy(policy) -> dict:
    return {
        "cut_quantiles": np.asarray(policy.cut_quantiles, dtype=float).tolist(),
        "cut_values": np.asarray(policy.cut_values, dtype=float).tolist(),
        "group_menus": [serialize_group(menu) for menu in policy.group_menus],
        "fit_objective": float(policy.fit_objective),
        "fit_revenue": float(policy.fit_revenue),
        "fit_exposure": float(policy.fit_exposure),
        "fit_expected_excess": float(policy.fit_expected_excess),
        "design_violation": float(policy.design_violation),
        "source": str(policy.source),
        "no_trade": bool(policy.no_trade),
        "policy_hash": str(policy.policy_hash),
        "effective_tiers": int(policy.effective_tiers),
        "max_group_tiers": int(policy.max_group_tiers),
    }


def posted_to_boundary(posted, fit, cfg, gamma: float, lam: float, omega: float):
    from ecr_raap.score_tiered_menu_cap_expansion import (
        ScoreGroupMenu,
        ScoreTieredMenuPolicy,
        evaluate_score_group_menu,
    )

    if posted.no_trade:
        group = ScoreGroupMenu(
            group_index=0,
            thresholds=np.asarray([], dtype=float),
            threshold_quantiles=np.asarray([], dtype=float),
            threshold_indices=np.asarray([], dtype=int),
            allowances=np.asarray([], dtype=float),
            total_prices=np.asarray([], dtype=float),
            fit_objective=0.0,
            fit_revenue=0.0,
            fit_exposure=0.0,
            fit_expected_excess=0.0,
            fit_expected_load=0.0,
            design_violation=0.0,
            source="unconditioned-audit-boundary-no-trade",
            no_trade=True,
        )
    else:
        provisional = ScoreGroupMenu(
            group_index=0,
            thresholds=np.asarray(posted.thresholds, dtype=float),
            threshold_quantiles=np.asarray(posted.threshold_quantiles, dtype=float),
            threshold_indices=np.arange(posted.effective_tiers, dtype=int),
            allowances=np.asarray(posted.allowances, dtype=float),
            total_prices=np.asarray(posted.total_prices, dtype=float),
            fit_objective=0.0,
            fit_revenue=0.0,
            fit_exposure=0.0,
            fit_expected_excess=0.0,
            fit_expected_load=0.0,
            design_violation=float(posted.design_violation),
            source=f"unconditioned-audit-boundary:{posted.source}",
            no_trade=False,
        )
        piece = evaluate_score_group_menu(
            fit, cfg, gamma, provisional, np.asarray([], dtype=float)
        )
        revenue = np.asarray(piece["revenue"], dtype=float)
        exposure = np.asarray(piece["exposure"], dtype=float)
        load = np.asarray(piece["realized_quota"], dtype=float)
        excess = np.maximum(load - cfg.capacity, 0.0)
        group = replace(
            provisional,
            fit_objective=float(np.mean(revenue - lam * exposure - omega * excess)),
            fit_revenue=float(revenue.mean()),
            fit_exposure=float(exposure.mean()),
            fit_expected_excess=float(excess.mean()),
            fit_expected_load=float(load.mean()),
        )
    return ScoreTieredMenuPolicy(
        cut_quantiles=np.asarray([], dtype=float),
        cut_values=np.asarray([], dtype=float),
        group_menus=(group,),
        fit_objective=float(group.fit_objective),
        fit_revenue=float(group.fit_revenue),
        fit_exposure=float(group.fit_exposure),
        fit_expected_excess=float(group.fit_expected_excess),
        design_violation=float(group.design_violation),
        source="unconditioned-61-point-up-to-3-tier-audit-boundary",
        no_trade=bool(group.no_trade),
    )


def unconditioned_boundary_candidates(fit, cfg, gamma: float, lam: float, omega: float, raw: dict):
    from ecr_raap.baseline_fixed_plan import fit_fixed_plan_candidates
    from ecr_raap.baseline_posted_menu import (
        MenuSearchConfig,
        fit_strict_menu_candidates,
        fixed_plan_to_menu,
    )
    from ecr_raap.sla_admission import MARGIN_ONLY

    search = MenuSearchConfig(
        threshold_points=int(raw["threshold_points"]),
        threshold_upper_quantile=float(raw["threshold_upper_quantile"]),
        coarse_allowance_step=float(raw["coarse_allowance_step"]),
        refine_steps=tuple(float(x) for x in raw["refine_steps"]),
        coarse_keep=int(raw["coarse_keep"]),
        fit_finalists=int(raw["fit_finalists"]),
        eps_design=float(raw["epsilon_design"]),
    )
    fixed, _, fixed_meta = fit_fixed_plan_candidates(fit, cfg, gamma, lam, MARGIN_ONLY)
    one = [fixed_plan_to_menu(policy, fit, cfg) for policy in fixed]
    two, two_meta = fit_strict_menu_candidates(fit, cfg, gamma, lam, 2, search)
    three, three_meta = fit_strict_menu_candidates(fit, cfg, gamma, lam, 3, search)
    converted = [
        posted_to_boundary(policy, fit, cfg, gamma, lam, omega)
        for policy in [*one, *two, *three]
    ]
    return converted, {
        "candidate_count": len(converted),
        "one_tier_candidate_count": len(one),
        "two_tier_candidate_count": len(two),
        "three_tier_candidate_count": len(three),
        "fixed_metadata": fixed_meta,
        "two_tier_metadata": two_meta,
        "three_tier_metadata": three_meta,
        "fit_only": True,
    }


def run_group(task: dict) -> str:
    revision_root = Path(task["revision_root"])
    package_root = Path(task["package_root"])
    sys.path.insert(0, str(package_root / "code" / "src"))

    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.score_tiered_menu_cap_expansion import (
        combine_score_group_menus,
        evaluate_score_tiered_menu,
        fit_score_group_menu_candidates,
        reliability_cut_values,
        select_score_tiered_menu_on_holdout,
    )
    from ecr_raap.splits import market_sample_hash

    config = task["config"]
    stage_name = str(task["stage_name"])
    budget_names = list(task["budget_names"])
    root_seed = int(task["root_seed"])
    rho = float(task["rho"])
    protocol_sha256 = str(task["protocol_sha256"])
    checkpoint = (
        revision_root / "results" / "c2" / stage_name / "runs"
        / f"root_{root_seed}_rho_{rho_tag(rho)}.json"
    )
    if checkpoint.is_file():
        prior = json.loads(checkpoint.read_text())
        if (
            prior.get("protocol_sha256") == protocol_sha256
            and prior.get("budget_names") == budget_names
            and prior.get("status") == "PASS"
        ):
            return str(checkpoint)

    model = config["model"]
    cfg = ModelConfig(
        n_buyers=int(model["n_buyers"]),
        capacity=float(model["capacity"]),
        quota_floor=float(model["quota_floor"]),
        quota_cap=float(model["quota_cap"]),
    )
    gamma = float(model["gamma"])
    lam = float(model["lambda"])
    omega = float(model["omega"])
    fit_seed = int(deterministic_seed(root_seed, "fit"))
    selection_seed = int(deterministic_seed(root_seed, "holdout"))
    fit = sample_markets(int(config["samples"]["fit"]), cfg, rho, fit_seed)
    selection = sample_markets(
        int(config["samples"]["selection"]), cfg, rho, selection_seed
    )
    fit_hash = market_sample_hash(fit)
    selection_hash = market_sample_hash(selection)

    parent = pd.read_csv(revision_root / config["comparison"]["raap_source"])
    parent = parent[
        (parent["root_seed"] == root_seed)
        & np.isclose(parent["rho"], rho, atol=1e-12, rtol=0.0)
        & (parent["search_version"] == config["parent_search_version"])
        & (parent["mechanism"] == config["comparison"]["raap_mechanism"])
    ]
    if len(parent) != 1:
        raise AssertionError("one matching C1 RAAP parent row is required")
    raap_row = parent.iloc[0]
    if str(raap_row["fit_hash"]) != fit_hash or str(raap_row["selection_hash"]) != selection_hash:
        raise AssertionError("C2 did not reconstruct the frozen C1 fit/selection samples")

    budgets = {row["name"]: row for row in config["budget_levels"]}
    raw_candidates = {name: [] for name in budget_names}
    policy_structure = {}
    structure_records = []
    common = config["common_search"]

    for structure in config["cut_structures"]:
        cut_quantiles = np.asarray(structure["quantiles"], dtype=float)
        cut_values = reliability_cut_values(fit, cut_quantiles)
        per_budget = {}
        for budget_name in budget_names:
            search = search_config(common, budgets[budget_name])
            libraries = []
            group_metadata = []
            for group_index in range(cut_quantiles.size + 1):
                library, metadata = fit_score_group_menu_candidates(
                    fit, cfg, gamma, lam, omega, cut_values, group_index, search
                )
                libraries.append(library)
                group_metadata.append(metadata)
            joint, joint_metadata = combine_score_group_menus(
                fit,
                cfg,
                gamma,
                lam,
                omega,
                cut_quantiles,
                cut_values,
                tuple(libraries),
                search,
            )
            per_budget[budget_name] = joint
            raw_candidates[budget_name].extend(joint)
            for policy in joint:
                policy_structure.setdefault(policy.policy_hash, structure["name"])
            structure_records.append({
                "structure": structure["name"],
                "budget_name": budget_name,
                "finalist_count": len(joint),
                "finalist_set_sha256": policy_set_digest(joint),
                "adaptive_parent_cap_active": bool(any(
                    any(meta.get("adaptive_parent_cap_active", {}).values())
                    for meta in group_metadata
                )),
                "adaptive_parent_pool_max": int(max(
                    [
                        value
                        for meta in group_metadata
                        for value in meta.get("adaptive_parent_pool_sizes", {}).values()
                    ] or [0]
                )),
                "joint_partial_cap_active": bool(
                    joint_metadata.get("joint_partial_cap_active", False)
                ),
                "joint_finalist_cap_active": bool(
                    joint_metadata.get("joint_finalist_cap_active", False)
                ),
                "joint_partial_feasible_pairs": int(
                    joint_metadata.get("partial_feasible_pairs", 0)
                ),
                "joint_feasible_candidates": int(
                    joint_metadata.get("joint_feasible_candidates", 0)
                ),
                "group_library_sizes": joint_metadata.get("group_library_sizes", []),
            })

    boundary_meta = None
    if bool(config["unconditioned_audit_boundary"].get("enabled", False)):
        boundary, boundary_meta = unconditioned_boundary_candidates(
            fit, cfg, gamma, lam, omega, config["unconditioned_audit_boundary"]
        )
        for policy in boundary:
            policy_structure.setdefault(
                policy.policy_hash, "one_group_61_point_audit_boundary"
            )
        for budget_name in budget_names:
            raw_candidates[budget_name].extend(boundary)

    cumulative = []
    selected_records = []
    prior_hashes = set()
    prior_selection_j = None
    for budget_name in budget_names:
        new_library = unique_policies(raw_candidates[budget_name])
        cumulative = unique_policies([*cumulative, *new_library])
        cumulative_hashes = {policy.policy_hash for policy in cumulative}
        missing_prior = prior_hashes - cumulative_hashes
        if missing_prior:
            raise AssertionError(f"cumulative candidate inclusion failed: {len(missing_prior)}")
        selected, selection_out = select_score_tiered_menu_on_holdout(
            cumulative,
            selection,
            cfg,
            gamma,
            lam,
            omega,
            tolerance_fraction=float(config["selection"]["tolerance_fraction"]),
        )
        fit_out = evaluate_score_tiered_menu(fit, cfg, gamma, selected, lam, omega)
        selection_stats = outcome_stats(selection_out)
        fit_stats = outcome_stats(fit_out)
        if prior_selection_j is not None and selection_stats["J"] < prior_selection_j - 1e-12:
            raise AssertionError("cumulative selection objective decreased")
        selected_records.append({
            "budget_name": budget_name,
            "budget": budgets[budget_name],
            "raw_candidate_count": len(new_library),
            "cumulative_candidate_count": len(cumulative),
            "cumulative_candidate_set_sha256": policy_set_digest(cumulative),
            "previous_candidates_missing": len(missing_prior),
            "selected_structure": policy_structure[selected.policy_hash],
            "selected_policy": serialize_policy(selected),
            "fit_stats": fit_stats,
            "selection_stats": selection_stats,
            "raap_selection_J": float(raap_row["selection_J"]),
            "raap_minus_menu_selection_J": float(
                float(raap_row["selection_J"]) - selection_stats["J"]
            ),
            "raap_minus_menu_selection_pct": float(
                100.0 * (float(raap_row["selection_J"]) - selection_stats["J"])
                / max(abs(selection_stats["J"]), 1e-12)
            ),
        })
        prior_hashes = cumulative_hashes
        prior_selection_j = selection_stats["J"]

    record = {
        "schema": "raap-c2-menu-cell-v1",
        "status": "PASS",
        "protocol_sha256": protocol_sha256,
        "stage_name": stage_name,
        "budget_names": budget_names,
        "root_seed": root_seed,
        "rho": rho,
        "fit_seed": fit_seed,
        "selection_seed": selection_seed,
        "fit_hash": fit_hash,
        "selection_hash": selection_hash,
        "confirmation_or_risk_samples_generated": False,
        "selected_records": selected_records,
        "structure_records": structure_records,
        "boundary_metadata": boundary_meta,
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return str(checkpoint)


def run_stage(
    revision_root: Path,
    package_root: Path,
    config: dict,
    protocol_sha256: str,
    stage_name: str,
    budget_names: list[str],
) -> list[Path]:
    tasks = [
        {
            "revision_root": str(revision_root),
            "package_root": str(package_root),
            "config": config,
            "protocol_sha256": protocol_sha256,
            "stage_name": stage_name,
            "budget_names": budget_names,
            "root_seed": root_seed,
            "rho": rho,
        }
        for root_seed in config["root_seeds"]
        for rho in config["rho_values"]
    ]
    completed = []
    with ProcessPoolExecutor(max_workers=int(config["workers"])) as pool:
        futures = {pool.submit(run_group, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            path = Path(future.result())
            completed.append(path)
            print(
                f"C2 {stage_name}: root={task['root_seed']} rho={task['rho']:+.1f}",
                flush=True,
            )
    return sorted(completed)


def interval(values: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    if x.size <= 1:
        return mean, mean, mean
    half = float(student_t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return mean, mean - half, mean + half


def aggregate_stage(paths: list[Path], budget_names: list[str]):
    budget_rows = []
    diagnostic_rows = []
    policy_rows = []
    for path in paths:
        cell = json.loads(path.read_text())
        if cell["status"] != "PASS":
            raise AssertionError(f"nonpassing C2 cell: {path}")
        by_budget = {row["budget_name"]: row for row in cell["selected_records"]}
        if set(by_budget) != set(budget_names):
            raise AssertionError("C2 cell budget set mismatch")
        for budget_name in budget_names:
            row = by_budget[budget_name]
            policy = row["selected_policy"]
            budget_rows.append({
                "root_seed": cell["root_seed"],
                "rho": cell["rho"],
                "budget_name": budget_name,
                "adaptive_parent_keep": row["budget"]["adaptive_parent_keep"],
                "joint_partial_keep": row["budget"]["joint_partial_keep"],
                "joint_finalists": row["budget"]["joint_finalists"],
                "raw_candidate_count": row["raw_candidate_count"],
                "cumulative_candidate_count": row["cumulative_candidate_count"],
                "previous_candidates_missing": row["previous_candidates_missing"],
                "policy_hash": policy["policy_hash"],
                "selected_structure": row["selected_structure"],
                "effective_tiers": policy["effective_tiers"],
                "max_group_tiers": policy["max_group_tiers"],
                "design_violation": policy["design_violation"],
                "fit_J": row["fit_stats"]["J"],
                "selection_J": row["selection_stats"]["J"],
                "selection_R": row["selection_stats"]["R"],
                "selection_L": row["selection_stats"]["L"],
                "selection_O": row["selection_stats"]["O"],
                "selection_violation_rate": row["selection_stats"]["violation_rate"],
                "raap_selection_J": row["raap_selection_J"],
                "raap_minus_menu_selection_J": row["raap_minus_menu_selection_J"],
                "raap_minus_menu_selection_pct": row["raap_minus_menu_selection_pct"],
                "fit_hash": cell["fit_hash"],
                "selection_hash": cell["selection_hash"],
            })
            policy_rows.append({
                "root_seed": cell["root_seed"],
                "rho": cell["rho"],
                "budget_name": budget_name,
                "fit_hash": cell["fit_hash"],
                "selection_hash": cell["selection_hash"],
                "selected_structure": row["selected_structure"],
                "selected_policy": policy,
                "selection_stats": row["selection_stats"],
            })
        for row in cell["structure_records"]:
            diagnostic_rows.append({
                "root_seed": cell["root_seed"],
                "rho": cell["rho"],
                **{key: value for key, value in row.items() if key != "group_library_sizes"},
                "group_library_sizes": json.dumps(row["group_library_sizes"]),
            })

    budget_frame = pd.DataFrame(budget_rows).sort_values(["rho", "root_seed", "budget_name"])
    diagnostic_frame = pd.DataFrame(diagnostic_rows).sort_values(
        ["rho", "root_seed", "structure", "budget_name"]
    )
    transitions = []
    for lower_name, upper_name in zip(budget_names[:-1], budget_names[1:]):
        lower = budget_frame[budget_frame["budget_name"] == lower_name].set_index(
            ["root_seed", "rho"]
        )
        upper = budget_frame[budget_frame["budget_name"] == upper_name].set_index(
            ["root_seed", "rho"]
        )
        for key in lower.index:
            lo = lower.loc[key]
            hi = upper.loc[key]
            absolute = float(hi["selection_J"] - lo["selection_J"])
            relative = absolute / max(abs(float(lo["selection_J"])), 1e-12)
            transitions.append({
                "root_seed": key[0],
                "rho": key[1],
                "lower_budget": lower_name,
                "upper_budget": upper_name,
                "lower_selection_J": lo["selection_J"],
                "upper_selection_J": hi["selection_J"],
                "absolute_improvement": absolute,
                "relative_improvement_fraction": relative,
                "relative_improvement_pct": 100.0 * relative,
                "policy_changed": lo["policy_hash"] != hi["policy_hash"],
                "raap_gap_pct_lower": lo["raap_minus_menu_selection_pct"],
                "raap_gap_pct_upper": hi["raap_minus_menu_selection_pct"],
                "raap_gap_pct_change": (
                    hi["raap_minus_menu_selection_pct"]
                    - lo["raap_minus_menu_selection_pct"]
                ),
            })
    transition_frame = pd.DataFrame(transitions).sort_values(
        ["lower_budget", "rho", "root_seed"]
    )
    summaries = []
    for (lower, upper, rho), group in transition_frame.groupby(
        ["lower_budget", "upper_budget", "rho"], sort=True
    ):
        abs_mean, abs_low, abs_high = interval(group["absolute_improvement"].to_numpy())
        rel_mean, rel_low, rel_high = interval(group["relative_improvement_fraction"].to_numpy())
        summaries.append({
            "lower_budget": lower,
            "upper_budget": upper,
            "rho": rho,
            "n_roots": len(group),
            "mean_absolute_improvement": abs_mean,
            "absolute_ci95_low": abs_low,
            "absolute_ci95_high": abs_high,
            "mean_relative_improvement_fraction": rel_mean,
            "mean_relative_improvement_pct": 100.0 * rel_mean,
            "relative_ci95_low_pct": 100.0 * rel_low,
            "relative_ci95_high_pct": 100.0 * rel_high,
            "minimum_relative_improvement_pct": float(
                100.0 * group["relative_improvement_fraction"].min()
            ),
            "maximum_relative_improvement_pct": float(
                100.0 * group["relative_improvement_fraction"].max()
            ),
            "policy_changed_count": int(group["policy_changed"].sum()),
            "mean_raap_gap_pct_lower": float(group["raap_gap_pct_lower"].mean()),
            "mean_raap_gap_pct_upper": float(group["raap_gap_pct_upper"].mean()),
        })
    return (
        budget_frame,
        transition_frame,
        pd.DataFrame(summaries),
        diagnostic_frame,
        policy_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    revision_root = args.revision_root.resolve()
    package_root = args.package_root.resolve()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    protocol_path = revision_root / "protocol" / "C2_PROTOCOL_LOCK.json"
    protocol = json.loads(protocol_path.read_text())
    protocol_sha256 = sha256_file(protocol_path)
    checks = {
        "config": sha256_file(config_path),
        "runner": sha256_file(Path(__file__).resolve()),
        "source_core": sha256_file(
            package_root / "code" / "src" / "ecr_raap"
            / "score_tiered_menu_cap_expansion.py"
        ),
        "source_environment": sha256_file(
            package_root / "code" / "src" / "ecr_raap" / "environment.py"
        ),
        "c1_raap_results": sha256_file(
            revision_root / config["comparison"]["raap_source"]
        ),
    }
    if checks != protocol["execution_hashes"]:
        raise SystemExit({"protocol_hash_mismatch": {"observed": checks, "locked": protocol["execution_hashes"]}})
    if protocol["status"] != "LOCKED_BEFORE_C2_RESULTS":
        raise SystemExit("C2 protocol is not execution-authorized")

    started = datetime.now(timezone.utc)
    first_names = list(config["adaptive_expansion"]["first_transition"])
    first_paths = run_stage(
        revision_root,
        package_root,
        config,
        protocol_sha256,
        "stage_first",
        first_names,
    )
    first = aggregate_stage(first_paths, first_names)
    first_summary = first[2]
    trigger_fraction = float(config["adaptive_expansion"][
        "enter_second_expansion_if_any_rho_mean_relative_improvement_exceeds_fraction"
    ])
    first_means = first_summary["mean_relative_improvement_fraction"].to_numpy(dtype=float)
    enter_second = bool(np.any(first_means > trigger_fraction))

    if enter_second:
        second_names = [row["name"] for row in config["budget_levels"]]
        second_paths = run_stage(
            revision_root,
            package_root,
            config,
            protocol_sha256,
            "stage_second",
            second_names,
        )
        final = aggregate_stage(second_paths, second_names)
        first_budget = first[0].set_index(["root_seed", "rho", "budget_name"])
        second_budget = final[0].set_index(["root_seed", "rho", "budget_name"])
        for budget_name in first_names:
            left = first_budget.xs(budget_name, level="budget_name").sort_index()
            right = second_budget.xs(budget_name, level="budget_name").sort_index()
            if list(left["policy_hash"]) != list(right["policy_hash"]):
                raise AssertionError("second-stage rerun changed an earlier selected policy")
            if float(np.max(np.abs(left["selection_J"] - right["selection_J"]))) > 1e-12:
                raise AssertionError("second-stage rerun changed an earlier selection objective")
        final_budget_name = "second_expansion"
        second_summary = final[2][
            final[2]["upper_budget"] == "second_expansion"
        ]
        stable = bool(np.all(
            second_summary["mean_relative_improvement_fraction"].to_numpy(dtype=float)
            <= trigger_fraction
        ))
        disposition = (
            "STABLE_AT_SECOND_EXPANSION" if stable
            else "UNSTABLE_AFTER_SECOND_PRESPECIFIED_EXPANSION"
        )
    else:
        final = first
        final_budget_name = "first_expansion"
        stable = True
        disposition = "STABLE_AT_FIRST_EXPANSION"

    output = revision_root / "results" / "c2"
    output.mkdir(parents=True, exist_ok=True)
    budget_frame, transition_frame, summary_frame, diagnostic_frame, policy_rows = final
    budget_frame.to_csv(output / "c2_seed_budget_results.csv", index=False, float_format="%.17g")
    transition_frame.to_csv(output / "c2_transition_seed.csv", index=False, float_format="%.17g")
    summary_frame.to_csv(output / "c2_transition_summary.csv", index=False, float_format="%.17g")
    diagnostic_frame.to_csv(output / "c2_candidate_cap_diagnostics.csv", index=False)

    final_policies = [
        row for row in policy_rows if row["budget_name"] == final_budget_name
    ]
    frozen = {
        "schema": "raap-c2-final-menu-policies-v1",
        "protocol_sha256": protocol_sha256,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "final_budget_name": final_budget_name,
        "disposition": disposition,
        "confirmation_or_risk_samples_generated": False,
        "policies": sorted(final_policies, key=lambda row: (row["rho"], row["root_seed"])),
    }
    frozen_path = output / "c2_final_selected_policies.json"
    frozen_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
    decision = {
        "schema": "raap-c2-expansion-decision-v1",
        "protocol_sha256": protocol_sha256,
        "threshold_fraction": trigger_fraction,
        "threshold_percent": 100.0 * trigger_fraction,
        "first_transition_mean_improvement_by_rho_fraction": {
            str(row.rho): float(row.mean_relative_improvement_fraction)
            for row in first_summary.itertuples(index=False)
        },
        "entered_second_expansion": enter_second,
        "final_budget_name": final_budget_name,
        "stable_at_final_prespecified_budget": stable,
        "disposition": disposition,
        "cap_activity_used_as_trigger": False,
        "confirmation_or_risk_samples_generated": False,
        "manuscript_modified": False,
    }
    (output / "c2_decision.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True) + "\n"
    )
    receipt = {
        "schema": "raap-c2-run-receipt-v1",
        "status": "PASS",
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_sha256,
        "config_sha256": sha256_file(config_path),
        "selected_policy_sha256": sha256_file(frozen_path),
        "cells": len(final_policies),
        "final_budget_name": final_budget_name,
        "disposition": disposition,
        "confirmation_or_risk_samples_generated": False,
    }
    (output / "c2_run_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
