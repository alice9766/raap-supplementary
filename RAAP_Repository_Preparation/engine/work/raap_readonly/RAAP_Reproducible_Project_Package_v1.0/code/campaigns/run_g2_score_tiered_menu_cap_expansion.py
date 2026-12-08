"""Pre-locked cap-expansion campaign for the score-tiered-menu comparator.

The legacy formal-v3 candidate library is deterministically reconstructed for
every root/rho cell.  Expanded-search finalists are then unioned with every
legacy finalist before holdout selection.  This makes the candidate-set
inclusion claim executable rather than relying on larger beam sizes alone.
"""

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


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.baseline_fixed_plan import fit_fixed_plan_candidates
from ecr_raap.baseline_posted_menu import (
    MenuSearchConfig,
    PostedMenuPolicy,
    fit_strict_menu_candidates,
    fixed_plan_to_menu,
)
from ecr_raap.config import ModelConfig
from ecr_raap.environment import sample_markets
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import OmegaPolicy, evaluate_policy_omega
from ecr_raap.score_tiered_menu_cap_expansion import (
    ScoreGroupMenu,
    ScoreTieredMenuPolicy,
    ScoreTieredSearchConfig,
    combine_score_group_menus,
    evaluate_score_group_menu,
    evaluate_score_tiered_menu,
    fit_score_group_menu_candidates,
    reliability_cut_values,
    select_score_tiered_menu_on_holdout,
)
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits, market_sample_hash


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _policy_set_digest(policies: list[ScoreTieredMenuPolicy]) -> str:
    hashes = sorted({policy.policy_hash for policy in policies})
    payload = "\n".join(hashes).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _unique_policies(
    policies: list[ScoreTieredMenuPolicy],
) -> list[ScoreTieredMenuPolicy]:
    unique: dict[str, ScoreTieredMenuPolicy] = {}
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


def _legacy_policy_record(cfg_json: dict, root_seed: int, rho: float) -> dict:
    source = _read_json(ROOT / cfg_json["legacy_policy_reference"])
    matches = [
        record for record in source["policies"]
        if int(record["root_seed"]) == int(root_seed)
        and np.isclose(float(record["rho"]), float(rho), atol=1e-12, rtol=0.0)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "expected exactly one legacy selected policy for "
            f"root={root_seed}, rho={rho}; found {len(matches)}"
        )
    return matches[0]


def _search(raw: dict, max_tiers: int | None = None) -> ScoreTieredSearchConfig:
    return ScoreTieredSearchConfig(
        threshold_points=int(raw["threshold_points"]),
        threshold_upper_quantile=float(raw["threshold_upper_quantile"]),
        max_tiers=int(raw["max_tiers"] if max_tiers is None else max_tiers),
        exhaustive_tiers=int(raw["exhaustive_tiers"]),
        adaptive_parent_keep=int(raw["adaptive_parent_keep"]),
        coarse_allowance_step=float(raw["coarse_allowance_step"]),
        refine_steps=tuple(float(x) for x in raw["refine_steps"]),
        load_bins=int(raw["load_bins"]),
        coarse_keep_per_load_bin=int(raw["coarse_keep_per_load_bin"]),
        coarse_global_keep_per_tier=int(raw["coarse_global_keep_per_tier"]),
        group_finalists=int(raw["group_finalists"]),
        joint_partial_keep=int(raw["joint_partial_keep"]),
        joint_finalists=int(raw["joint_finalists"]),
        eps_design=float(raw["epsilon_design"]),
    )


def _stats(out: dict[str, np.ndarray], lam: float, omega: float) -> dict[str, float]:
    revenue = np.asarray(out["revenue"], dtype=float)
    exposure = np.asarray(out["exposure"], dtype=float)
    objective = np.asarray(out["objective"], dtype=float)
    excess = np.asarray(out["exceedance"], dtype=float)
    realized = np.asarray(out["realized_quota"], dtype=float)
    indicator = np.asarray(out["exceedance_indicator"], dtype=float)
    positive = excess[excess > 0.0]
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "lambda_L": float(lam * exposure.mean()),
        "O": float(excess.mean()),
        "omega_O": float(omega * excess.mean()),
        "exceedance_frequency": float(indicator.mean()),
        "conditional_excess": float(positive.mean()) if positive.size else 0.0,
        "mean_realized_quota": float(realized.mean()),
        "mean_admission": float(np.asarray(out["admission_count"]).mean()),
        "objective_identity_max_residual": float(np.max(np.abs(
            objective - (revenue - lam * exposure - omega * excess)
        ))),
    }


def _serialize_group(menu: ScoreGroupMenu) -> dict:
    return {
        "group_index": int(menu.group_index),
        "thresholds": menu.thresholds.tolist(),
        "threshold_quantiles": menu.threshold_quantiles.tolist(),
        "threshold_indices": menu.threshold_indices.tolist(),
        "allowances": menu.allowances.tolist(),
        "total_prices": menu.total_prices.tolist(),
        "fit_objective": menu.fit_objective,
        "fit_revenue": menu.fit_revenue,
        "fit_exposure": menu.fit_exposure,
        "fit_expected_excess": menu.fit_expected_excess,
        "fit_expected_load": menu.fit_expected_load,
        "design_violation": menu.design_violation,
        "source": menu.source,
        "no_trade": menu.no_trade,
    }


def _deserialize_group(record: dict) -> ScoreGroupMenu:
    return ScoreGroupMenu(
        group_index=int(record["group_index"]),
        thresholds=np.asarray(record["thresholds"], dtype=float),
        threshold_quantiles=np.asarray(record["threshold_quantiles"], dtype=float),
        threshold_indices=np.asarray(record["threshold_indices"], dtype=int),
        allowances=np.asarray(record["allowances"], dtype=float),
        total_prices=np.asarray(record["total_prices"], dtype=float),
        fit_objective=float(record["fit_objective"]),
        fit_revenue=float(record["fit_revenue"]),
        fit_exposure=float(record["fit_exposure"]),
        fit_expected_excess=float(record["fit_expected_excess"]),
        fit_expected_load=float(record["fit_expected_load"]),
        design_violation=float(record["design_violation"]),
        source=str(record["source"]),
        no_trade=bool(record["no_trade"]),
    )


def _serialize_policy(policy: ScoreTieredMenuPolicy, split, selection_out, search_meta) -> dict:
    fresh_confirmation_seed = search_meta.get("fresh_confirmation_seed")
    return {
        "root_seed": int(split.root_seed),
        "rho": float(search_meta["rho"]),
        "cut_structure": search_meta["selected_structure"],
        "cut_quantiles": policy.cut_quantiles.tolist(),
        "cut_values": policy.cut_values.tolist(),
        "group_menus": [_serialize_group(menu) for menu in policy.group_menus],
        "fit_objective": policy.fit_objective,
        "fit_revenue": policy.fit_revenue,
        "fit_exposure": policy.fit_exposure,
        "fit_expected_excess": policy.fit_expected_excess,
        "design_violation": policy.design_violation,
        "source": policy.source,
        "no_trade": policy.no_trade,
        "policy_hash": policy.policy_hash,
        "effective_tiers": policy.effective_tiers,
        "max_group_tiers": policy.max_group_tiers,
        "fit_hash": split.fit_hash,
        "selection_hash": split.holdout_hash,
        "confirmation_hash": None if fresh_confirmation_seed is not None else split.confirm_hash,
        "planned_confirmation_seed": fresh_confirmation_seed,
        "selection_stats": _stats(selection_out, 6.0, 1.0),
        "search_metadata": search_meta,
    }


def _deserialize_policy(record: dict) -> ScoreTieredMenuPolicy:
    return ScoreTieredMenuPolicy(
        cut_quantiles=np.asarray(record["cut_quantiles"], dtype=float),
        cut_values=np.asarray(record["cut_values"], dtype=float),
        group_menus=tuple(_deserialize_group(x) for x in record["group_menus"]),
        fit_objective=float(record["fit_objective"]),
        fit_revenue=float(record["fit_revenue"]),
        fit_exposure=float(record["fit_exposure"]),
        fit_expected_excess=float(record["fit_expected_excess"]),
        design_violation=float(record["design_violation"]),
        source=str(record["source"]),
        no_trade=bool(record["no_trade"]),
    )


def _posted_to_unconditioned_boundary(
    posted: PostedMenuPolicy,
    fit,
    cfg: ModelConfig,
    gamma: float,
    lam: float,
    omega: float,
) -> ScoreTieredMenuPolicy:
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


def _unconditioned_audit_boundary_candidates(
    fit,
    cfg: ModelConfig,
    gamma: float,
    lam: float,
    omega: float,
    raw: dict,
) -> tuple[list[ScoreTieredMenuPolicy], dict]:
    search = MenuSearchConfig(
        threshold_points=int(raw["threshold_points"]),
        threshold_upper_quantile=float(raw["threshold_upper_quantile"]),
        coarse_allowance_step=float(raw["coarse_allowance_step"]),
        refine_steps=tuple(float(x) for x in raw["refine_steps"]),
        coarse_keep=int(raw["coarse_keep"]),
        fit_finalists=int(raw["fit_finalists"]),
        eps_design=float(raw["epsilon_design"]),
    )
    fixed, _, fixed_meta = fit_fixed_plan_candidates(
        fit, cfg, gamma, lam, MARGIN_ONLY
    )
    one = [fixed_plan_to_menu(policy, fit, cfg) for policy in fixed]
    two, two_meta = fit_strict_menu_candidates(
        fit, cfg, gamma, lam, 2, search
    )
    three, three_meta = fit_strict_menu_candidates(
        fit, cfg, gamma, lam, 3, search
    )
    converted = [
        _posted_to_unconditioned_boundary(policy, fit, cfg, gamma, lam, omega)
        for policy in [*one, *two, *three]
    ]
    metadata = {
        "fit_only": True,
        "uses_holdout_for_construction": False,
        "uses_confirmation": False,
        "candidate_count": len(converted),
        "one_tier_candidate_count": len(one),
        "two_tier_candidate_count": len(two),
        "three_tier_candidate_count": len(three),
        "search": raw,
        "fixed_metadata": fixed_meta,
        "two_tier_metadata": two_meta,
        "three_tier_metadata": three_meta,
    }
    return converted, metadata


def _select_cell(task: dict) -> dict:
    cfg_json = task["config"]
    root_seed = int(task["root_seed"])
    rho = float(task["rho"])
    max_tiers = int(task["max_tiers"])
    cfg = ModelConfig(capacity=float(cfg_json["capacity"]))
    expanded_search = _search(cfg_json["initial_search"], max_tiers=max_tiers)
    legacy_search = _search(cfg_json["legacy_initial_search"], max_tiers=max_tiers)
    gamma = float(cfg_json["gamma"])
    lam = float(cfg_json["lambda"])
    omega = float(cfg_json["omega"])
    split = make_market_splits(
        root_seed, cfg, rho, int(cfg_json["fit_markets"]),
        int(cfg_json["selection_markets"]), int(cfg_json["confirmation_markets"]),
    )
    legacy_candidates: list[ScoreTieredMenuPolicy] = []
    union_candidates: list[ScoreTieredMenuPolicy] = []
    structure_meta: list[dict] = []
    candidate_structure: dict[str, str] = {}
    for structure in cfg_json["cut_structures"]:
        cut_quantiles = np.asarray(structure["quantiles"], dtype=float)
        cut_values = reliability_cut_values(split.fit, cut_quantiles)
        search_outputs = {}
        for label, search in (
            ("legacy", legacy_search),
            ("expanded", expanded_search),
        ):
            libraries = []
            group_metadata = []
            for group_index in range(cut_quantiles.size + 1):
                library, metadata = fit_score_group_menu_candidates(
                    split.fit, cfg, gamma, lam, omega, cut_values,
                    group_index, search,
                )
                libraries.append(library)
                group_metadata.append(metadata)
            joint, joint_metadata = combine_score_group_menus(
                split.fit, cfg, gamma, lam, omega, cut_quantiles, cut_values,
                tuple(libraries), search,
            )
            search_outputs[label] = {
                "joint": joint,
                "group_metadata": group_metadata,
                "joint_metadata": joint_metadata,
            }

        legacy_joint = search_outputs["legacy"]["joint"]
        expanded_joint = search_outputs["expanded"]["joint"]
        union_joint = _unique_policies([*legacy_joint, *expanded_joint])
        legacy_hashes = {policy.policy_hash for policy in legacy_joint}
        union_hashes = {policy.policy_hash for policy in union_joint}
        missing_legacy = sorted(legacy_hashes - union_hashes)
        if missing_legacy:
            raise RuntimeError(
                f"legacy candidate inclusion failed for {structure['name']}: "
                f"{len(missing_legacy)} policies missing"
            )
        for policy in union_joint:
            candidate_structure.setdefault(policy.policy_hash, structure["name"])
        legacy_candidates.extend(legacy_joint)
        union_candidates.extend(union_joint)
        structure_meta.append({
            "name": structure["name"],
            "cut_quantiles": structure["quantiles"],
            "legacy_group_metadata": search_outputs["legacy"]["group_metadata"],
            "legacy_joint_metadata": search_outputs["legacy"]["joint_metadata"],
            "expanded_group_metadata": search_outputs["expanded"]["group_metadata"],
            "expanded_joint_metadata": search_outputs["expanded"]["joint_metadata"],
            "legacy_finalist_count": len(legacy_joint),
            "expanded_finalist_count": len(expanded_joint),
            "overlap_finalist_count": len(
                legacy_hashes & {policy.policy_hash for policy in expanded_joint}
            ),
            "union_finalist_count": len(union_joint),
            "legacy_finalist_set_sha256": _policy_set_digest(legacy_joint),
            "expanded_finalist_set_sha256": _policy_set_digest(expanded_joint),
            "union_finalist_set_sha256": _policy_set_digest(union_joint),
            "legacy_missing_from_union": len(missing_legacy),
            "expanded_adaptive_parent_cap_active": bool(any(
                any(metadata.get("adaptive_parent_cap_active", {}).values())
                for metadata in search_outputs["expanded"]["group_metadata"]
            )),
            "expanded_joint_partial_cap_active": bool(
                search_outputs["expanded"]["joint_metadata"].get(
                    "joint_partial_cap_active", False
                )
            ),
            "expanded_joint_finalist_cap_active": bool(
                search_outputs["expanded"]["joint_metadata"].get(
                    "joint_finalist_cap_active", False
                )
            ),
        })
    boundary_raw = cfg_json.get("unconditioned_audit_boundary")
    if boundary_raw and bool(boundary_raw.get("enabled", False)):
        boundary_candidates, boundary_metadata = _unconditioned_audit_boundary_candidates(
            split.fit, cfg, gamma, lam, omega, boundary_raw
        )
        for policy in boundary_candidates:
            candidate_structure.setdefault(
                policy.policy_hash, "one_group_61_point_audit_boundary"
            )
        legacy_candidates.extend(boundary_candidates)
        union_candidates.extend(boundary_candidates)
        structure_meta.append({
            "name": "one_group_61_point_audit_boundary",
            "cut_quantiles": [],
            "audit_boundary_metadata": boundary_metadata,
            "legacy_finalist_count": len(boundary_candidates),
            "expanded_finalist_count": len(boundary_candidates),
            "overlap_finalist_count": len(boundary_candidates),
            "union_finalist_count": len(boundary_candidates),
            "legacy_finalist_set_sha256": _policy_set_digest(boundary_candidates),
            "expanded_finalist_set_sha256": _policy_set_digest(boundary_candidates),
            "union_finalist_set_sha256": _policy_set_digest(boundary_candidates),
            "legacy_missing_from_union": 0,
            "expanded_adaptive_parent_cap_active": False,
            "expanded_joint_partial_cap_active": False,
            "expanded_joint_finalist_cap_active": False,
        })

    legacy_candidates = _unique_policies(legacy_candidates)
    union_candidates = _unique_policies(union_candidates)
    legacy_selected, legacy_selection_out = select_score_tiered_menu_on_holdout(
        legacy_candidates, split.holdout, cfg, gamma, lam, omega,
        tolerance_fraction=0.0,
    )
    expected_legacy = _legacy_policy_record(cfg_json, root_seed, rho)
    if legacy_selected.policy_hash != expected_legacy["policy_hash"]:
        raise RuntimeError(
            "legacy selected-policy reconstruction mismatch for "
            f"root={root_seed}, rho={rho}: reconstructed="
            f"{legacy_selected.policy_hash}, expected={expected_legacy['policy_hash']}"
        )
    selected, selection_out = select_score_tiered_menu_on_holdout(
        union_candidates, split.holdout, cfg, gamma, lam, omega,
        tolerance_fraction=0.0,
    )
    legacy_selection_J = float(np.mean(legacy_selection_out["objective"]))
    union_selection_J = float(np.mean(selection_out["objective"]))
    if union_selection_J < legacy_selection_J - 1e-12:
        raise RuntimeError(
            "expanded union selection objective fell below the reconstructed "
            f"legacy objective for root={root_seed}, rho={rho}"
        )
    search_meta = {
        "rho": rho,
        "max_tiers": max_tiers,
        "selected_structure": candidate_structure[selected.policy_hash],
        "total_legacy_finalists": len(legacy_candidates),
        "total_union_finalists": len(union_candidates),
        "legacy_candidate_set_sha256": _policy_set_digest(legacy_candidates),
        "union_candidate_set_sha256": _policy_set_digest(union_candidates),
        "legacy_expected_policy_hash": expected_legacy["policy_hash"],
        "legacy_reconstructed_policy_hash": legacy_selected.policy_hash,
        "legacy_reconstruction_pass": True,
        "legacy_selection_J": legacy_selection_J,
        "union_selection_J": union_selection_J,
        "selection_J_nondecrease": union_selection_J - legacy_selection_J,
        "structures": structure_meta,
    }
    fresh_tag = cfg_json.get("fresh_confirmation_tag")
    if fresh_tag:
        search_meta["fresh_confirmation_seed"] = int(deterministic_seed(
            root_seed, f"{fresh_tag}|rho={rho:.17g}"
        ))
    return _serialize_policy(selected, split, selection_out, search_meta)


def _run_selection(cfg_json: dict, max_tiers: int) -> list[dict]:
    tasks = [
        {"config": cfg_json, "root_seed": root, "rho": rho, "max_tiers": max_tiers}
        for root in cfg_json["root_seeds"] for rho in cfg_json["rho"]
    ]
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=int(cfg_json["workers"])) as pool:
        futures = {pool.submit(_select_cell, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            record = future.result()
            records.append(record)
            print(
                f"selected root={task['root_seed']} rho={float(task['rho']):+.1f} "
                f"max_tiers={max_tiers}",
                flush=True,
            )
    return sorted(records, key=lambda x: (x["rho"], x["root_seed"]))


def _active_tier_hit_fraction(records: list[dict], max_tiers: int) -> tuple[float, int]:
    tiers = [
        len(menu["allowances"])
        for record in records for menu in record["group_menus"]
        if not menu["no_trade"]
    ]
    return (
        float(np.mean(np.asarray(tiers) == int(max_tiers))) if tiers else 0.0,
        len(tiers),
    )


def _baseline_row(baseline: pd.DataFrame, root_seed: int, rho: float) -> pd.Series:
    mask = (
        (baseline["root_seed"] == root_seed)
        & np.isclose(baseline["rho"], rho, atol=1e-12, rtol=0.0)
        & np.isclose(baseline["capacity"], 12.0)
        & np.isclose(baseline["lam"], 6.0)
        & np.isclose(baseline["gamma"], 2.0)
        & np.isclose(baseline["omega"], 1.0)
        & (baseline["mechanism"] == "RAAP")
    )
    rows = baseline.loc[mask]
    if len(rows) != 1:
        raise RuntimeError(f"expected one RAAP baseline row; found {len(rows)}")
    return rows.iloc[0]


def _baseline_policy(row: pd.Series) -> OmegaPolicy:
    return OmegaPolicy(
        policy_class="RAAP", kappa=float(row["kappa"]),
        reserve=float(row["reserve"]), reserve_quantile=float(row["reserve_quantile"]),
        quota=np.asarray(json.loads(row["quota_vector"]), dtype=float),
        fit_objective=float(row["fit_J"]), fit_revenue=float(row["fit_R"]),
        fit_exposure=float(row["fit_L"]),
        fit_capacity=float(row["fit_mean_S_over_C"] * row["capacity"]),
        quota_levels=int(row["quota_levels"]),
        positive_upgrades=int(row["positive_increments"]), no_trade=bool(row["no_trade"]),
        fit_exceedance=float(row["fit_O"]),
        fit_exceedance_probability=float(row["fit_violation_rate"]),
        omega=1.0, capacity_limit=12.0,
    )


def _interval(values: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    sem = float(x.std(ddof=1) / np.sqrt(x.size))
    half = float(student_t.ppf(0.975, x.size - 1) * sem)
    return mean, mean - half, mean + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=(
            ROOT / "configs" / "successor"
            / "g2_score_tiered_menu_cap_expansion_v1.json"
        ),
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg_json = _read_json(config_path)
    protocol_path = (ROOT / cfg_json["protocol_lock"]).resolve()
    protocol = _read_json(protocol_path)
    protocol_checks = {
        "config_sha256": _sha256(config_path),
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "core_search_sha256": _sha256(
            ROOT / "code" / "src" / "ecr_raap"
            / "score_tiered_menu_cap_expansion.py"
        ),
        "legacy_policy_reference_sha256": _sha256(
            ROOT / cfg_json["legacy_policy_reference"]
        ),
    }
    for field, observed in protocol_checks.items():
        expected = protocol["locked_hashes"].get(field)
        if expected != observed:
            raise SystemExit(
                f"protocol-lock mismatch for {field}: expected={expected}, "
                f"observed={observed}"
            )
    if protocol.get("execution_authorized") is not True:
        raise SystemExit("protocol lock does not authorize execution")
    output = ROOT / cfg_json["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite nonempty formal directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    initial_max = int(cfg_json["initial_search"]["max_tiers"])
    initial_records = _run_selection(cfg_json, initial_max)
    initial_hit, initial_active = _active_tier_hit_fraction(initial_records, initial_max)
    trigger = float(cfg_json["max_tier_boundary_rule"]["active_group_hit_fraction_trigger"])
    boundary = {
        "initial_max_tiers": initial_max,
        "initial_active_group_menus": initial_active,
        "initial_max_tier_hit_fraction": initial_hit,
        "trigger": trigger,
        "initial_selection_discarded": bool(initial_hit > trigger),
    }
    if initial_hit > trigger:
        boundary.update({"status": "HALT_BEFORE_CONFIRMATION"})
        with (output / "boundary_audit.json").open("w", encoding="utf-8") as handle:
            json.dump(boundary, handle, indent=2, sort_keys=True)
        raise SystemExit(
            "cap-expansion campaign hit the unchanged max-tier boundary; "
            "the locked protocol prohibits expanding the mechanism class"
        )
    else:
        final_max, final_records, final_hit, final_active = (
            initial_max, initial_records, initial_hit, initial_active
        )
    boundary.update({
        "final_max_tiers": final_max,
        "final_active_group_menus": final_active,
        "final_max_tier_hit_fraction": final_hit,
        "status": "PASS_BEFORE_CONFIRMATION",
    })
    with (output / "boundary_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(boundary, handle, indent=2, sort_keys=True)

    frozen = {
        "config_sha256": _sha256(config_path),
        "protocol_lock_sha256": _sha256(protocol_path),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "confirmation_evaluated": False,
        "final_max_tiers": final_max,
        "fresh_confirmation_tag": cfg_json.get("fresh_confirmation_tag"),
        "policies": final_records,
    }
    frozen_path = output / "selected_policies_pre_confirmation.json"
    with frozen_path.open("w", encoding="utf-8") as handle:
        json.dump(frozen, handle, indent=2, sort_keys=True)

    union_rows = []
    for record in final_records:
        for structure in record["search_metadata"]["structures"]:
            union_rows.append({
                "root_seed": record["root_seed"],
                "rho": record["rho"],
                "structure": structure["name"],
                "legacy_finalist_count": structure.get("legacy_finalist_count"),
                "expanded_finalist_count": structure.get("expanded_finalist_count"),
                "overlap_finalist_count": structure.get("overlap_finalist_count"),
                "union_finalist_count": structure.get("union_finalist_count"),
                "legacy_missing_from_union": structure.get("legacy_missing_from_union"),
                "expanded_adaptive_parent_cap_active": structure.get(
                    "expanded_adaptive_parent_cap_active"
                ),
                "expanded_joint_partial_cap_active": structure.get(
                    "expanded_joint_partial_cap_active"
                ),
                "expanded_joint_finalist_cap_active": structure.get(
                    "expanded_joint_finalist_cap_active"
                ),
                "legacy_finalist_set_sha256": structure.get(
                    "legacy_finalist_set_sha256"
                ),
                "expanded_finalist_set_sha256": structure.get(
                    "expanded_finalist_set_sha256"
                ),
                "union_finalist_set_sha256": structure.get(
                    "union_finalist_set_sha256"
                ),
            })
    pd.DataFrame(union_rows).to_csv(
        output / "candidate_union_audit.csv", index=False
    )

    cfg = ModelConfig(capacity=float(cfg_json["capacity"]))
    lam, omega, gamma = (
        float(cfg_json["lambda"]), float(cfg_json["omega"]), float(cfg_json["gamma"])
    )
    baseline_path = ROOT / cfg_json["frozen_baseline_policy_source"]
    baseline = pd.read_csv(baseline_path)
    rows = []
    baseline_gap = 0.0
    fresh_confirmation_mode = bool(cfg_json.get("fresh_confirmation_tag"))
    for record in _read_json(frozen_path)["policies"]:
        root_seed, rho = int(record["root_seed"]), float(record["rho"])
        split = make_market_splits(
            root_seed, cfg, rho, int(cfg_json["fit_markets"]),
            int(cfg_json["selection_markets"]), int(cfg_json["confirmation_markets"]),
        )
        if split.fit_hash != record["fit_hash"] or split.holdout_hash != record["selection_hash"]:
            raise RuntimeError("fit or selection sample changed after menu freeze")
        if fresh_confirmation_mode:
            confirmation_seed = int(record["planned_confirmation_seed"])
            confirm = sample_markets(
                int(cfg_json["confirmation_markets"]), cfg, rho, confirmation_seed
            )
            confirmation_hash = market_sample_hash(confirm)
        else:
            confirmation_seed = int(split.confirm_seed)
            confirm = split.confirm
            confirmation_hash = split.confirm_hash
            if confirmation_hash != record["confirmation_hash"]:
                raise RuntimeError("confirmation hash changed after menu freeze")
        menu = _deserialize_policy(record)
        menu_out = evaluate_score_tiered_menu(
            confirm, cfg, gamma, menu, lam, omega
        )
        menu_stats = _stats(menu_out, lam, omega)
        source = _baseline_row(baseline, root_seed, rho)
        if not fresh_confirmation_mode and str(source["confirm_hash"]) != confirmation_hash:
            raise RuntimeError("baseline and menu confirmation hashes differ")
        raap = _baseline_policy(source)
        raap_out = evaluate_policy_omega(
            prepare_markets(confirm, cfg, raap.kappa, gamma),
            raap, lam, omega=omega, cfg=cfg,
        )
        raap_stats = _stats(raap_out, lam, omega)
        if not fresh_confirmation_mode:
            baseline_gap = max(
                baseline_gap,
                abs(raap_stats["J"] - float(source["confirmation_J"])),
                abs(raap_stats["R"] - float(source["confirmation_R"])),
                abs(raap_stats["L"] - float(source["confirmation_L"])),
                abs(raap_stats["O"] - float(source["confirmation_O"])),
            )
        row = {
            "root_seed": root_seed, "rho": rho,
            "confirmation_seed": confirmation_seed,
            "confirmation_hash": confirmation_hash,
            "policy_hash": menu.policy_hash,
            "cut_structure": record["cut_structure"],
            "cut_quantiles": json.dumps(record["cut_quantiles"]),
            "cut_values": json.dumps(record["cut_values"]),
            "group_tiers": json.dumps([m.effective_tiers for m in menu.group_menus]),
            "effective_tiers": menu.effective_tiers,
            "max_group_tiers": menu.max_group_tiers,
            "design_violation": menu.design_violation,
            "confirmation_violation_ucb": clopper_pearson_upper(
                int(np.asarray(menu_out["exceedance_indicator"]).sum()),
                len(menu_out["exceedance_indicator"]),
            ),
        }
        for mechanism, stats in (("score_tiered_menu", menu_stats), ("RAAP", raap_stats)):
            for field, value in stats.items():
                row[f"{mechanism}_{field}"] = value
        row["raap_minus_score_tiered_J"] = raap_stats["J"] - menu_stats["J"]
        row["raap_minus_score_tiered_pct"] = (
            100.0 * row["raap_minus_score_tiered_J"] / abs(menu_stats["J"])
        )
        rows.append(row)
        print(f"confirmed root={root_seed} rho={rho:+.1f}", flush=True)

    frame = pd.DataFrame(rows).sort_values(["rho", "root_seed"])
    frame.to_csv(output / "formal_seed_level_results.csv", index=False, float_format="%.17g")
    summaries = []
    for rho, group in frame.groupby("rho", sort=True):
        difference = group["raap_minus_score_tiered_J"].to_numpy(dtype=float)
        pct = group["raap_minus_score_tiered_pct"].to_numpy(dtype=float)
        d_mean, d_low, d_high = _interval(difference)
        p_mean, p_low, p_high = _interval(pct)
        summaries.append({
            "rho": float(rho), "n_complete_runs": int(len(group)),
            "mean_raap_minus_score_tiered_J": d_mean,
            "difference_mc_t_interval_low": d_low,
            "difference_mc_t_interval_high": d_high,
            "mean_raap_minus_score_tiered_pct": p_mean,
            "pct_mc_t_interval_low": p_low,
            "pct_mc_t_interval_high": p_high,
            "mean_score_tiered_J": float(group["score_tiered_menu_J"].mean()),
            "mean_RAAP_J": float(group["RAAP_J"].mean()),
            "mean_design_violation": float(group["design_violation"].mean()),
            "mean_confirmation_violation": float(
                group["score_tiered_menu_exceedance_frequency"].mean()
            ),
            "max_confirmation_violation_ucb": float(group["confirmation_violation_ucb"].max()),
            "mean_effective_tiers": float(group["effective_tiers"].mean()),
        })
    pd.DataFrame(summaries).to_csv(
        output / "formal_summary_by_rho.csv", index=False, float_format="%.17g"
    )
    structure_counts = (
        frame.groupby(["rho", "cut_structure"]).size().rename("selected_runs").reset_index()
    )
    structure_counts.to_csv(output / "selected_structure_counts.csv", index=False)
    original_menu_path = ROOT / cfg_json["original_menu_aggregate_source"]
    original_menu = pd.read_csv(original_menu_path)
    original_menu.to_csv(output / "original_menu_aggregate_reference.csv", index=False)
    max_identity = float(frame.filter(regex="objective_identity_max_residual$").max().max())
    audit = {
        "status": "PASS" if baseline_gap <= 1e-10 and max_identity <= 1e-10 else "FAIL",
        "cells": int(len(frame)),
        "config_sha256": _sha256(config_path),
        "selected_policy_file_sha256": _sha256(frozen_path),
        "baseline_policy_source_sha256": _sha256(baseline_path),
        "original_menu_aggregate_source_sha256": _sha256(original_menu_path),
        "selected_policy_file_written_before_confirmation": True,
        "baseline_reproduction_max_gap": None if fresh_confirmation_mode else baseline_gap,
        "baseline_reproduction_comparable": not fresh_confirmation_mode,
        "fresh_confirmation_mode": fresh_confirmation_mode,
        "fresh_confirmation_tag": cfg_json.get("fresh_confirmation_tag"),
        "objective_identity_max_residual": max_identity,
        "final_max_tiers": final_max,
        "final_max_tier_hit_fraction": final_hit,
        "search_claim": "policies located by a specified finite capped search; not a library-wide or unrestricted optimum",
        "legacy_candidate_union_enforced": True,
        "legacy_reconstruction_all_pass": bool(all(
            record["search_metadata"]["legacy_reconstruction_pass"]
            for record in final_records
        )),
        "minimum_selection_J_nondecrease": float(min(
            record["search_metadata"]["selection_J_nondecrease"]
            for record in final_records
        )),
        "candidate_union_audit_sha256": _sha256(
            output / "candidate_union_audit.csv"
        ),
        "expanded_any_configured_cap_active": bool(any(
            structure.get("expanded_adaptive_parent_cap_active", False)
            or structure.get("expanded_joint_partial_cap_active", False)
            or structure.get("expanded_joint_finalist_cap_active", False)
            for record in final_records
            for structure in record["search_metadata"]["structures"]
        )),
    }
    with (output / "formal_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, sort_keys=True)
    receipt = {
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": _sha256(config_path),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
        "status": audit["status"],
    }
    with (output / "run_receipt.json").open("w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)

    code_manifest = {
        "schema": "raap-g2-cap-expansion-run-code-manifest-v1",
        "status": audit["status"],
        "files": {
            str(Path(__file__).resolve().relative_to(ROOT)): _sha256(
                Path(__file__).resolve()
            ),
            "code/src/ecr_raap/score_tiered_menu_cap_expansion.py": _sha256(
                ROOT / "code" / "src" / "ecr_raap"
                / "score_tiered_menu_cap_expansion.py"
            ),
            str(config_path.relative_to(ROOT)): _sha256(config_path),
            str(protocol_path.relative_to(ROOT)): _sha256(protocol_path),
            "selected_policies_pre_confirmation.json": _sha256(frozen_path),
            "candidate_union_audit.csv": _sha256(
                output / "candidate_union_audit.csv"
            ),
            "formal_seed_level_results.csv": _sha256(
                output / "formal_seed_level_results.csv"
            ),
            "formal_summary_by_rho.csv": _sha256(
                output / "formal_summary_by_rho.csv"
            ),
            "formal_audit.json": _sha256(output / "formal_audit.json"),
            "boundary_audit.json": _sha256(output / "boundary_audit.json"),
        },
    }
    with (output / "RUN_CODE_MANIFEST.json").open("w", encoding="utf-8") as handle:
        json.dump(code_manifest, handle, indent=2, sort_keys=True)
    print(json.dumps(audit, indent=2, sort_keys=True))
    if audit["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
