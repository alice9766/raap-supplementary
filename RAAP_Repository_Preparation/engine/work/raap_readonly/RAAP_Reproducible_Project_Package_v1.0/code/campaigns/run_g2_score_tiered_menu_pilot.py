"""Low-cost integration pilot for the shared-capacity score-tiered menu."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.config import ModelConfig
from ecr_raap.score_tiered_menu import (
    ScoreTieredMenuPolicy,
    ScoreTieredSearchConfig,
    combine_score_group_menus,
    evaluate_score_tiered_menu,
    fit_score_group_menu_candidates,
    reliability_cut_values,
    select_score_tiered_menu_on_holdout,
)
from ecr_raap.splits import make_market_splits


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _serialize(policy: ScoreTieredMenuPolicy, root_seed: int, rho: float, split) -> dict:
    return {
        "root_seed": int(root_seed),
        "rho": float(rho),
        "cut_quantiles": policy.cut_quantiles.tolist(),
        "cut_values": policy.cut_values.tolist(),
        "fit_objective": policy.fit_objective,
        "fit_revenue": policy.fit_revenue,
        "fit_exposure": policy.fit_exposure,
        "fit_expected_excess": policy.fit_expected_excess,
        "design_violation": policy.design_violation,
        "source": policy.source,
        "policy_hash": policy.policy_hash,
        "effective_tiers": policy.effective_tiers,
        "max_group_tiers": policy.max_group_tiers,
        "fit_hash": split.fit_hash,
        "selection_hash": split.holdout_hash,
        "confirmation_hash": split.confirm_hash,
        "group_menus": [
            {
                "group_index": menu.group_index,
                "thresholds": menu.thresholds.tolist(),
                "threshold_quantiles": menu.threshold_quantiles.tolist(),
                "allowances": menu.allowances.tolist(),
                "total_prices": menu.total_prices.tolist(),
                "effective_tiers": menu.effective_tiers,
                "source": menu.source,
                "no_trade": menu.no_trade,
            }
            for menu in policy.group_menus
        ],
    }


def _stats(out: dict[str, np.ndarray], lam: float, omega: float) -> dict[str, float]:
    revenue = np.asarray(out["revenue"], dtype=float)
    exposure = np.asarray(out["exposure"], dtype=float)
    objective = np.asarray(out["objective"], dtype=float)
    excess = np.asarray(out["exceedance"], dtype=float)
    realized = np.asarray(out["realized_quota"], dtype=float)
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "O": float(excess.mean()),
        "exceedance_frequency": float(np.mean(out["exceedance_indicator"])),
        "mean_realized_quota": float(realized.mean()),
        "mean_admission": float(np.mean(out["admission_count"])),
        "objective_identity_max_residual": float(np.max(np.abs(
            objective - (revenue - lam * exposure - omega * excess)
        ))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs" / "successor" / "g2_score_tiered_menu_pilot.json",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg_json = _read_json(config_path)
    output = ROOT / cfg_json["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite nonempty pilot directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    cfg = ModelConfig(capacity=float(cfg_json["capacity"]))
    raw_search = cfg_json["search"]
    search = ScoreTieredSearchConfig(
        threshold_points=int(raw_search["threshold_points"]),
        threshold_upper_quantile=float(raw_search["threshold_upper_quantile"]),
        max_tiers=int(raw_search["max_tiers"]),
        exhaustive_tiers=int(raw_search["exhaustive_tiers"]),
        adaptive_parent_keep=int(raw_search["adaptive_parent_keep"]),
        coarse_allowance_step=float(raw_search["coarse_allowance_step"]),
        refine_steps=tuple(float(x) for x in raw_search["refine_steps"]),
        load_bins=int(raw_search["load_bins"]),
        coarse_keep_per_load_bin=int(raw_search["coarse_keep_per_load_bin"]),
        coarse_global_keep_per_tier=int(raw_search["coarse_global_keep_per_tier"]),
        group_finalists=int(raw_search["group_finalists"]),
        joint_partial_keep=int(raw_search["joint_partial_keep"]),
        joint_finalists=int(raw_search["joint_finalists"]),
        eps_design=float(raw_search["epsilon_design"]),
    )
    gamma = float(cfg_json["gamma"])
    lam = float(cfg_json["lambda"])
    omega = float(cfg_json["omega"])
    selected_records: list[dict] = []
    result_rows: list[dict] = []
    search_audit: list[dict] = []

    # Selection stage: confirmation outcomes are not evaluated in this loop.
    selected_objects: list[tuple[int, float, object, ScoreTieredMenuPolicy, dict]] = []
    for root_seed in cfg_json["root_seeds"]:
        for rho in cfg_json["rho"]:
            split = make_market_splits(
                int(root_seed), cfg, float(rho),
                int(cfg_json["fit_markets"]),
                int(cfg_json["selection_markets"]),
                int(cfg_json["confirmation_markets"]),
            )
            all_candidates: list[ScoreTieredMenuPolicy] = []
            for structure in cfg_json["cut_structures"]:
                cut_quantiles = np.asarray(structure["quantiles"], dtype=float)
                cut_values = reliability_cut_values(split.fit, cut_quantiles)
                libraries = []
                group_meta = []
                for group_index in range(cut_quantiles.size + 1):
                    library, metadata = fit_score_group_menu_candidates(
                        split.fit, cfg, gamma, lam, omega, cut_values,
                        group_index, search,
                    )
                    libraries.append(library)
                    group_meta.append(metadata)
                joint, joint_meta = combine_score_group_menus(
                    split.fit, cfg, gamma, lam, omega, cut_quantiles,
                    cut_values, tuple(libraries), search,
                )
                all_candidates.extend(joint)
                search_audit.append({
                    "root_seed": int(root_seed),
                    "rho": float(rho),
                    "structure": structure["name"],
                    "cut_quantiles": structure["quantiles"],
                    "group_metadata": group_meta,
                    "joint_metadata": joint_meta,
                })
            selected, selection_out = select_score_tiered_menu_on_holdout(
                all_candidates, split.holdout, cfg, gamma, lam, omega,
                tolerance_fraction=0.0,
            )
            selected_records.append(_serialize(selected, int(root_seed), float(rho), split))
            selected_objects.append((int(root_seed), float(rho), split, selected, selection_out))
            print(
                f"selected root={int(root_seed)} rho={float(rho):+.1f} "
                f"candidates={len(all_candidates)}",
                flush=True,
            )

    frozen_path = output / "selected_policies_pre_confirmation.json"
    with frozen_path.open("w", encoding="utf-8") as handle:
        json.dump(selected_records, handle, indent=2, sort_keys=True)

    # Confirmation stage starts after every policy is frozen.
    for root_seed, rho, split, selected, selection_out in selected_objects:
        confirm_out = evaluate_score_tiered_menu(
            split.confirm, cfg, gamma, selected, lam, omega
        )
        row = {
            "root_seed": root_seed,
            "rho": rho,
            "policy_hash": selected.policy_hash,
            "cut_quantiles": json.dumps(selected.cut_quantiles.tolist()),
            "cut_values": json.dumps(selected.cut_values.tolist()),
            "effective_tiers": selected.effective_tiers,
            "max_group_tiers": selected.max_group_tiers,
            "group_tiers": json.dumps([
                menu.effective_tiers for menu in selected.group_menus
            ]),
            "design_violation": selected.design_violation,
        }
        for prefix, outcomes in (("selection", selection_out), ("confirmation", confirm_out)):
            for key, value in _stats(outcomes, lam, omega).items():
                row[f"{prefix}_{key}"] = value
        result_rows.append(row)
        print(f"confirmed root={root_seed} rho={rho:+.1f}", flush=True)

    frame = pd.DataFrame(result_rows).sort_values(["rho", "root_seed"])
    frame.to_csv(output / "pilot_seed_level_results.csv", index=False, float_format="%.17g")
    with (output / "search_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(search_audit, handle, indent=2, sort_keys=True)
    active_tiers = []
    for record in selected_records:
        active_tiers.extend([
            int(menu["effective_tiers"])
            for menu in record["group_menus"] if int(menu["effective_tiers"]) > 0
        ])
    hit_fraction = float(np.mean(np.asarray(active_tiers) == search.max_tiers)) if active_tiers else 0.0
    trigger = float(cfg_json["max_tier_boundary_rule"]["active_group_hit_fraction_trigger"])
    max_residual = float(frame.filter(regex="objective_identity_max_residual$").max().max())
    summary = {
        "status": "PASS" if max_residual <= 1e-10 else "FAIL",
        "cells": int(len(frame)),
        "active_group_menus": int(len(active_tiers)),
        "max_tiers": int(search.max_tiers),
        "max_tier_hit_fraction": hit_fraction,
        "max_tier_trigger": trigger,
        "formal_max_tiers_must_expand_to_5": bool(hit_fraction > trigger),
        "objective_identity_max_residual": max_residual,
        "config_sha256": _sha256(config_path),
        "selected_policy_file_sha256": _sha256(frozen_path),
        "selected_policy_file_written_before_confirmation": True,
        "manuscript_reporting_allowed": False,
    }
    with (output / "pilot_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    receipt = {
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": _sha256(config_path),
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "status": summary["status"],
    }
    with (output / "run_receipt.json").open("w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
