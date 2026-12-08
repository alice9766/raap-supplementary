from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def deserialize_policy(record: dict):
    from ecr_raap.score_tiered_menu_cap_expansion import ScoreGroupMenu, ScoreTieredMenuPolicy

    groups = tuple(
        ScoreGroupMenu(
            group_index=int(group["group_index"]),
            thresholds=np.asarray(group["thresholds"], dtype=float),
            threshold_quantiles=np.asarray(group["threshold_quantiles"], dtype=float),
            threshold_indices=np.asarray(group["threshold_indices"], dtype=int),
            allowances=np.asarray(group["allowances"], dtype=float),
            total_prices=np.asarray(group["total_prices"], dtype=float),
            fit_objective=float(group["fit_objective"]),
            fit_revenue=float(group["fit_revenue"]),
            fit_exposure=float(group["fit_exposure"]),
            fit_expected_excess=float(group["fit_expected_excess"]),
            fit_expected_load=float(group["fit_expected_load"]),
            design_violation=float(group["design_violation"]),
            source=str(group["source"]),
            no_trade=bool(group["no_trade"]),
        )
        for group in record["group_menus"]
    )
    return ScoreTieredMenuPolicy(
        cut_quantiles=np.asarray(record["cut_quantiles"], dtype=float),
        cut_values=np.asarray(record["cut_values"], dtype=float),
        group_menus=groups,
        fit_objective=float(record["fit_objective"]),
        fit_revenue=float(record["fit_revenue"]),
        fit_exposure=float(record["fit_exposure"]),
        fit_expected_excess=float(record["fit_expected_excess"]),
        design_violation=float(record["design_violation"]),
        source=str(record["source"]),
        no_trade=bool(record["no_trade"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.revision_root.resolve()
    package = args.package_root.resolve()
    sys.path.insert(0, str(package / "code" / "src"))

    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.score_tiered_menu_cap_expansion import evaluate_score_tiered_menu
    from ecr_raap.splits import market_sample_hash

    config = json.loads((root / "configs" / "c2_menu_cap_expansion_v1.json").read_text())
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
    rows = []
    max_stat_residual = 0.0
    max_fit_object_residual = 0.0
    max_equal_outcome_residual = 0.0
    changed_hashes = 0

    for path in sorted((root / "results" / "c2" / "stage_first" / "runs").glob("*.json")):
        cell = json.loads(path.read_text())
        fit = sample_markets(
            int(config["samples"]["fit"]),
            cfg,
            float(cell["rho"]),
            int(deterministic_seed(cell["root_seed"], "fit")),
        )
        selection = sample_markets(
            int(config["samples"]["selection"]),
            cfg,
            float(cell["rho"]),
            int(deterministic_seed(cell["root_seed"], "holdout")),
        )
        if market_sample_hash(fit) != cell["fit_hash"]:
            raise AssertionError("fit sample hash mismatch")
        if market_sample_hash(selection) != cell["selection_hash"]:
            raise AssertionError("selection sample hash mismatch")
        outcomes_by_budget = {}
        records = {row["budget_name"]: row for row in cell["selected_records"]}
        for name, record in records.items():
            policy = deserialize_policy(record["selected_policy"])
            if policy.policy_hash != record["selected_policy"]["policy_hash"]:
                raise AssertionError("selected policy hash mismatch")
            fit_out = evaluate_score_tiered_menu(fit, cfg, gamma, policy, lam, omega)
            selection_out = evaluate_score_tiered_menu(
                selection, cfg, gamma, policy, lam, omega
            )
            outcomes_by_budget[name] = selection_out
            observed = {
                "fit_J": float(np.mean(fit_out["objective"])),
                "selection_J": float(np.mean(selection_out["objective"])),
                "selection_R": float(np.mean(selection_out["revenue"])),
                "selection_L": float(np.mean(selection_out["exposure"])),
                "selection_O": float(np.mean(selection_out["exceedance"])),
                "selection_violation_rate": float(
                    np.mean(selection_out["exceedance_indicator"])
                ),
            }
            expected = {
                "fit_J": float(record["fit_stats"]["J"]),
                "selection_J": float(record["selection_stats"]["J"]),
                "selection_R": float(record["selection_stats"]["R"]),
                "selection_L": float(record["selection_stats"]["L"]),
                "selection_O": float(record["selection_stats"]["O"]),
                "selection_violation_rate": float(
                    record["selection_stats"]["violation_rate"]
                ),
            }
            residual = max(abs(observed[key] - expected[key]) for key in observed)
            max_stat_residual = max(max_stat_residual, residual)
            max_fit_object_residual = max(
                max_fit_object_residual,
                abs(observed["fit_J"] - float(policy.fit_objective)),
            )
            rows.append({
                "root_seed": cell["root_seed"],
                "rho": cell["rho"],
                "budget_name": name,
                "policy_hash": policy.policy_hash,
                **observed,
                "saved_stat_max_residual": residual,
                "fit_objective_residual": abs(
                    observed["fit_J"] - float(policy.fit_objective)
                ),
            })
        current = records["current"]["selected_policy"]
        expanded = records["first_expansion"]["selected_policy"]
        if current["policy_hash"] != expanded["policy_hash"]:
            changed_hashes += 1
            left = outcomes_by_budget["current"]
            right = outcomes_by_budget["first_expansion"]
            residual = max(
                float(np.max(np.abs(np.asarray(left[key]) - np.asarray(right[key]))))
                for key in left
            )
            max_equal_outcome_residual = max(max_equal_outcome_residual, residual)

    frame = pd.DataFrame(rows).sort_values(["rho", "root_seed", "budget_name"])
    output = root / "results" / "c2"
    frame.to_csv(
        output / "c2_selected_policy_independent_check.csv",
        index=False,
        float_format="%.17g",
    )
    result = {
        "schema": "raap-c2-independent-check-v1",
        "status": "PASS" if max_stat_residual <= 1e-12 and max_fit_object_residual <= 1e-12 else "FAIL",
        "checked_policy_evaluations": len(frame),
        "changed_policy_hash_cells": changed_hashes,
        "changed_hash_max_per_market_outcome_residual": max_equal_outcome_residual,
        "max_saved_stat_residual": max_stat_residual,
        "max_fit_objective_residual": max_fit_object_residual,
        "confirmation_or_risk_samples_generated": False,
    }
    (output / "c2_independent_check.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
