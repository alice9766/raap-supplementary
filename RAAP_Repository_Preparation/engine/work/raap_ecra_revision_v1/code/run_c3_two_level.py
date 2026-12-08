from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys


CLASS_ORDER = ("one_level", "up_to_two_levels", "full_raap")


def _load_parent_policy(row, cfg, policy_class: str):
    import numpy as np
    from ecr_raap.optimize_omega import OmegaPolicy

    quota = np.asarray(json.loads(row.quota_vector), dtype=float)
    return OmegaPolicy(
        policy_class=str(policy_class),
        kappa=float(round(float(row.kappa), 12)),
        reserve=float(row.reserve),
        reserve_quantile=float(row.reserve_quantile),
        quota=quota,
        fit_objective=float(row.fit_J),
        fit_revenue=float(row.fit_R),
        fit_exposure=float(row.fit_L),
        fit_capacity=float(row.fit_admission_count),
        quota_levels=int(row.quota_levels),
        positive_upgrades=max(0, int(row.quota_levels) - 1),
        no_trade=False,
        fit_exceedance=float(row.fit_O),
        fit_exceedance_probability=float(row.fit_violation_rate),
        omega=1.0,
        capacity_limit=float(cfg.capacity),
    )


def _selection_mean(outcomes: dict) -> float:
    import numpy as np

    return float(np.asarray(outcomes["objective"], dtype=float).mean())


def _fit_by_reserve(policies: list) -> dict[float, object]:
    return {
        round(float(policy.reserve), 13): policy
        for policy in policies
        if not policy.no_trade
    }


def _fixed_coordinate_nesting(one: list, two: list, full: list) -> tuple[float, float, int]:
    one_map = _fit_by_reserve(one)
    two_map = _fit_by_reserve(two)
    full_map = _fit_by_reserve(full)
    common = sorted(set(one_map) & set(two_map) & set(full_map))
    if not common:
        return float("nan"), float("nan"), 0
    gap21 = [
        float(two_map[key].fit_objective - one_map[key].fit_objective)
        for key in common
    ]
    gap32 = [
        float(full_map[key].fit_objective - two_map[key].fit_objective)
        for key in common
    ]
    return min(gap21), min(gap32), len(common)


def run_group(task: dict) -> str:
    import numpy as np
    import pandas as pd

    revision_root = Path(task["revision_root"])
    package_root = Path(task["package_root"])
    sys.path.insert(0, str(package_root / "code" / "src"))
    sys.path.insert(0, str(revision_root / "code"))

    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.optimize_omega import (
        candidates_for_table_omega,
        select_on_holdout_omega,
        top_candidates_omega,
    )
    from ecr_raap.sla_admission import MARGIN_ONLY
    from ecr_raap.splits import market_sample_hash
    from run_c1_search_refinement import (
        _copy_rank_policy,
        _dedupe,
        _rank_result_row,
        rho_tag,
    )
    from search_grid_refinement import (
        build_refined_threshold_grid,
        estimate_coefficients_on_grid,
    )
    from two_level_candidates import candidates_for_table_two_level
    from two_level_solver import break_rank_from_quota

    config = task["config"]
    base_config = task["base_config"]
    model = base_config["model"]
    root_seed = int(task["root_seed"])
    rho = float(task["rho"])
    gamma = float(model["gamma"])
    liability_price = float(model["lambda"])
    omega = float(model["omega"])
    cfg = ModelConfig(
        n_buyers=int(model["n_buyers"]),
        capacity=float(model["capacity"]),
        quota_floor=float(model["quota_floor"]),
        quota_cap=float(model["quota_cap"]),
    )

    checkpoint = (
        revision_root / "results" / "c3" / "runs"
        / f"root_{root_seed}_rho_{rho_tag(rho)}.csv"
    )
    if checkpoint.is_file():
        existing = pd.read_csv(checkpoint)
        if (
            len(existing) == 3
            and set(existing["search_version"]) == {config["search_version"]}
            and set(existing["mechanism"]) == set(CLASS_ORDER)
            and set(existing["protocol_sha256"]) == {task["protocol_sha256"]}
        ):
            return str(checkpoint)

    parent_all = pd.read_csv(
        revision_root / "results" / "c1" / "c1_refined121_seed_policy_results.csv"
    )
    parent = parent_all[
        (parent_all["root_seed"] == root_seed)
        & np.isclose(parent_all["rho"], rho)
        & (parent_all["search_version"] == config["parent_search_version"])
        & parent_all["mechanism"].isin(["RAAP", "reputation_uniform"])
    ].copy()
    if len(parent) != 2:
        raise AssertionError("one complete C1 full/uniform parent pair is required")
    parent_rows = {row.mechanism: row for row in parent.itertuples(index=False)}
    parent_one = _load_parent_policy(parent_rows["reputation_uniform"], cfg, "one_level")
    parent_full = _load_parent_policy(parent_rows["RAAP"], cfg, "full_raap")

    fit_seed = int(deterministic_seed(root_seed, "fit"))
    selection_seed = int(deterministic_seed(root_seed, "holdout"))
    fit = sample_markets(int(base_config["samples"]["fit"]), cfg, rho, fit_seed)
    selection = sample_markets(
        int(base_config["samples"]["selection"]), cfg, rho, selection_seed
    )
    fit_hash = market_sample_hash(fit)
    selection_hash = market_sample_hash(selection)
    if set(parent["fit_hash"]) != {fit_hash} or set(parent["selection_hash"]) != {selection_hash}:
        raise AssertionError("C3 did not reconstruct the frozen C1 fit/selection samples")

    kappas = tuple(
        float(round(value, 12))
        for value in np.linspace(
            float(config["kappa_min"]),
            float(config["kappa_max"]),
            int(config["kappa_points"]),
        )
    )
    fit_prepared = {k: prepare_markets(fit, cfg, k, gamma) for k in kappas}
    selection_prepared = {k: prepare_markets(selection, cfg, k, gamma) for k in kappas}

    grids = {}
    tables = {}
    per_kappa = {name: [] for name in CLASS_ORDER}
    candidate_counts = {name: 0 for name in CLASS_ORDER}
    fit_gap21_min = float("inf")
    fit_gap32_min = float("inf")
    fixed_coordinate_count = 0
    selection_gap21_min = float("inf")
    selection_gap32_min = float("inf")
    top_count = int(config["top_thresholds_per_kappa"])

    for kappa in kappas:
        grid = build_refined_threshold_grid(
            fit_prepared[kappa].sorted_scores,
            n_buyers=cfg.n_buyers,
            eps_design=float(model["eps_design"]),
            refined_points=int(config["threshold_quantile_points"]),
            legacy_points=int(config["legacy_threshold_quantile_points"]),
            upper_quantile=float(config["threshold_quantile_upper"]),
            include_switches=bool(config["include_binomial_switch_quantiles"]),
        )
        table = estimate_coefficients_on_grid(
            fit_prepared[kappa], grid, sla=MARGIN_ONLY
        )
        grids[kappa] = grid
        tables[kappa] = table

        one_raw = candidates_for_table_omega(
            table, kappa, liability_price, cfg, False, "one_level", omega=omega
        )
        two_raw = candidates_for_table_two_level(
            table, kappa, liability_price, cfg, "up_to_two_levels", omega=omega
        )
        full_raw = candidates_for_table_omega(
            table, kappa, liability_price, cfg, True, "full_raap", omega=omega
        )
        gap21, gap32, compared = _fixed_coordinate_nesting(one_raw, two_raw, full_raw)
        if compared:
            fit_gap21_min = min(fit_gap21_min, gap21)
            fit_gap32_min = min(fit_gap32_min, gap32)
            fixed_coordinate_count += compared
        if gap21 < -2e-8 or gap32 < -2e-8:
            raise AssertionError(
                f"fixed-coordinate class nesting failed at kappa={kappa}: "
                f"D21={gap21}, D32={gap32}"
            )

        one_pool = _dedupe(top_candidates_omega(one_raw, top_count))
        if np.isclose(kappa, parent_one.kappa, atol=1e-12, rtol=0.0):
            one_pool = _dedupe(one_pool + [parent_one])
        two_pool = _dedupe(top_candidates_omega(two_raw, top_count) + one_pool)
        full_pool = _dedupe(top_candidates_omega(full_raw, top_count) + two_pool)
        if np.isclose(kappa, parent_full.kappa, atol=1e-12, rtol=0.0):
            full_pool = _dedupe(full_pool + [parent_full])

        one_policy, one_out = select_on_holdout_omega(
            one_pool, selection_prepared, liability_price,
            omega=omega, cfg=cfg, tolerance_fraction=0.0,
        )
        two_policy, two_out = select_on_holdout_omega(
            two_pool, selection_prepared, liability_price,
            omega=omega, cfg=cfg, tolerance_fraction=0.0,
        )
        full_policy, full_out = select_on_holdout_omega(
            full_pool, selection_prepared, liability_price,
            omega=omega, cfg=cfg, tolerance_fraction=0.0,
        )
        value_one = _selection_mean(one_out)
        value_two = _selection_mean(two_out)
        value_full = _selection_mean(full_out)
        selection_gap21_min = min(selection_gap21_min, value_two - value_one)
        selection_gap32_min = min(selection_gap32_min, value_full - value_two)
        if value_two + 1e-9 < value_one or value_full + 1e-9 < value_two:
            raise AssertionError(f"selection-library nesting failed at kappa={kappa}")

        per_kappa["one_level"].append(one_policy)
        per_kappa["up_to_two_levels"].append(two_policy)
        per_kappa["full_raap"].append(full_policy)
        candidate_counts["one_level"] += len(one_pool)
        candidate_counts["up_to_two_levels"] += len(two_pool)
        candidate_counts["full_raap"] += len(full_pool)

    one_global = _dedupe(per_kappa["one_level"] + [parent_one])
    two_global = _dedupe(per_kappa["up_to_two_levels"] + one_global)
    full_global = _dedupe(per_kappa["full_raap"] + two_global + [parent_full])
    global_pools = {
        "one_level": one_global,
        "up_to_two_levels": two_global,
        "full_raap": full_global,
    }
    selected = {}
    holdouts = {}
    for name in CLASS_ORDER:
        selected[name], holdouts[name] = select_on_holdout_omega(
            global_pools[name], selection_prepared, liability_price,
            omega=omega, cfg=cfg, tolerance_fraction=0.0,
        )
        selected[name] = _copy_rank_policy(selected[name], name)

    selected_values = {name: _selection_mean(holdouts[name]) for name in CLASS_ORDER}
    if selected_values["up_to_two_levels"] + 1e-9 < selected_values["one_level"]:
        raise AssertionError("global one-to-two selection nesting failed")
    if selected_values["full_raap"] + 1e-9 < selected_values["up_to_two_levels"]:
        raise AssertionError("global two-to-full selection nesting failed")
    if selected_values["one_level"] + 1e-9 < float(parent_rows["reputation_uniform"].selection_J):
        raise AssertionError("C1 one-level parent was not preserved")
    if selected_values["full_raap"] + 1e-9 < float(parent_rows["RAAP"].selection_J):
        raise AssertionError("C1 full parent was not preserved")

    rows = []
    class_rank = {name: index + 1 for index, name in enumerate(CLASS_ORDER)}
    parent_value = {
        "one_level": float(parent_rows["reputation_uniform"].selection_J),
        "up_to_two_levels": float("nan"),
        "full_raap": float(parent_rows["RAAP"].selection_J),
    }
    for name in CLASS_ORDER:
        policy = selected[name]
        row = _rank_result_row(
            root_seed=root_seed,
            rho=rho,
            search_version=config["search_version"],
            mechanism=name,
            policy=policy,
            table=tables[float(policy.kappa)],
            fit_prepared=fit_prepared,
            selection_outcomes=holdouts[name],
            fit_hash=fit_hash,
            selection_hash=selection_hash,
            cfg=cfg,
            liability_price=liability_price,
            omega=omega,
            grid_origin=grids[float(policy.kappa)].origin_for(float(policy.reserve)),
            candidate_count=candidate_counts[name],
            protocol_sha256=task["protocol_sha256"],
        )
        quota = np.asarray(policy.quota, dtype=float)
        row.update({
            "class_rank": class_rank[name],
            "selected_break_rank": break_rank_from_quota(quota),
            "selected_high_quota": float(quota[0]),
            "selected_low_quota": float(quota[-1]),
            "global_candidate_count": int(len(global_pools[name])),
            "fixed_coordinate_fit_D21_min": float(fit_gap21_min),
            "fixed_coordinate_fit_D32_min": float(fit_gap32_min),
            "fixed_coordinate_comparisons": int(fixed_coordinate_count),
            "per_kappa_selection_D21_min": float(selection_gap21_min),
            "per_kappa_selection_D32_min": float(selection_gap32_min),
            "c1_parent_selection_J": parent_value[name],
            "c1_parent_selection_change": (
                float(selected_values[name] - parent_value[name])
                if np.isfinite(parent_value[name]) else float("nan")
            ),
            "fit_seed": fit_seed,
            "selection_seed": selection_seed,
        })
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values("class_rank")
    if frame["fit_objective_identity_residual"].max() > 1e-10:
        raise AssertionError("fit objective identity failed")
    if frame["selection_objective_identity_residual"].max() > 1e-10:
        raise AssertionError("selection objective identity failed")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(checkpoint, index=False, float_format="%.17g")
    return str(checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--root", type=int, action="append")
    parser.add_argument("--rho", type=float, action="append")
    args = parser.parse_args()

    root = args.revision_root.resolve()
    package_root = args.package_root.resolve()
    sys.path.insert(0, str(root / "code"))
    from run_c1_search_refinement import rho_tag, sha256_file

    config = json.loads((root / "configs" / "c3_two_level_v1.json").read_text())
    base_config = json.loads((root / "configs" / "c1_search_refinement_v1.json").read_text())
    lock_path = root / "protocol" / "C3_PROTOCOL_LOCK.json"
    lock = json.loads(lock_path.read_text())
    if lock["status"] != "LOCKED_BEFORE_C3_RESULTS":
        raise AssertionError("C3 protocol is not locked")
    for relative, expected in lock["locked_file_hashes"].items():
        path = package_root / relative[len("source_package/"):] if relative.startswith("source_package/") else root / relative
        if sha256_file(path) != expected:
            raise AssertionError(f"locked file changed: {relative}")
    protocol_sha256 = sha256_file(lock_path)

    roots = tuple(args.root or base_config["root_seeds"])
    rhos = tuple(args.rho or base_config["rho_values"])
    tasks = [{
        "revision_root": str(root),
        "package_root": str(package_root),
        "root_seed": int(seed),
        "rho": float(rho),
        "config": config,
        "base_config": base_config,
        "protocol_sha256": protocol_sha256,
    } for seed in roots for rho in rhos]

    if int(args.workers) == 1:
        for task in tasks:
            run_group(task)
            print(f"done root={task['root_seed']} rho={task['rho']:+.1f}", flush=True)
    else:
        errors = []
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            futures = {pool.submit(run_group, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    future.result()
                    print(f"done root={task['root_seed']} rho={task['rho']:+.1f}", flush=True)
                except Exception as error:
                    errors.append((task, repr(error)))
                    print(
                        f"FAILED root={task['root_seed']} rho={task['rho']:+.1f}: {error!r}",
                        flush=True,
                    )
        if errors:
            raise RuntimeError(errors)

    paths = [
        root / "results" / "c3" / "runs"
        / f"root_{int(seed)}_rho_{rho_tag(float(rho))}.csv"
        for seed in roots for rho in rhos
    ]
    import pandas as pd

    combined = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    combined = combined.sort_values(["rho", "root_seed", "class_rank"]).reset_index(drop=True)
    output = root / "results" / "c3" / "c3_seed_policy_results.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False, float_format="%.17g")
    print(json.dumps({"groups": len(paths), "rows": len(combined), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
