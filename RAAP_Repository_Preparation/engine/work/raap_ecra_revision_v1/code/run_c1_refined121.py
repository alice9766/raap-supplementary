from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys


def _load_rank_policy(row, cfg):
    import numpy as np
    from ecr_raap.optimize_omega import OmegaPolicy

    quota = np.asarray(json.loads(row.quota_vector), dtype=float)
    return OmegaPolicy(
        policy_class=str(row.mechanism),
        kappa=float(round(float(row.kappa), 12)),
        reserve=float(row.reserve),
        reserve_quantile=float(row.reserve_quantile),
        quota=quota,
        fit_objective=float(row.fit_J),
        fit_revenue=float(row.fit_R),
        fit_exposure=float(row.fit_L),
        fit_capacity=0.0,
        quota_levels=int(row.quota_levels),
        positive_upgrades=max(0, int(row.quota_levels) - 1),
        no_trade=False,
        fit_exceedance=float(row.fit_O),
        fit_exceedance_probability=float(row.fit_violation_rate),
        omega=1.0,
        capacity_limit=float(cfg.capacity),
    )


def _load_posted_policy(row):
    from ecr_raap.baseline_fixed_plan import FixedPlanPolicy

    quota = float(json.loads(row.quota_vector)[0])
    return FixedPlanPolicy(
        price=float(row.posted_price),
        quota=quota,
        k_eps_fit=int(row.k_eps_fit),
        fit_objective=float(row.fit_J),
        fit_revenue=float(row.fit_R),
        fit_exposure=float(row.fit_L),
        price_quantile=float(row.posted_price_quantile),
        no_trade=False,
    )


def run_group(task: dict) -> str:
    import numpy as np
    import pandas as pd

    revision_root = Path(task["revision_root"])
    package_root = Path(task["package_root"])
    sys.path.insert(0, str(package_root / "code" / "src"))
    sys.path.insert(0, str(revision_root / "code"))

    from ecr_raap.baselines_omega import (
        fit_fixed_plan_candidates_omega_grid,
        select_fixed_plan_on_holdout_omega,
    )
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
        _posted_result_row,
        _rank_result_row,
        rho_tag,
    )
    from search_grid_refinement import (
        build_refined_threshold_grid,
        estimate_coefficients_on_grid,
        fixed_plan_grid_from_refined,
    )

    config = task["config"]
    base_config = task["base_config"]
    model = base_config["model"]
    root_seed = int(task["root_seed"])
    rho = float(task["rho"])
    gamma = float(model["gamma"])
    liability_price = float(model["lambda"])
    omega = float(model["omega"])
    cfg = ModelConfig(capacity=float(model["capacity"]))

    checkpoint = (
        revision_root / "results" / "c1" / "runs121"
        / f"root_{root_seed}_rho_{rho_tag(rho)}.csv"
    )
    if checkpoint.is_file():
        existing = pd.read_csv(checkpoint)
        if (
            len(existing) == 4
            and set(existing["search_version"]) == {"refined121_switch"}
            and set(existing["protocol_sha256"]) == {task["protocol_sha256"]}
        ):
            return str(checkpoint)

    parent_all = pd.read_csv(
        revision_root / "results" / "c1" / "c1_seed_policy_results.csv"
    )
    parent = parent_all[
        (parent_all["root_seed"] == root_seed)
        & np.isclose(parent_all["rho"], rho)
        & (parent_all["search_version"] == config["parent_search_version"])
    ].copy()
    if len(parent) != 4:
        raise AssertionError("one complete four-policy parent group is required")
    parent_rows = {row.mechanism: row for row in parent.itertuples(index=False)}
    parent_rank = {
        name: _load_rank_policy(parent_rows[name], cfg)
        for name in ("RAAP", "rank_allowance", "reputation_uniform")
    }
    parent_posted = _load_posted_policy(parent_rows["posted_price"])

    fit_seed = int(deterministic_seed(root_seed, "fit"))
    selection_seed = int(deterministic_seed(root_seed, "holdout"))
    fit = sample_markets(int(base_config["samples"]["fit"]), cfg, rho, fit_seed)
    selection = sample_markets(
        int(base_config["samples"]["selection"]), cfg, rho, selection_seed
    )
    fit_hash = market_sample_hash(fit)
    selection_hash = market_sample_hash(selection)

    parent_kappas = {
        float(round(value, 12)) for value in np.linspace(
            float(config["kappa_min"]), float(config["kappa_max"]), 61
        )
    }
    kappas = tuple(sorted(parent_kappas | {
        float(round(value, 12)) for value in np.linspace(
            float(config["kappa_min"]),
            float(config["kappa_max"]),
            int(config["kappa_points"]),
        )
    }))
    fit_prepared = {k: prepare_markets(fit, cfg, k, gamma) for k in kappas}
    selection_prepared = {
        k: prepare_markets(selection, cfg, k, gamma) for k in kappas
    }
    grids = {}
    tables = {}
    per_kappa_raap = []
    per_kappa_uniform = []
    rank_pool = None
    raap_candidate_count = 0
    uniform_candidate_count = 0
    rank_candidate_count = 0

    for kappa in kappas:
        grid = build_refined_threshold_grid(
            fit_prepared[kappa].sorted_scores,
            n_buyers=cfg.n_buyers,
            eps_design=float(model["eps_design"]),
            refined_points=int(config["threshold_quantile_points"]),
            legacy_points=int(config["parent_threshold_quantile_points"]),
            upper_quantile=float(config["threshold_quantile_upper"]),
            include_switches=bool(config["include_binomial_switch_quantiles"]),
        )
        table = estimate_coefficients_on_grid(fit_prepared[kappa], grid, sla=MARGIN_ONLY)
        grids[kappa] = grid
        tables[kappa] = table
        tiered = top_candidates_omega(
            candidates_for_table_omega(
                table, kappa, liability_price, cfg, True, "RAAP", omega=omega
            ),
            int(config["top_thresholds_per_kappa"]),
        )
        uniform = top_candidates_omega(
            candidates_for_table_omega(
                table, kappa, liability_price, cfg, False,
                "reputation_uniform", omega=omega,
            ),
            int(config["top_thresholds_per_kappa"]),
        )
        if np.isclose(kappa, parent_rank["RAAP"].kappa, atol=1e-12, rtol=0.0):
            tiered.append(parent_rank["RAAP"])
        if np.isclose(kappa, parent_rank["rank_allowance"].kappa, atol=1e-12, rtol=0.0):
            tiered.append(parent_rank["rank_allowance"])
        if np.isclose(kappa, parent_rank["reputation_uniform"].kappa, atol=1e-12, rtol=0.0):
            uniform.append(parent_rank["reputation_uniform"])
        tiered = _dedupe(tiered)
        uniform = _dedupe(uniform)
        raap_pool = _dedupe(tiered + uniform)
        raap_at_kappa, _ = select_on_holdout_omega(
            raap_pool, selection_prepared, liability_price,
            omega=omega, cfg=cfg, tolerance_fraction=0.0,
        )
        uniform_at_kappa, _ = select_on_holdout_omega(
            uniform, selection_prepared, liability_price,
            omega=omega, cfg=cfg, tolerance_fraction=0.0,
        )
        per_kappa_raap.append(raap_at_kappa)
        per_kappa_uniform.append(uniform_at_kappa)
        raap_candidate_count += len(raap_pool)
        uniform_candidate_count += len(uniform)
        if kappa == 0.0:
            rank_pool = tiered
            rank_candidate_count = len(tiered)

    raap_global = _dedupe(
        per_kappa_raap
        + [parent_rank["RAAP"], parent_rank["rank_allowance"], parent_rank["reputation_uniform"]]
    )
    uniform_global = _dedupe(
        per_kappa_uniform + [parent_rank["reputation_uniform"]]
    )
    if rank_pool is None:
        raise AssertionError("rank pool missing")
    rank_global = _dedupe(rank_pool + [parent_rank["rank_allowance"]])
    selected_raap, out_raap = select_on_holdout_omega(
        raap_global, selection_prepared, liability_price,
        omega=omega, cfg=cfg, tolerance_fraction=0.0,
    )
    selected_uniform, out_uniform = select_on_holdout_omega(
        uniform_global, selection_prepared, liability_price,
        omega=omega, cfg=cfg, tolerance_fraction=0.0,
    )
    selected_rank, out_rank = select_on_holdout_omega(
        rank_global, selection_prepared, liability_price,
        omega=omega, cfg=cfg, tolerance_fraction=0.0,
    )
    selected = {
        "RAAP": _copy_rank_policy(selected_raap, "RAAP"),
        "rank_allowance": _copy_rank_policy(selected_rank, "rank_allowance"),
        "reputation_uniform": _copy_rank_policy(selected_uniform, "reputation_uniform"),
    }
    holdouts = {
        "RAAP": out_raap,
        "rank_allowance": out_rank,
        "reputation_uniform": out_uniform,
    }
    counts = {
        "RAAP": raap_candidate_count,
        "rank_allowance": rank_candidate_count,
        "reputation_uniform": uniform_candidate_count,
    }
    for name in selected:
        if float(holdouts[name]["objective"].mean()) + 1e-9 < float(
            parent_rows[name].selection_J
        ):
            raise AssertionError(f"121-point preservation failed for {name}")

    posted_grid_meta = build_refined_threshold_grid(
        fit.valuation,
        n_buyers=cfg.n_buyers,
        eps_design=float(model["eps_design"]),
        refined_points=int(config["threshold_quantile_points"]),
        legacy_points=int(config["parent_threshold_quantile_points"]),
        upper_quantile=float(config["threshold_quantile_upper"]),
        include_switches=bool(config["include_binomial_switch_quantiles"]),
    )
    posted_grid = fixed_plan_grid_from_refined(posted_grid_meta)
    posted_candidates, _, _ = fit_fixed_plan_candidates_omega_grid(
        fit, cfg, gamma, liability_price, MARGIN_ONLY, (omega,), posted_grid
    )
    posted_pool = _dedupe(posted_candidates[omega] + [parent_posted])
    selected_posted, out_posted = select_fixed_plan_on_holdout_omega(
        posted_pool, selection, cfg, gamma, liability_price, omega
    )
    if float(out_posted["objective"].mean()) + 1e-9 < float(
        parent_rows["posted_price"].selection_J
    ):
        raise AssertionError("121-point preservation failed for posted_price")

    rows = []
    for name in ("RAAP", "rank_allowance", "reputation_uniform"):
        policy = selected[name]
        rows.append(_rank_result_row(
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
            candidate_count=counts[name],
            protocol_sha256=task["protocol_sha256"],
        ))
    rows.append(_posted_result_row(
        root_seed=root_seed,
        rho=rho,
        search_version=config["search_version"],
        policy=selected_posted,
        fit=fit,
        selection=selection,
        selection_outcomes=out_posted,
        fit_hash=fit_hash,
        selection_hash=selection_hash,
        cfg=cfg,
        gamma=gamma,
        liability_price=liability_price,
        omega=omega,
        grid_origin=posted_grid_meta.origin_for(float(selected_posted.price)),
        candidate_count=len(posted_pool),
        protocol_sha256=task["protocol_sha256"],
    ))
    frame = pd.DataFrame(rows).sort_values("mechanism")
    frame["fit_seed"] = fit_seed
    frame["selection_seed"] = selection_seed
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

    config = json.loads((root / "configs" / "c1_adaptive_refinement_v1.json").read_text())
    base_config = json.loads((root / "configs" / "c1_search_refinement_v1.json").read_text())
    lock_path = root / "protocol" / "C1_121_PROTOCOL_LOCK.json"
    lock = json.loads(lock_path.read_text())
    if lock["status"] != "LOCKED_BEFORE_C1_121_RESULTS":
        raise AssertionError("121-point protocol is not locked")
    for relative, expected in lock["locked_file_hashes"].items():
        if sha256_file(root / relative) != expected:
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
                    print(f"FAILED root={task['root_seed']} rho={task['rho']:+.1f}: {error!r}", flush=True)
        if errors:
            raise RuntimeError(errors)

    paths = [
        root / "results" / "c1" / "runs121"
        / f"root_{int(seed)}_rho_{rho_tag(float(rho))}.csv"
        for seed in roots for rho in rhos
    ]
    import pandas as pd

    combined = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    combined = combined.sort_values(["rho", "root_seed", "mechanism"]).reset_index(drop=True)
    output = root / "results" / "c1" / "c1_refined121_seed_policy_results.csv"
    combined.to_csv(output, index=False, float_format="%.17g")
    print(json.dumps({"groups": len(paths), "rows": len(combined), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
