from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
from typing import Iterable


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rho_tag(rho: float) -> str:
    return ("m" if rho < 0 else "p") + f"{abs(rho):.1f}".replace(".", "p")


def _policy_key(policy) -> tuple:
    import numpy as np

    if hasattr(policy, "quota") and not hasattr(policy, "price"):
        return (
            "rank",
            round(float(policy.kappa), 14),
            round(float(policy.reserve), 14),
            tuple(np.round(np.asarray(policy.quota, dtype=float), 12)),
            bool(policy.no_trade),
        )
    return (
        "posted",
        round(float(policy.price), 14),
        round(float(policy.quota), 12),
        bool(policy.no_trade),
    )


def _dedupe(policies: Iterable) -> list:
    kept = {}
    for policy in policies:
        key = _policy_key(policy)
        previous = kept.get(key)
        if previous is None or float(policy.fit_objective) > float(previous.fit_objective):
            kept[key] = policy
    return list(kept.values())


def _copy_rank_policy(policy, policy_class: str):
    import numpy as np
    from ecr_raap.optimize_omega import OmegaPolicy

    return OmegaPolicy(
        policy_class=policy_class,
        kappa=float(policy.kappa),
        reserve=float(policy.reserve),
        reserve_quantile=float(policy.reserve_quantile),
        quota=np.asarray(policy.quota, dtype=float).copy(),
        fit_objective=float(policy.fit_objective),
        fit_revenue=float(policy.fit_revenue),
        fit_exposure=float(policy.fit_exposure),
        fit_capacity=float(policy.fit_capacity),
        quota_levels=int(policy.quota_levels),
        positive_upgrades=int(policy.positive_upgrades),
        no_trade=bool(policy.no_trade),
        fit_exceedance=float(policy.fit_exceedance),
        fit_exceedance_probability=float(policy.fit_exceedance_probability),
        omega=float(policy.omega),
        capacity_limit=float(policy.capacity_limit),
    )


def _row_for_reserve(table, reserve: float) -> int | None:
    import numpy as np

    if not np.isfinite(reserve):
        return None
    exact = np.flatnonzero(table.reserve == float(reserve))
    if exact.size:
        return int(exact[0])
    close = np.flatnonzero(np.isclose(table.reserve, float(reserve), atol=0.0, rtol=1e-14))
    if close.size != 1:
        raise RuntimeError(f"reserve mapping failed for {reserve}")
    return int(close[0])


def _outcome_stats(outcomes: dict, capacity: float, liability_price: float, omega: float) -> dict:
    import numpy as np

    revenue = np.asarray(outcomes["revenue"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    objective = np.asarray(outcomes["objective"], dtype=float)
    realized = np.asarray(outcomes["realized_quota"], dtype=float)
    exceedance = np.asarray(
        outcomes.get("exceedance", np.maximum(realized - float(capacity), 0.0)),
        dtype=float,
    )
    admitted = np.asarray(outcomes["admission_count"], dtype=float)
    violation = realized > float(capacity) + 1e-12
    identity = revenue - float(liability_price) * exposure - float(omega) * exceedance
    return {
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "O": float(exceedance.mean()),
        "J": float(objective.mean()),
        "admission_count": float(admitted.mean()),
        "violation_rate": float(violation.mean()),
        "max_total_allowance": float(realized.max()),
        "objective_identity_residual": float(np.max(np.abs(objective - identity))),
    }


def _rank_policy_hash(policy) -> str:
    import numpy as np
    from ecr_raap.intervals import stable_object_hash

    return stable_object_hash({
        "mechanism": "score_rank_allowance",
        "kappa": float(policy.kappa),
        "reserve": float(policy.reserve),
        "quota": np.asarray(policy.quota, dtype=float),
    })


def _posted_policy_hash(policy) -> str:
    from ecr_raap.intervals import stable_object_hash

    return stable_object_hash({
        "mechanism": "value_threshold_uniform_allowance",
        "price": float(policy.price),
        "quota": float(policy.quota),
    })


def _select_rank_policies(
    legacy_tables: dict,
    refined_tables: dict,
    refined_grids: dict,
    fit_prepared: dict,
    selection_prepared: dict,
    cfg,
    liability_price: float,
    omega: float,
    legacy_kappas: tuple[float, ...],
    refined_kappas: tuple[float, ...],
    top_count: int,
) -> tuple[dict, dict, dict]:
    from ecr_raap.optimize_omega import (
        candidates_for_table_omega,
        select_on_holdout_omega,
        top_candidates_omega,
    )

    legacy_tiered: dict[float, list] = {}
    legacy_uniform: dict[float, list] = {}
    legacy_tiered_selected = []
    legacy_uniform_selected = []
    legacy_holdouts: dict[str, dict] = {}

    for kappa in legacy_kappas:
        table = legacy_tables[kappa]
        tiered = top_candidates_omega(
            candidates_for_table_omega(
                table, kappa, liability_price, cfg, True, "RAAP", omega=omega
            ),
            top_count,
        )
        uniform = top_candidates_omega(
            candidates_for_table_omega(
                table, kappa, liability_price, cfg, False, "reputation_uniform", omega=omega
            ),
            top_count,
        )
        legacy_tiered[kappa] = tiered
        legacy_uniform[kappa] = uniform
        tiered_selected, tiered_out = select_on_holdout_omega(
            tiered, selection_prepared, liability_price, omega=omega, cfg=cfg,
            tolerance_fraction=0.0,
        )
        uniform_selected, uniform_out = select_on_holdout_omega(
            uniform, selection_prepared, liability_price, omega=omega, cfg=cfg,
            tolerance_fraction=0.0,
        )
        legacy_tiered_selected.append(tiered_selected)
        legacy_uniform_selected.append(uniform_selected)
        if kappa == 0.0:
            legacy_holdouts["rank_allowance"] = tiered_out

    legacy_raap, legacy_raap_out = select_on_holdout_omega(
        legacy_tiered_selected, selection_prepared, liability_price,
        omega=omega, cfg=cfg, tolerance_fraction=0.0,
    )
    legacy_uniform_policy, legacy_uniform_out = select_on_holdout_omega(
        legacy_uniform_selected, selection_prepared, liability_price,
        omega=omega, cfg=cfg, tolerance_fraction=0.0,
    )
    legacy_rank_source = next(
        policy for policy in legacy_tiered_selected if float(policy.kappa) == 0.0
    )
    legacy = {
        "RAAP": _copy_rank_policy(legacy_raap, "RAAP"),
        "rank_allowance": _copy_rank_policy(legacy_rank_source, "rank_allowance"),
        "reputation_uniform": _copy_rank_policy(
            legacy_uniform_policy, "reputation_uniform"
        ),
    }
    legacy_holdouts.update({
        "RAAP": legacy_raap_out,
        "reputation_uniform": legacy_uniform_out,
    })

    refined_per_kappa_raap = []
    refined_per_kappa_uniform = []
    refined_rank = None
    refined_rank_out = None
    candidate_counts = {
        "legacy_RAAP": int(sum(len(v) for v in legacy_tiered.values())),
        "legacy_rank_allowance": int(len(legacy_tiered[0.0])),
        "legacy_reputation_uniform": int(sum(len(v) for v in legacy_uniform.values())),
        "refined_RAAP": 0,
        "refined_reputation_uniform": 0,
        "refined_rank_allowance": 0,
    }

    for kappa in refined_kappas:
        table = refined_tables[kappa]
        new_tiered = top_candidates_omega(
            candidates_for_table_omega(
                table, kappa, liability_price, cfg, True, "RAAP", omega=omega
            ),
            top_count,
        )
        new_uniform = top_candidates_omega(
            candidates_for_table_omega(
                table, kappa, liability_price, cfg, False, "reputation_uniform", omega=omega
            ),
            top_count,
        )
        tiered_pool = list(new_tiered)
        uniform_pool = list(new_uniform)
        if kappa in legacy_tiered:
            tiered_pool.extend(legacy_tiered[kappa])
            uniform_pool.extend(legacy_uniform[kappa])
        tiered_pool = _dedupe(tiered_pool)
        uniform_pool = _dedupe(uniform_pool)

        # The full RAAP selection library explicitly contains the restricted
        # uniform candidates. This verifies numerical nesting on selection.
        raap_pool = _dedupe(tiered_pool + uniform_pool)
        raap_at_kappa, _ = select_on_holdout_omega(
            raap_pool, selection_prepared, liability_price, omega=omega, cfg=cfg,
            tolerance_fraction=0.0,
        )
        uniform_at_kappa, _ = select_on_holdout_omega(
            uniform_pool, selection_prepared, liability_price, omega=omega, cfg=cfg,
            tolerance_fraction=0.0,
        )
        refined_per_kappa_raap.append(raap_at_kappa)
        refined_per_kappa_uniform.append(uniform_at_kappa)
        candidate_counts["refined_RAAP"] += len(raap_pool)
        candidate_counts["refined_reputation_uniform"] += len(uniform_pool)
        if kappa == 0.0:
            refined_rank, refined_rank_out = select_on_holdout_omega(
                tiered_pool, selection_prepared, liability_price, omega=omega, cfg=cfg,
                tolerance_fraction=0.0,
            )
            candidate_counts["refined_rank_allowance"] = len(tiered_pool)

    refined_raap, refined_raap_out = select_on_holdout_omega(
        refined_per_kappa_raap, selection_prepared, liability_price,
        omega=omega, cfg=cfg, tolerance_fraction=0.0,
    )
    refined_uniform, refined_uniform_out = select_on_holdout_omega(
        refined_per_kappa_uniform, selection_prepared, liability_price,
        omega=omega, cfg=cfg, tolerance_fraction=0.0,
    )
    if refined_rank is None or refined_rank_out is None:
        raise AssertionError("kappa=0 rank policy was not constructed")
    refined = {
        "RAAP": _copy_rank_policy(refined_raap, "RAAP"),
        "rank_allowance": _copy_rank_policy(refined_rank, "rank_allowance"),
        "reputation_uniform": _copy_rank_policy(refined_uniform, "reputation_uniform"),
    }
    refined_holdouts = {
        "RAAP": refined_raap_out,
        "rank_allowance": refined_rank_out,
        "reputation_uniform": refined_uniform_out,
    }

    for name, policy in refined.items():
        if float(refined_holdouts[name]["objective"].mean()) + 1e-9 < float(
            legacy_holdouts[name]["objective"].mean()
        ):
            raise AssertionError(f"preserved candidate nesting failed for {name}")

    grid_origins = {
        name: refined_grids[float(policy.kappa)].origin_for(float(policy.reserve))
        for name, policy in refined.items()
    }
    return (
        {"legacy31": legacy, "refined61_switch": refined},
        {"legacy31": legacy_holdouts, "refined61_switch": refined_holdouts},
        {"candidate_counts": candidate_counts, "refined_origins": grid_origins},
    )


def _rank_result_row(
    *,
    root_seed: int,
    rho: float,
    search_version: str,
    mechanism: str,
    policy,
    table,
    fit_prepared,
    selection_outcomes,
    fit_hash: str,
    selection_hash: str,
    cfg,
    liability_price: float,
    omega: float,
    grid_origin: str,
    candidate_count: int,
    protocol_sha256: str,
) -> dict:
    import numpy as np
    from ecr_raap.optimize_omega import evaluate_policy_omega

    fit_outcomes = evaluate_policy_omega(
        fit_prepared[float(policy.kappa)], policy, liability_price,
        omega=omega, cfg=cfg,
    )
    fit_stats = _outcome_stats(fit_outcomes, cfg.capacity, liability_price, omega)
    selection_stats = _outcome_stats(
        selection_outcomes, cfg.capacity, liability_price, omega
    )
    row = _row_for_reserve(table, float(policy.reserve))
    k_eps = 0 if row is None else int(table.k_eps[row])
    quota = np.asarray(policy.quota, dtype=float)
    return {
        "protocol_sha256": protocol_sha256,
        "root_seed": int(root_seed),
        "rho": float(rho),
        "search_version": search_version,
        "mechanism": mechanism,
        "policy_hash": _rank_policy_hash(policy),
        "candidate_count": int(candidate_count),
        "candidate_origin": grid_origin,
        "kappa": float(policy.kappa),
        "reserve": float(policy.reserve),
        "reserve_quantile": float(policy.reserve_quantile),
        "posted_price": float("nan"),
        "posted_price_quantile": float("nan"),
        "k_eps_fit": k_eps,
        "quota_levels": int(policy.quota_levels),
        "quota_vector": json.dumps(quota.tolist()),
        "fit_hash": fit_hash,
        "selection_hash": selection_hash,
        **{f"fit_{key}": value for key, value in fit_stats.items()},
        **{f"selection_{key}": value for key, value in selection_stats.items()},
    }


def _posted_result_row(
    *,
    root_seed: int,
    rho: float,
    search_version: str,
    policy,
    fit,
    selection,
    selection_outcomes,
    fit_hash: str,
    selection_hash: str,
    cfg,
    gamma: float,
    liability_price: float,
    omega: float,
    grid_origin: str,
    candidate_count: int,
    protocol_sha256: str,
) -> dict:
    from ecr_raap.baselines_omega import evaluate_fixed_plan_omega

    fit_outcomes = evaluate_fixed_plan_omega(
        fit, cfg, gamma, policy, liability_price, omega
    )
    fit_stats = _outcome_stats(fit_outcomes, cfg.capacity, liability_price, omega)
    selection_stats = _outcome_stats(
        selection_outcomes, cfg.capacity, liability_price, omega
    )
    return {
        "protocol_sha256": protocol_sha256,
        "root_seed": int(root_seed),
        "rho": float(rho),
        "search_version": search_version,
        "mechanism": "posted_price",
        "policy_hash": _posted_policy_hash(policy),
        "candidate_count": int(candidate_count),
        "candidate_origin": grid_origin,
        "kappa": float("nan"),
        "reserve": float("nan"),
        "reserve_quantile": float("nan"),
        "posted_price": float(policy.price),
        "posted_price_quantile": float(policy.price_quantile),
        "k_eps_fit": int(policy.k_eps_fit),
        "quota_levels": 1,
        "quota_vector": json.dumps([float(policy.quota)]),
        "fit_hash": fit_hash,
        "selection_hash": selection_hash,
        **{f"fit_{key}": value for key, value in fit_stats.items()},
        **{f"selection_{key}": value for key, value in selection_stats.items()},
    }


def run_group(task: dict) -> str:
    import numpy as np
    import pandas as pd

    package_root = Path(task["package_root"])
    revision_root = Path(task["revision_root"])
    sys.path.insert(0, str(package_root / "code" / "src"))
    sys.path.insert(0, str(revision_root / "code"))

    from ecr_raap.baseline_fixed_plan import price_grid
    from ecr_raap.baselines_omega import (
        fit_fixed_plan_candidates_omega_grid,
        select_fixed_plan_on_holdout_omega,
    )
    from ecr_raap.config import ModelConfig, SearchConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.mechanism import prepare_markets
    from ecr_raap.optimize_omega import estimate_coefficients_omega
    from ecr_raap.sla_admission import MARGIN_ONLY
    from ecr_raap.splits import market_sample_hash
    from search_grid_refinement import (
        build_refined_threshold_grid,
        estimate_coefficients_on_grid,
        fixed_plan_grid_from_refined,
    )

    cfg_data = task["config"]
    model = cfg_data["model"]
    legacy_cfg = cfg_data["legacy_search"]
    refined_cfg = cfg_data["refined_search"]
    root_seed = int(task["root_seed"])
    rho = float(task["rho"])
    gamma = float(model["gamma"])
    liability_price = float(model["lambda"])
    omega = float(model["omega"])
    cfg = ModelConfig(capacity=float(model["capacity"]))

    checkpoint = (
        revision_root / "results" / "c1" / "runs"
        / f"root_{root_seed}_rho_{rho_tag(rho)}.csv"
    )
    if checkpoint.is_file():
        existing = pd.read_csv(checkpoint)
        if (
            len(existing) == 8
            and set(existing["search_version"]) == {"legacy31", "refined61_switch"}
            and set(existing["mechanism"]) == {
                "RAAP", "rank_allowance", "reputation_uniform", "posted_price"
            }
            and set(existing["protocol_sha256"]) == {task["protocol_sha256"]}
        ):
            return str(checkpoint)

    fit_seed = deterministic_seed(root_seed, "fit")
    selection_seed = deterministic_seed(root_seed, "holdout")
    fit = sample_markets(int(cfg_data["samples"]["fit"]), cfg, rho, fit_seed)
    selection = sample_markets(
        int(cfg_data["samples"]["selection"]), cfg, rho, selection_seed
    )
    fit_hash = market_sample_hash(fit)
    selection_hash = market_sample_hash(selection)

    legacy_kappas = tuple(
        float(round(value, 12)) for value in np.linspace(
            float(legacy_cfg["kappa_min"]),
            float(legacy_cfg["kappa_max"]),
            int(legacy_cfg["kappa_points"]),
        )
    )
    refined_kappas = tuple(
        sorted(set(legacy_kappas) | {
            float(round(value, 12)) for value in np.linspace(
                float(refined_cfg["kappa_min"]),
                float(refined_cfg["kappa_max"]),
                int(refined_cfg["kappa_points"]),
            )
        })
    )
    fit_prepared = {
        kappa: prepare_markets(fit, cfg, kappa, gamma) for kappa in refined_kappas
    }
    selection_prepared = {
        kappa: prepare_markets(selection, cfg, kappa, gamma) for kappa in refined_kappas
    }

    legacy_search = SearchConfig(
        kappa_min=float(legacy_cfg["kappa_min"]),
        kappa_max=float(legacy_cfg["kappa_max"]),
        kappa_points=int(legacy_cfg["kappa_points"]),
        reserve_points=int(legacy_cfg["threshold_quantile_points"]),
        reserve_quantile_upper=float(legacy_cfg["threshold_quantile_upper"]),
        top_reserves_per_kappa=int(legacy_cfg["top_thresholds_per_kappa"]),
        near_optimal_tolerance=0.0,
    )
    legacy_tables = {
        kappa: estimate_coefficients_omega(
            fit_prepared[kappa], legacy_search, sla=MARGIN_ONLY
        )
        for kappa in legacy_kappas
    }
    refined_grids = {}
    refined_tables = {}
    for kappa in refined_kappas:
        grid = build_refined_threshold_grid(
            fit_prepared[kappa].sorted_scores,
            n_buyers=cfg.n_buyers,
            eps_design=float(model["eps_design"]),
            refined_points=int(refined_cfg["threshold_quantile_points"]),
            legacy_points=int(legacy_cfg["threshold_quantile_points"]),
            upper_quantile=float(refined_cfg["threshold_quantile_upper"]),
            include_switches=bool(refined_cfg["include_binomial_switch_quantiles"]),
        )
        refined_grids[kappa] = grid
        refined_tables[kappa] = estimate_coefficients_on_grid(
            fit_prepared[kappa], grid, sla=MARGIN_ONLY
        )

    policies, holdouts, metadata = _select_rank_policies(
        legacy_tables,
        refined_tables,
        refined_grids,
        fit_prepared,
        selection_prepared,
        cfg,
        liability_price,
        omega,
        legacy_kappas,
        refined_kappas,
        int(refined_cfg["top_thresholds_per_kappa"]),
    )

    old_posted_grid = price_grid(
        fit,
        n_points=int(legacy_cfg["threshold_quantile_points"]),
        upper_quantile=float(legacy_cfg["threshold_quantile_upper"]),
    )
    posted_refined_grid_meta = build_refined_threshold_grid(
        fit.valuation,
        n_buyers=cfg.n_buyers,
        eps_design=float(model["eps_design"]),
        refined_points=int(refined_cfg["threshold_quantile_points"]),
        legacy_points=int(legacy_cfg["threshold_quantile_points"]),
        upper_quantile=float(refined_cfg["threshold_quantile_upper"]),
        include_switches=bool(refined_cfg["include_binomial_switch_quantiles"]),
    )
    new_posted_grid = fixed_plan_grid_from_refined(posted_refined_grid_meta)
    old_posted, _, _ = fit_fixed_plan_candidates_omega_grid(
        fit, cfg, gamma, liability_price, MARGIN_ONLY, (omega,), old_posted_grid
    )
    new_posted, _, _ = fit_fixed_plan_candidates_omega_grid(
        fit, cfg, gamma, liability_price, MARGIN_ONLY, (omega,), new_posted_grid
    )
    legacy_posted_candidates = old_posted[omega]
    refined_posted_candidates = _dedupe(old_posted[omega] + new_posted[omega])
    legacy_posted, legacy_posted_out = select_fixed_plan_on_holdout_omega(
        legacy_posted_candidates, selection, cfg, gamma, liability_price, omega
    )
    refined_posted, refined_posted_out = select_fixed_plan_on_holdout_omega(
        refined_posted_candidates, selection, cfg, gamma, liability_price, omega
    )
    if float(refined_posted_out["objective"].mean()) + 1e-9 < float(
        legacy_posted_out["objective"].mean()
    ):
        raise AssertionError("preserved posted-price candidate nesting failed")

    rows = []
    for search_version in ("legacy31", "refined61_switch"):
        for mechanism in ("RAAP", "rank_allowance", "reputation_uniform"):
            policy = policies[search_version][mechanism]
            table = (
                legacy_tables[float(policy.kappa)]
                if search_version == "legacy31"
                else refined_tables[float(policy.kappa)]
            )
            if search_version == "legacy31":
                origin = "legacy-grid"
                count_key = f"legacy_{mechanism}"
            else:
                origin = metadata["refined_origins"][mechanism]
                count_key = f"refined_{mechanism}"
            rows.append(_rank_result_row(
                root_seed=root_seed,
                rho=rho,
                search_version=search_version,
                mechanism=mechanism,
                policy=policy,
                table=table,
                fit_prepared=fit_prepared,
                selection_outcomes=holdouts[search_version][mechanism],
                fit_hash=fit_hash,
                selection_hash=selection_hash,
                cfg=cfg,
                liability_price=liability_price,
                omega=omega,
                grid_origin=origin,
                candidate_count=int(metadata["candidate_counts"].get(count_key, 0)),
                protocol_sha256=task["protocol_sha256"],
            ))

    rows.append(_posted_result_row(
        root_seed=root_seed,
        rho=rho,
        search_version="legacy31",
        policy=legacy_posted,
        fit=fit,
        selection=selection,
        selection_outcomes=legacy_posted_out,
        fit_hash=fit_hash,
        selection_hash=selection_hash,
        cfg=cfg,
        gamma=gamma,
        liability_price=liability_price,
        omega=omega,
        grid_origin="legacy-grid",
        candidate_count=len(legacy_posted_candidates),
        protocol_sha256=task["protocol_sha256"],
    ))
    rows.append(_posted_result_row(
        root_seed=root_seed,
        rho=rho,
        search_version="refined61_switch",
        policy=refined_posted,
        fit=fit,
        selection=selection,
        selection_outcomes=refined_posted_out,
        fit_hash=fit_hash,
        selection_hash=selection_hash,
        cfg=cfg,
        gamma=gamma,
        liability_price=liability_price,
        omega=omega,
        grid_origin=posted_refined_grid_meta.origin_for(float(refined_posted.price)),
        candidate_count=len(refined_posted_candidates),
        protocol_sha256=task["protocol_sha256"],
    ))

    frame = pd.DataFrame(rows).sort_values(["search_version", "mechanism"])
    frame["fit_seed"] = int(fit_seed)
    frame["selection_seed"] = int(selection_seed)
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

    revision_root = args.revision_root.resolve()
    package_root = args.package_root.resolve()
    config = json.loads(
        (revision_root / "configs" / "c1_search_refinement_v1.json").read_text()
    )
    protocol_lock = json.loads(
        (revision_root / "protocol" / "C1_PROTOCOL_LOCK.json").read_text()
    )
    if protocol_lock["status"] != "LOCKED_BEFORE_C1_RESULTS":
        raise AssertionError("C1 protocol is not locked")
    if sha256_file(revision_root / "protocol" / "C1_PROTOCOL.json") != protocol_lock["protocol_sha256"]:
        raise AssertionError("C1 protocol hash mismatch")
    if sha256_file(revision_root / "configs" / "c1_search_refinement_v1.json") != protocol_lock["c1_search_protocol_sha256"]:
        raise AssertionError("C1 search config changed after lock")
    for relative, expected_hash in protocol_lock["revision_file_hashes"].items():
        if sha256_file(revision_root / relative) != expected_hash:
            raise AssertionError(f"locked revision file changed: {relative}")

    roots = tuple(args.root or config["root_seeds"])
    rhos = tuple(args.rho or config["rho_values"])
    tasks = [
        {
            "revision_root": str(revision_root),
            "package_root": str(package_root),
            "root_seed": int(root),
            "rho": float(rho),
            "config": config,
            "protocol_sha256": protocol_lock["protocol_sha256"],
        }
        for root in roots
        for rho in rhos
    ]

    paths: list[str] = []
    if int(args.workers) == 1:
        for task in tasks:
            path = run_group(task)
            paths.append(path)
            print(f"done root={task['root_seed']} rho={task['rho']:+.1f}", flush=True)
    else:
        errors = []
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            futures = {pool.submit(run_group, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    paths.append(future.result())
                    print(
                        f"done root={task['root_seed']} rho={task['rho']:+.1f}",
                        flush=True,
                    )
                except Exception as error:
                    errors.append((task, repr(error)))
                    print(
                        f"FAILED root={task['root_seed']} rho={task['rho']:+.1f}: {error!r}",
                        flush=True,
                    )
        if errors:
            raise RuntimeError(errors)

    import pandas as pd

    expected_paths = [
        revision_root / "results" / "c1" / "runs"
        / f"root_{int(root)}_rho_{rho_tag(float(rho))}.csv"
        for root in roots for rho in rhos
    ]
    combined = pd.concat([pd.read_csv(path) for path in expected_paths], ignore_index=True)
    combined = combined.sort_values(
        ["rho", "root_seed", "search_version", "mechanism"]
    ).reset_index(drop=True)
    output = revision_root / "results" / "c1" / "c1_seed_policy_results.csv"
    combined.to_csv(output, index=False, float_format="%.17g")
    print(json.dumps({
        "groups": len(expected_paths),
        "rows": len(combined),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
