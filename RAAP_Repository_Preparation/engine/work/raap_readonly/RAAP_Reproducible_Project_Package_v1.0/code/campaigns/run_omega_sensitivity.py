"""Run Step 4.5.4-B/D and build the Gate-2 result tables.

Default design (the user-frozen specification):

    omega in {0, .5, 1, 2, 5, 10}
    rho   in {-.4, 0, .4}
    C     in {8, 12, 14}
    seed indices 1,...,10 (root seeds 2026071201,...,2026071210)

RAAP retains the V7 800/1800/2400 fit--holdout--confirmation protocol,
31-point kappa grid, 31-point reserve grid, lambda=6, and gamma=2.  Posted
price and the buyer-selected menu are independently reoptimized under each
omega.  Per-(seed,rho,capacity) checkpoints make the campaign resumable.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.baseline_posted_menu import MenuSearchConfig  # noqa: E402
from ecr_raap.baselines_omega import (  # noqa: E402
    evaluate_fixed_plan_omega,
    evaluate_posted_menu_omega,
    fit_fixed_plan_candidates_omega_grid,
    fit_strict_menu_candidates_omega_grid,
    select_fixed_plan_on_holdout_omega,
    select_posted_menu_on_holdout_omega,
    up_to_three_menu_candidates_by_omega,
)
from ecr_raap.config import ModelConfig, SearchConfig  # noqa: E402
from ecr_raap.mechanism import prepare_markets  # noqa: E402
from ecr_raap.optimize_omega import (  # noqa: E402
    OmegaPolicy,
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY  # noqa: E402
from ecr_raap.splits import make_market_splits  # noqa: E402


DEFAULT_OMEGAS = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
DEFAULT_RHOS = (-0.4, 0.0, 0.4)
DEFAULT_CAPACITIES = (8.0, 12.0, 14.0)
DEFAULT_SEED_INDICES = tuple(range(1, 11))
ROOT_SEED_BASE = 2026071200
LAMBDA = 6.0
GAMMA = 2.0
FIT_MARKETS = 800
HOLDOUT_MARKETS = 1800
CONFIRMATION_MARKETS = 2400


def _parse_grid(text: str, cast=float) -> tuple:
    return tuple(cast(item.strip()) for item in text.split(",") if item.strip())


def _rho_tag(rho: float) -> str:
    return f"{'m' if rho < 0 else 'p'}{abs(rho):.1f}".replace(".", "p")


def _capacity_tag(capacity: float) -> str:
    return str(int(capacity)) if float(capacity).is_integer() else str(capacity).replace(".", "p")


def _checkpoint_path(run_dir: Path, seed_index: int, rho: float, capacity: float) -> Path:
    return run_dir / f"seed_{seed_index:02d}_rho_{_rho_tag(rho)}_C{_capacity_tag(capacity)}.csv"


def _outcome_statistics(outcomes: dict, capacity: float, liability_price: float,
                        omega: float, prefix: str) -> dict:
    revenue = np.asarray(outcomes["revenue"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    objective = np.asarray(outcomes["objective"], dtype=float)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    indicator = np.asarray(outcomes["exceedance_indicator"], dtype=float)
    load = np.asarray(outcomes["realized_quota"], dtype=float)
    return {
        f"{prefix}_R": float(np.mean(revenue)),
        f"{prefix}_L": float(np.mean(exposure)),
        f"{prefix}_lambda_L": float(liability_price) * float(np.mean(exposure)),
        f"{prefix}_O": float(np.mean(excess)),
        f"{prefix}_omega_O": float(omega) * float(np.mean(excess)),
        f"{prefix}_J": float(np.mean(objective)),
        f"{prefix}_exceedance_probability": float(np.mean(indicator)),
        f"{prefix}_normalized_excess": float(np.mean(excess)) / float(capacity),
        f"{prefix}_mean_load": float(np.mean(load)),
        f"{prefix}_mean_admission": float(np.mean(outcomes["admission_count"])),
    }


def _policy_metadata(policy, mechanism: str) -> dict:
    row = {
        "mechanism": mechanism,
        "kappa": np.nan,
        "reserve": np.nan,
        "reserve_quantile": np.nan,
        "posted_price": np.nan,
        "posted_price_quantile": np.nan,
        "positive_increments": 0,
        "levels": 0,
        "effective_menu_tiers": 0,
        "quota_vector": "[]",
        "menu_thresholds": "[]",
        "menu_allowances": "[]",
        "no_trade": bool(getattr(policy, "no_trade", False)),
        "fit_design_J": float(getattr(policy, "fit_objective", np.nan)),
        "fit_design_R": float(getattr(policy, "fit_revenue", np.nan)),
        "fit_design_L": float(getattr(policy, "fit_exposure", np.nan)),
    }
    if hasattr(policy, "kappa"):
        row.update({
            "kappa": float(policy.kappa),
            "reserve": float(policy.reserve),
            "reserve_quantile": float(policy.reserve_quantile),
            "positive_increments": int(policy.positive_upgrades),
            "levels": int(policy.quota_levels),
            "quota_vector": json.dumps(np.asarray(policy.quota, dtype=float).tolist()),
        })
    elif hasattr(policy, "price"):
        row.update({
            "posted_price": float(policy.price),
            "posted_price_quantile": float(policy.price_quantile),
            "positive_increments": int(float(policy.quota) > 0.0),
            "levels": 1,
            "quota_vector": json.dumps([float(policy.quota)]),
        })
    elif hasattr(policy, "thresholds"):
        row.update({
            "effective_menu_tiers": int(policy.effective_tiers),
            "positive_increments": int(policy.effective_tiers),
            "levels": int(policy.effective_tiers),
            "menu_thresholds": json.dumps(np.asarray(policy.thresholds, dtype=float).tolist()),
            "menu_allowances": json.dumps(np.asarray(policy.allowances, dtype=float).tolist()),
        })
    return row


def _record(
    seed_index: int,
    root_seed: int,
    rho: float,
    capacity: float,
    omega: float,
    mechanism: str,
    policy,
    fit_outcomes: dict,
    holdout_outcomes: dict,
    confirm_outcomes: dict,
    fit_envelope: OmegaPolicy | None = None,
    max_candidate_levels: int | None = None,
) -> dict:
    row = {
        "seed": int(seed_index),
        "root_seed": int(root_seed),
        "rho": float(rho),
        "capacity": float(capacity),
        "lambda": LAMBDA,
        "gamma": GAMMA,
        "omega": float(omega),
        "fit_markets": FIT_MARKETS,
        "holdout_markets": HOLDOUT_MARKETS,
        "confirmation_markets": CONFIRMATION_MARKETS,
    }
    row.update(_policy_metadata(policy, mechanism))
    row.update(_outcome_statistics(fit_outcomes, capacity, LAMBDA, omega, "fit"))
    row.update(_outcome_statistics(holdout_outcomes, capacity, LAMBDA, omega, "holdout"))
    row.update(_outcome_statistics(confirm_outcomes, capacity, LAMBDA, omega, "confirmation"))

    # Primary aliases are confirmation-split quantities.
    for name in (
        "R", "L", "lambda_L", "O", "omega_O", "J",
        "exceedance_probability", "normalized_excess", "mean_load", "mean_admission",
    ):
        row[name] = row[f"confirmation_{name}"]

    row["fit_envelope_J"] = np.nan
    row["fit_envelope_O"] = np.nan
    row["fit_envelope_exceedance_probability"] = np.nan
    row["fit_envelope_kappa"] = np.nan
    row["fit_envelope_levels"] = np.nan
    row["max_candidate_levels"] = (
        np.nan if max_candidate_levels is None else int(max_candidate_levels)
    )
    if fit_envelope is not None:
        row.update({
            "fit_envelope_J": float(fit_envelope.fit_objective),
            "fit_envelope_O": float(fit_envelope.fit_exceedance),
            "fit_envelope_exceedance_probability": float(
                fit_envelope.fit_exceedance_probability
            ),
            "fit_envelope_kappa": float(fit_envelope.kappa),
            "fit_envelope_levels": int(fit_envelope.quota_levels),
        })
    return row


def _select_rank_policies(
    tables: dict[float, object],
    fit_prepared: dict[float, object],
    holdout_prepared: dict[float, object],
    cfg: ModelConfig,
    kappas: tuple[float, ...],
    omega: float,
) -> tuple[dict[str, OmegaPolicy], dict[str, dict], OmegaPolicy, int]:
    raap_finalists: list[OmegaPolicy] = []
    uniform_finalists: list[OmegaPolicy] = []
    all_raap: list[OmegaPolicy] = []
    rank_policy: OmegaPolicy | None = None
    rank_holdout: dict | None = None
    max_candidate_levels = 0

    for kappa in kappas:
        tiered = candidates_for_table_omega(
            tables[kappa], kappa, LAMBDA, cfg, True, "RAAP", omega=omega
        )
        all_raap.extend(tiered)
        max_candidate_levels = max(
            max_candidate_levels,
            max(int(policy.quota_levels) for policy in tiered),
        )
        tiered_top = top_candidates_omega(tiered, 5)
        selected, selected_out = select_on_holdout_omega(
            tiered_top, holdout_prepared, LAMBDA, omega=omega,
            cfg=cfg, tolerance_fraction=0.0,
        )
        raap_finalists.append(selected)
        if np.isclose(kappa, 0.0, atol=0.0, rtol=0.0):
            rank_policy = replace(selected, policy_class="rank_allowance")
            rank_holdout = selected_out

        uniform = candidates_for_table_omega(
            tables[kappa], kappa, LAMBDA, cfg, False,
            "reputation_uniform", omega=omega,
        )
        uniform_top = top_candidates_omega(uniform, 5)
        selected_uniform, _ = select_on_holdout_omega(
            uniform_top, holdout_prepared, LAMBDA, omega=omega,
            cfg=cfg, tolerance_fraction=0.0,
        )
        uniform_finalists.append(selected_uniform)

    raap, raap_holdout = select_on_holdout_omega(
        raap_finalists, holdout_prepared, LAMBDA, omega=omega,
        cfg=cfg, tolerance_fraction=0.0,
    )
    uniform, uniform_holdout = select_on_holdout_omega(
        uniform_finalists, holdout_prepared, LAMBDA, omega=omega,
        cfg=cfg, tolerance_fraction=0.0,
    )
    assert rank_policy is not None and rank_holdout is not None

    fit_envelope = sorted(
        all_raap,
        key=lambda p: (-p.fit_objective, p.kappa, p.reserve_quantile, p.reserve),
    )[0]
    policies = {
        "RAAP": raap,
        "rank_allowance": rank_policy,
        "reputation_uniform": uniform,
    }
    holdouts = {
        "RAAP": raap_holdout,
        "rank_allowance": rank_holdout,
        "reputation_uniform": uniform_holdout,
    }
    return policies, holdouts, fit_envelope, max_candidate_levels


def _rank_rows(
    seed_index: int,
    root_seed: int,
    rho: float,
    cfg: ModelConfig,
    omega: float,
    tables: dict[float, object],
    fit_prepared: dict[float, object],
    holdout_prepared: dict[float, object],
    confirm_prepared: dict[float, object],
    kappas: tuple[float, ...],
) -> list[dict]:
    policies, holdouts, envelope, max_levels = _select_rank_policies(
        tables, fit_prepared, holdout_prepared, cfg, kappas, omega
    )
    rows = []
    for mechanism, policy in policies.items():
        fit_out = evaluate_policy_omega(
            fit_prepared[policy.kappa], policy, LAMBDA, omega=omega, cfg=cfg
        )
        confirm_out = evaluate_policy_omega(
            confirm_prepared[policy.kappa], policy, LAMBDA, omega=omega, cfg=cfg
        )
        rows.append(_record(
            seed_index, root_seed, rho, cfg.capacity, omega, mechanism, policy,
            fit_out, holdouts[mechanism], confirm_out,
            fit_envelope=envelope if mechanism == "RAAP" else None,
            max_candidate_levels=max_levels if mechanism == "RAAP" else None,
        ))
    return rows


def _baseline_rows(
    seed_index: int,
    root_seed: int,
    rho: float,
    cfg: ModelConfig,
    omega_grid: tuple[float, ...],
    split,
    menu_search: MenuSearchConfig,
) -> list[dict]:
    fixed, _, _ = fit_fixed_plan_candidates_omega_grid(
        split.fit, cfg, GAMMA, LAMBDA, MARGIN_ONLY, omega_grid
    )
    print(
        f"seed={seed_index} rho={rho:+.1f} C={cfg.capacity:g}: posted-price fit complete",
        flush=True,
    )
    strict_two, _ = fit_strict_menu_candidates_omega_grid(
        split.fit, cfg, GAMMA, LAMBDA, 2, menu_search, omega_grid
    )
    print(
        f"seed={seed_index} rho={rho:+.1f} C={cfg.capacity:g}: two-tier menu fit complete",
        flush=True,
    )
    strict_three, _ = fit_strict_menu_candidates_omega_grid(
        split.fit, cfg, GAMMA, LAMBDA, 3, menu_search, omega_grid
    )
    menus = up_to_three_menu_candidates_by_omega(
        fixed, split.fit, cfg, strict_two, strict_three
    )
    print(
        f"seed={seed_index} rho={rho:+.1f} C={cfg.capacity:g}: three-tier menu fit complete",
        flush=True,
    )

    rows = []
    for omega in omega_grid:
        posted, posted_hold = select_fixed_plan_on_holdout_omega(
            fixed[omega], split.holdout, cfg, GAMMA, LAMBDA, omega
        )
        posted_fit = evaluate_fixed_plan_omega(
            split.fit, cfg, GAMMA, posted, LAMBDA, omega
        )
        posted_confirm = evaluate_fixed_plan_omega(
            split.confirm, cfg, GAMMA, posted, LAMBDA, omega
        )
        rows.append(_record(
            seed_index, root_seed, rho, cfg.capacity, omega, "posted_price",
            posted, posted_fit, posted_hold, posted_confirm,
        ))

        menu, menu_hold = select_posted_menu_on_holdout_omega(
            menus[omega], split.holdout, cfg, GAMMA, LAMBDA, omega
        )
        menu_fit = evaluate_posted_menu_omega(
            split.fit, cfg, GAMMA, menu, LAMBDA, omega
        )
        menu_confirm = evaluate_posted_menu_omega(
            split.confirm, cfg, GAMMA, menu, LAMBDA, omega
        )
        rows.append(_record(
            seed_index, root_seed, rho, cfg.capacity, omega,
            "buyer_selected_menu", menu, menu_fit, menu_hold, menu_confirm,
        ))
    return rows


def _run_seed_rho(task: dict) -> list[str]:
    seed_index = int(task["seed_index"])
    root_seed = ROOT_SEED_BASE + seed_index
    rho = float(task["rho"])
    capacities = tuple(float(x) for x in task["capacities"])
    omega_grid = tuple(float(x) for x in task["omegas"])
    run_dir = Path(task["run_dir"])
    menu_search = MenuSearchConfig(**task["menu_search"])

    cfg_base = ModelConfig(capacity=12.0)
    split = make_market_splits(
        root_seed, cfg_base, rho,
        FIT_MARKETS, HOLDOUT_MARKETS, CONFIRMATION_MARKETS,
    )
    search = SearchConfig(
        kappa_min=0.0, kappa_max=1.0, kappa_points=31,
        reserve_points=31, top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )
    kappas = tuple(float(x) for x in np.linspace(0.0, 1.0, 31))
    fit_prepared = {
        kappa: prepare_markets(split.fit, cfg_base, kappa, GAMMA)
        for kappa in kappas
    }
    holdout_prepared = {
        kappa: prepare_markets(split.holdout, cfg_base, kappa, GAMMA)
        for kappa in kappas
    }
    confirm_prepared = {
        kappa: prepare_markets(split.confirm, cfg_base, kappa, GAMMA)
        for kappa in kappas
    }
    tables = {
        kappa: estimate_coefficients_omega(
            fit_prepared[kappa], search, sla=MARGIN_ONLY
        )
        for kappa in kappas
    }
    print(f"seed={seed_index} rho={rho:+.1f}: prepared V7 tables", flush=True)

    written: list[str] = []
    for capacity in capacities:
        checkpoint = _checkpoint_path(run_dir, seed_index, rho, capacity)
        if checkpoint.exists():
            existing = pd.read_csv(checkpoint)
            expected = len(omega_grid) * 5
            if len(existing) == expected and set(existing["omega"]) == set(omega_grid):
                print(f"resume: {checkpoint.name}", flush=True)
                written.append(str(checkpoint))
                continue

        cfg = ModelConfig(capacity=capacity)
        rows: list[dict] = []
        for omega in omega_grid:
            rows.extend(_rank_rows(
                seed_index, root_seed, rho, cfg, omega, tables,
                fit_prepared, holdout_prepared, confirm_prepared, kappas,
            ))
        print(
            f"seed={seed_index} rho={rho:+.1f} C={capacity:g}: RAAP classes complete",
            flush=True,
        )
        rows.extend(_baseline_rows(
            seed_index, root_seed, rho, cfg, omega_grid, split, menu_search
        ))
        frame = pd.DataFrame(rows).sort_values(["omega", "mechanism"])
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(checkpoint, index=False, float_format="%.17g")
        written.append(str(checkpoint))
        print(f"saved {checkpoint.name} ({len(frame)} rows)", flush=True)
    return written


def _aggregate(frame: pd.DataFrame, output_dir: Path) -> None:
    key = ["mechanism", "rho", "capacity", "omega"]
    metrics = [
        "R", "lambda_L", "omega_O", "J", "exceedance_probability",
        "O", "normalized_excess", "mean_load", "mean_admission",
        "positive_increments", "levels", "kappa",
    ]
    summary = frame.groupby(key, dropna=False)[metrics].agg(["mean", "std", "min", "max"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(
        output_dir / "omega_sensitivity_summary.csv", index=False,
        float_format="%.17g",
    )

    raap = frame[frame["mechanism"] == "RAAP"].copy()
    raap.groupby(["rho", "capacity", "omega"], as_index=False).agg(
        runs=("seed", "size"),
        R=("R", "mean"),
        lambda_L=("lambda_L", "mean"),
        omega_O=("omega_O", "mean"),
        J=("J", "mean"),
    ).to_csv(
        output_dir / "omega_objective_decomposition.csv", index=False,
        float_format="%.17g",
    )

    raap.groupby(["rho", "capacity", "omega"], as_index=False).agg(
        runs=("seed", "size"),
        exceedance_probability=("exceedance_probability", "mean"),
        expected_excess=("O", "mean"),
        normalized_excess=("normalized_excess", "mean"),
        fit_envelope_expected_excess=("fit_envelope_O", "mean"),
        confirmation_excess_min=("O", "min"),
        confirmation_excess_max=("O", "max"),
    ).to_csv(
        output_dir / "omega_exceedance_response.csv", index=False,
        float_format="%.17g",
    )

    service = raap.groupby("omega", as_index=False).agg(
        runs=("seed", "size"),
        positive_increments_mean=("positive_increments", "mean"),
        positive_increments_max=("positive_increments", "max"),
        levels_mean=("levels", "mean"),
        levels_max=("levels", "max"),
        all_candidate_levels_max=("max_candidate_levels", "max"),
    )
    service.to_csv(
        output_dir / "omega_service_level_structure.csv", index=False,
        float_format="%.17g",
    )

    index = ["seed", "root_seed", "rho", "capacity", "omega"]
    objective = frame.pivot(index=index, columns="mechanism", values="J").reset_index()
    for benchmark in ("posted_price", "buyer_selected_menu"):
        objective[f"RAAP_vs_{benchmark}_absolute"] = objective["RAAP"] - objective[benchmark]
        objective[f"RAAP_vs_{benchmark}_pct"] = (
            100.0 * (objective["RAAP"] - objective[benchmark])
            / objective[benchmark].abs()
        )
    objective.to_csv(
        output_dir / "omega_raap_gain_seed_level.csv", index=False,
        float_format="%.17g",
    )
    gain_metrics = [
        "RAAP_vs_posted_price_absolute", "RAAP_vs_posted_price_pct",
        "RAAP_vs_buyer_selected_menu_absolute", "RAAP_vs_buyer_selected_menu_pct",
    ]
    objective.groupby(["rho", "capacity", "omega"], as_index=False)[gain_metrics].agg(
        ["mean", "std", "min", "max"]
    ).to_csv(
        output_dir / "omega_raap_gain_summary.csv", float_format="%.17g",
    )

    raap.groupby(["rho", "omega"], as_index=False).agg(
        runs=("seed", "size"),
        kappa_mean=("kappa", "mean"),
        kappa_median=("kappa", "median"),
        kappa_min=("kappa", "min"),
        kappa_max=("kappa", "max"),
    ).to_csv(
        output_dir / "omega_kappa_boundary.csv", index=False,
        float_format="%.17g",
    )

    allowance = objective[index + ["RAAP", "reputation_uniform"]].copy()
    allowance["RAAP_vs_reputation_uniform_absolute"] = (
        allowance["RAAP"] - allowance["reputation_uniform"]
    )
    allowance["RAAP_vs_reputation_uniform_pct"] = (
        100.0 * allowance["RAAP_vs_reputation_uniform_absolute"]
        / allowance["reputation_uniform"].abs()
    )
    allowance.groupby(["rho", "capacity", "omega"], as_index=False).agg(
        runs=("seed", "size"),
        gain_absolute_mean=("RAAP_vs_reputation_uniform_absolute", "mean"),
        gain_absolute_min=("RAAP_vs_reputation_uniform_absolute", "min"),
        gain_pct_mean=("RAAP_vs_reputation_uniform_pct", "mean"),
        positive_run_share=("RAAP_vs_reputation_uniform_absolute", lambda x: float(np.mean(x > 0.0))),
    ).to_csv(
        output_dir / "omega_allowance_flexibility.csv", index=False,
        float_format="%.17g",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--omegas", default=",".join(str(x) for x in DEFAULT_OMEGAS))
    parser.add_argument("--rhos", default=",".join(str(x) for x in DEFAULT_RHOS))
    parser.add_argument("--capacities", default=",".join(str(x) for x in DEFAULT_CAPACITIES))
    parser.add_argument("--seed-indices", default=",".join(str(x) for x in DEFAULT_SEED_INDICES))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--menu-search-mode", choices=("full", "audit"), default="audit",
        help="V7 buyer-menu search; audit is the formal 61-point specification",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data" / "omega_sensitivity",
    )
    args = parser.parse_args()

    omegas = _parse_grid(args.omegas, float)
    rhos = _parse_grid(args.rhos, float)
    capacities = _parse_grid(args.capacities, float)
    seed_indices = _parse_grid(args.seed_indices, int)
    if args.smoke:
        menu_search = MenuSearchConfig(
            threshold_points=11,
            coarse_keep=20,
            fit_finalists=60,
            refine_steps=(0.25,),
        )
        menu_search_mode = "smoke"
    elif args.menu_search_mode == "audit":
        menu_search = MenuSearchConfig(
            threshold_points=61,
            coarse_keep=200,
            fit_finalists=750,
            refine_steps=(0.25, 0.125, 0.0625),
        )
        menu_search_mode = "audit"
    else:
        menu_search = MenuSearchConfig()
        menu_search_mode = "full"

    output_dir = args.output_dir.resolve()
    run_dir = output_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "raap-v8-omega-step-4.5.4-v1",
        "omegas": list(omegas),
        "rhos": list(rhos),
        "capacities": list(capacities),
        "seed_indices": list(seed_indices),
        "root_seeds": [ROOT_SEED_BASE + x for x in seed_indices],
        "lambda": LAMBDA,
        "gamma": GAMMA,
        "fit_markets": FIT_MARKETS,
        "holdout_markets": HOLDOUT_MARKETS,
        "confirmation_markets": CONFIRMATION_MARKETS,
        "search": asdict(SearchConfig()),
        "menu_search": asdict(menu_search),
        "menu_search_mode": menu_search_mode,
        "smoke": bool(args.smoke),
        "workers": int(args.workers),
    }
    (output_dir / "omega_experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    tasks = [
        {
            "seed_index": seed_index,
            "rho": rho,
            "capacities": capacities,
            "omegas": omegas,
            "run_dir": str(run_dir),
            "menu_search": asdict(menu_search),
        }
        for seed_index in seed_indices
        for rho in rhos
    ]
    errors = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(_run_seed_rho, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                paths = future.result()
                print(
                    f"task complete seed={task['seed_index']} rho={task['rho']:+.1f}: "
                    f"{len(paths)} capacity checkpoints",
                    flush=True,
                )
            except Exception as exc:
                errors.append((task, repr(exc)))
                print(f"task failed {task}: {exc!r}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} task(s) failed: {errors}")

    expected_paths = [
        _checkpoint_path(run_dir, seed_index, rho, capacity)
        for seed_index in seed_indices
        for rho in rhos
        for capacity in capacities
    ]
    missing = [str(path) for path in expected_paths if not path.exists()]
    if missing:
        raise RuntimeError(f"missing checkpoints: {missing}")
    frame = pd.concat([pd.read_csv(path) for path in expected_paths], ignore_index=True)
    expected_rows = len(seed_indices) * len(rhos) * len(capacities) * len(omegas) * 5
    if len(frame) != expected_rows:
        raise RuntimeError(f"expected {expected_rows} rows; found {len(frame)}")
    frame.sort_values(
        ["rho", "capacity", "seed", "omega", "mechanism"]
    ).to_csv(
        output_dir / "omega_sensitivity_seed_level.csv", index=False,
        float_format="%.17g",
    )
    _aggregate(frame, output_dir)
    print(f"PASS: wrote {expected_rows} seed-level policy rows to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
