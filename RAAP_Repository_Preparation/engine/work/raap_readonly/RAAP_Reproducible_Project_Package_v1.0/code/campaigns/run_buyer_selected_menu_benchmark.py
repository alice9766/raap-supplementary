"""Reproduce the reported buyer-selected posted-menu benchmark.

The formal reported specification uses the 61-point ``audit`` search.  The
smoke mode is retained only for a fast code-path test.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.baseline_fixed_plan import (  # noqa: E402
    evaluate_fixed_plan,
    fit_fixed_plan_candidates,
    select_fixed_plan_on_holdout,
)
from ecr_raap.baseline_posted_menu import (  # noqa: E402
    MenuSearchConfig,
    PostedMenuPolicy,
    evaluate_posted_menu,
    fit_strict_menu_candidates,
    fixed_plan_to_menu,
    select_posted_menu_on_holdout,
)
from ecr_raap.config import ModelConfig, SearchConfig  # noqa: E402
from ecr_raap.mechanism import prepare_markets  # noqa: E402
from ecr_raap.optimize import Policy, evaluate_policy, select_on_holdout  # noqa: E402
from ecr_raap.optimize_sla import (  # noqa: E402
    candidates_for_table_sla,
    estimate_coefficients_sla,
)
from ecr_raap.sla_admission import MARGIN_ONLY  # noqa: E402
from ecr_raap.splits import make_market_splits  # noqa: E402


RHOS = (-0.4, 0.0, 0.4)


def menu_search(mode: str) -> MenuSearchConfig:
    if mode == "smoke":
        return MenuSearchConfig(
            threshold_points=11,
            coarse_keep=30,
            fit_finalists=80,
            refine_steps=(0.25,),
        )
    if mode == "full":
        return MenuSearchConfig()
    if mode == "audit":
        return MenuSearchConfig(
            threshold_points=61,
            coarse_keep=200,
            fit_finalists=750,
            refine_steps=(0.25, 0.125, 0.0625),
        )
    raise ValueError(f"unknown search mode: {mode}")


def select_raap_at_frozen_kappa(
    split,
    cfg: ModelConfig,
    kappa: float,
    gamma: float,
    liability_price: float,
) -> Policy:
    search = SearchConfig(
        kappa_min=0.0,
        kappa_max=1.0,
        kappa_points=31,
        reserve_points=31,
        top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )
    fit = prepare_markets(split.fit, cfg, kappa, gamma)
    holdout = prepare_markets(split.holdout, cfg, kappa, gamma)
    table = estimate_coefficients_sla(fit, search, sla=MARGIN_ONLY)
    candidates = candidates_for_table_sla(
        table, kappa, liability_price, cfg, True, "RAAP"
    )
    candidates = sorted(
        candidates,
        key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve),
    )[: search.top_reserves_per_kappa]
    selected, _ = select_on_holdout(
        candidates, {kappa: holdout}, liability_price, tolerance_fraction=0.0
    )
    return selected


def _menu_record(
    rho: float,
    seed: int,
    label: str,
    policy: PostedMenuPolicy,
    fit_j: float,
    holdout_j: float,
    confirm: dict[str, np.ndarray],
    capacity: float,
) -> dict:
    return {
        "rho": rho,
        "seed": seed,
        "policy": label,
        "effective_tiers": policy.effective_tiers,
        "thresholds": json.dumps(policy.thresholds.tolist()),
        "threshold_quantiles": json.dumps(policy.threshold_quantiles.tolist()),
        "allowances": json.dumps(policy.allowances.tolist()),
        "total_prices": json.dumps(policy.total_prices.tolist()),
        "source": policy.source,
        "policy_hash": policy.policy_hash,
        "fit_J": float(fit_j),
        "holdout_J": float(holdout_j),
        "confirmation_J": float(np.mean(confirm["objective"])),
        "confirmation_revenue": float(np.mean(confirm["revenue"])),
        "confirmation_exposure": float(np.mean(confirm["exposure"])),
        "design_violation": float(policy.design_violation),
        "confirmation_violation": float(
            np.mean(confirm["realized_quota"] > capacity + 1e-12)
        ),
        "confirmation_mean_allowance": float(np.mean(confirm["realized_quota"])),
        "confirmation_mean_admission": float(np.mean(confirm["admission_count"])),
    }


def run_seed(
    seed: int,
    mode: str,
    kappa_summary: pd.DataFrame,
    fit_markets: int,
    holdout_markets: int,
    confirmation_markets: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = ModelConfig(capacity=12.0)
    gamma = 2.0
    lam = 6.0
    search = menu_search(mode)
    summary_rows: list[dict] = []
    policy_rows: list[dict] = []
    metadata: dict = {
        "status": "reported benchmark",
        "seed": seed,
        "search_mode": mode,
        "fit_markets": fit_markets,
        "holdout_markets": holdout_markets,
        "confirmation_markets": confirmation_markets,
        "capacity": cfg.capacity,
        "lambda": lam,
        "gamma": gamma,
        "eps_design": MARGIN_ONLY.eps_design,
        "eps_report": MARGIN_ONLY.eps_report,
        "menu_search": asdict(search),
        "scenarios": [],
    }

    for rho in RHOS:
        frozen = kappa_summary[
            (kappa_summary["seed"].astype(int) == int(seed))
            & np.isclose(kappa_summary["rho"].astype(float), rho)
        ]
        if len(frozen) != 1:
            raise ValueError(f"missing unique frozen RAAP row for seed={seed}, rho={rho}")
        frozen = frozen.iloc[0]
        split = make_market_splits(
            seed, cfg, rho, fit_markets, holdout_markets, confirmation_markets
        )

        fixed_candidates, _, fixed_meta = fit_fixed_plan_candidates(
            split.fit, cfg, gamma, lam, MARGIN_ONLY
        )
        fixed_selected, fixed_hold = select_fixed_plan_on_holdout(
            fixed_candidates, split.holdout, cfg, gamma, lam
        )
        one_candidates = [fixed_plan_to_menu(p, split.fit, cfg) for p in fixed_candidates]
        one_selected = fixed_plan_to_menu(fixed_selected, split.fit, cfg)
        one_confirm = evaluate_posted_menu(
            split.confirm, cfg, gamma, one_selected, lam
        )
        fixed_confirm = evaluate_fixed_plan(
            split.confirm, cfg, gamma, fixed_selected, lam
        )
        for key in (
            "revenue", "exposure", "objective", "realized_quota", "admission_count"
        ):
            if not np.allclose(one_confirm[key], fixed_confirm[key], rtol=0.0, atol=1e-12):
                raise AssertionError(f"single-tier reconstruction changed {key}")

        strict_two, two_meta = fit_strict_menu_candidates(
            split.fit, cfg, gamma, lam, 2, search
        )
        strict_three, three_meta = fit_strict_menu_candidates(
            split.fit, cfg, gamma, lam, 3, search
        )
        two_selected, two_hold = select_posted_menu_on_holdout(
            one_candidates + strict_two, split.holdout, cfg, gamma, lam
        )
        three_selected, three_hold = select_posted_menu_on_holdout(
            one_candidates + strict_two + strict_three,
            split.holdout, cfg, gamma, lam,
        )
        one_hold_j = float(np.mean(fixed_hold["objective"]))
        two_hold_j = float(np.mean(two_hold["objective"]))
        three_hold_j = float(np.mean(three_hold["objective"]))
        if two_hold_j < one_hold_j - 1e-9 or three_hold_j < two_hold_j - 1e-9:
            raise AssertionError("nested posted-menu classes failed holdout dominance")
        if two_selected.design_violation > MARGIN_ONLY.eps_design + 1e-12:
            raise AssertionError("selected two-tier menu violates design tolerance")
        if three_selected.design_violation > MARGIN_ONLY.eps_design + 1e-12:
            raise AssertionError("selected three-tier menu violates design tolerance")

        two_confirm = evaluate_posted_menu(
            split.confirm, cfg, gamma, two_selected, lam
        )
        three_confirm = evaluate_posted_menu(
            split.confirm, cfg, gamma, three_selected, lam
        )

        kappa = float(frozen["kappa_baseline"])
        raap = select_raap_at_frozen_kappa(split, cfg, kappa, gamma, lam)
        if not np.isclose(
            raap.reserve_quantile, float(frozen["reserve_q_baseline"]), atol=1e-12
        ):
            raise AssertionError("reconstructed RAAP reserve differs from frozen run")
        raap_confirm = evaluate_policy(
            prepare_markets(split.confirm, cfg, raap.kappa, gamma), raap, lam
        )
        if not np.isclose(
            np.mean(raap_confirm["objective"]), float(frozen["J_baseline"]), atol=1e-9
        ):
            raise AssertionError("reconstructed RAAP objective differs from frozen run")

        menu_records = [
            _menu_record(
                rho, seed, "POSTED_1", one_selected,
                one_selected.fit_objective, one_hold_j, one_confirm, cfg.capacity,
            ),
            _menu_record(
                rho, seed, "POSTED_UP_TO_2", two_selected,
                two_selected.fit_objective, two_hold_j, two_confirm, cfg.capacity,
            ),
            _menu_record(
                rho, seed, "POSTED_UP_TO_3", three_selected,
                three_selected.fit_objective, three_hold_j, three_confirm, cfg.capacity,
            ),
        ]
        policy_rows.extend(menu_records)

        j1 = float(np.mean(one_confirm["objective"]))
        j2 = float(np.mean(two_confirm["objective"]))
        j3 = float(np.mean(three_confirm["objective"]))
        jr = float(np.mean(raap_confirm["objective"]))
        summary_rows.append({
            "rho": rho,
            "seed": seed,
            "search_mode": mode,
            "fit_hash": split.fit_hash,
            "holdout_hash": split.holdout_hash,
            "confirmation_hash": split.confirm_hash,
            "J_posted_1": j1,
            "J_posted_up_to_2": j2,
            "J_posted_up_to_3": j3,
            "J_RAAP": jr,
            "menu2_vs_single_absolute": j2 - j1,
            "menu2_vs_single_pct": 100.0 * (j2 - j1) / abs(j1),
            "menu3_vs_single_absolute": j3 - j1,
            "menu3_vs_single_pct": 100.0 * (j3 - j1) / abs(j1),
            "RAAP_vs_menu3_absolute": jr - j3,
            "RAAP_vs_menu3_pct": 100.0 * (jr - j3) / abs(j3),
            "RAAP_vs_single_pct": 100.0 * (jr - j1) / abs(j1),
            "tiers_selected_menu2": two_selected.effective_tiers,
            "tiers_selected_menu3": three_selected.effective_tiers,
            "design_violation_menu2": two_selected.design_violation,
            "design_violation_menu3": three_selected.design_violation,
            "confirm_violation_menu2": float(
                np.mean(two_confirm["realized_quota"] > cfg.capacity + 1e-12)
            ),
            "confirm_violation_menu3": float(
                np.mean(three_confirm["realized_quota"] > cfg.capacity + 1e-12)
            ),
            "confirm_violation_RAAP": float(
                np.mean(raap_confirm["realized_quota"] > cfg.capacity + 1e-12)
            ),
            "single_tier_reconstruction_max_abs": max(
                float(np.max(np.abs(one_confirm[k] - fixed_confirm[k])))
                for k in ("revenue", "exposure", "objective", "realized_quota")
            ),
            "nested_holdout_verified": True,
            "common_confirmation_verified": True,
            "RAAP_policy_hash": json.dumps({
                "kappa": raap.kappa,
                "reserve": raap.reserve,
                "quota": np.asarray(raap.quota).tolist(),
            }, sort_keys=True),
        })
        metadata["scenarios"].append({
            "rho": rho,
            "split_hashes": split.as_protocol_record(),
            "fixed_metadata": fixed_meta,
            "two_tier_metadata": two_meta,
            "three_tier_metadata": three_meta,
        })
        print(
            f"seed={seed} rho={rho:+.1f} "
            f"J1={j1:.4f} J2={j2:.4f} J3={j3:.4f} J_RAAP={jr:.4f} "
            f"RAAP-vs-3={100.0 * (jr-j3)/abs(j3):.2f}%",
            flush=True,
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(policy_rows), metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--search-mode", choices=("smoke", "full", "audit"), default="full"
    )
    parser.add_argument("--fit-markets", type=int, default=800)
    parser.add_argument("--holdout-markets", type=int, default=1800)
    parser.add_argument("--confirmation-markets", type=int, default=2400)
    parser.add_argument(
        "--kappa-summary", type=Path,
        default=ROOT / "data" / "kappa_extension_summary.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data" / "buyer_selected_menu_runs",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen = pd.read_csv(args.kappa_summary)
    summary, policies, metadata = run_seed(
        args.seed, args.search_mode, frozen,
        args.fit_markets, args.holdout_markets, args.confirmation_markets,
    )
    stem = f"buyer_selected_menu_seed_{args.seed}"
    summary_path = args.output_dir / f"{stem}.csv"
    policy_path = args.output_dir / f"{stem}_policies.csv"
    metadata_path = args.output_dir / f"{stem}_metadata.json"
    summary.to_csv(summary_path, index=False)
    policies.to_csv(policy_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(summary_path, flush=True)
    print(policy_path, flush=True)
    print(metadata_path, flush=True)


if __name__ == "__main__":
    main()
