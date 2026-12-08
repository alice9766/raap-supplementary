"""One-seed score-noise comparison with outcome-calibrated exposure estimates.

Both designs use the noisy public score for ranking and critical payments.
The baseline design also maps that score directly into fit/selection exposure.
The outcome-calibrated design instead estimates rank-specific exposure from
independent Bernoulli incident outcomes generated from latent reputation.
Confirmation always settles expected exposure on latent reputation.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import MarketSamples, exposure_per_unit
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import per_market_payment_coefficients, prepare_markets
from ecr_raap.optimize import Policy, select_on_holdout
from ecr_raap.optimize_sla import candidates_for_table_sla, estimate_coefficients_sla
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits


SIGMAS = (0.0, 0.2, 0.4, 0.8)


def observed_sample(
    samples: MarketSamples, sigma: float, innovation: np.ndarray, cfg: ModelConfig
) -> MarketSamples:
    if sigma == 0.0:
        return samples
    e = np.asarray(samples.reliability, float)
    proxy = e * np.exp(float(sigma) * innovation - 0.5 * float(sigma) ** 2)
    return replace(
        samples, reliability=np.clip(proxy, cfg.reliability_floor, 1.0)
    )


def sorted_realized_exposure(
    observed: MarketSamples, outcomes: np.ndarray, kappa: float
) -> np.ndarray:
    scores = (
        np.asarray(observed.reliability, float) ** float(kappa)
        * np.asarray(observed.valuation, float)
    )
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(np.asarray(outcomes, float), order, axis=1)


def outcome_calibrated_table(prepared, table, sorted_outcomes):
    exposure = np.empty_like(table.exposure)
    for row, reserve in enumerate(table.reserve):
        admitted = prepared.sorted_scores >= float(reserve)
        exposure[row] = (sorted_outcomes * admitted).mean(axis=0)
    return replace(table, exposure=exposure)


def incident_outcomes(
    samples: MarketSamples, cfg: ModelConfig, gamma: float, seed: int
) -> np.ndarray:
    probability = exposure_per_unit(samples.reliability, cfg, gamma)
    return (
        np.random.default_rng(seed).random(probability.shape) < probability
    ).astype(float)


def evaluate_with_realized_outcomes(
    prepared, sorted_outcomes: np.ndarray, policy: Policy, lam: float
) -> dict[str, np.ndarray]:
    if policy.no_trade:
        z = np.zeros(prepared.markets)
        return {
            "revenue": z.copy(),
            "exposure": z.copy(),
            "objective": z.copy(),
            "admission_count": z.copy(),
        }
    admitted = prepared.sorted_scores >= float(policy.reserve)
    quota = np.asarray(policy.quota, float)
    revenue = per_market_payment_coefficients(prepared, policy.reserve) @ quota
    exposure = (sorted_outcomes * admitted) @ quota
    return {
        "revenue": revenue,
        "exposure": exposure,
        "objective": revenue - float(lam) * exposure,
        "admission_count": admitted.sum(axis=1).astype(float),
    }


def select_on_outcomes(candidates, prepared, sorted_outcomes, lam: float):
    scored = []
    for policy in candidates:
        out = evaluate_with_realized_outcomes(
            prepared[policy.kappa], sorted_outcomes[policy.kappa], policy, lam
        )
        scored.append((policy, out, float(out["objective"].mean())))
    best = max(item[2] for item in scored)
    eligible = [item for item in scored if item[2] >= best]
    eligible.sort(
        key=lambda item: (
            item[0].kappa,
            -float(item[1]["admission_count"].mean()),
            item[0].quota_levels,
            item[0].reserve_quantile,
        )
    )
    return eligible[0][0]


def select_baseline(tables, hold_prepared, cfg, kappas, lam, optimize_kappa, label):
    active = kappas if optimize_kappa else [0.0]
    finalists = []
    for kappa in active:
        candidates = candidates_for_table_sla(
            tables[kappa], kappa, lam, cfg, True, label
        )
        candidates = sorted(
            candidates,
            key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve),
        )[:5]
        policy, _ = select_on_holdout(
            candidates, hold_prepared, lam, tolerance_fraction=0.0
        )
        finalists.append(policy)
    selected, _ = select_on_holdout(
        finalists, hold_prepared, lam, tolerance_fraction=0.0
    )
    return selected


def select_calibrated(
    tables,
    hold_prepared,
    hold_sorted_outcomes,
    cfg,
    kappas,
    lam,
    optimize_kappa,
    label,
):
    active = kappas if optimize_kappa else [0.0]
    finalists = []
    for kappa in active:
        candidates = candidates_for_table_sla(
            tables[kappa], kappa, lam, cfg, True, label
        )
        candidates = sorted(
            candidates,
            key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve),
        )[:5]
        finalists.append(
            select_on_outcomes(
                candidates, hold_prepared, hold_sorted_outcomes, lam
            )
        )
    return select_on_outcomes(
        finalists, hold_prepared, hold_sorted_outcomes, lam
    )


def settle_on_latent(
    policy: Policy,
    latent: MarketSamples,
    observed: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    lam: float,
) -> tuple[float, float, float]:
    prepared = prepare_markets(observed, cfg, policy.kappa, gamma)
    scores = (
        np.asarray(observed.reliability, float) ** policy.kappa
        * np.asarray(observed.valuation, float)
    )
    order = np.argsort(-scores, axis=1, kind="stable")
    latent_e = np.take_along_axis(
        np.asarray(latent.reliability, float), order, axis=1
    )
    true_exposure = exposure_per_unit(latent_e, cfg, gamma)
    admitted = prepared.sorted_scores >= float(policy.reserve)
    quota = np.asarray(policy.quota, float)
    revenue = per_market_payment_coefficients(prepared, policy.reserve) @ quota
    exposure = (true_exposure * admitted) @ quota
    objective = revenue - float(lam) * exposure
    return float(objective.mean()), float(revenue.mean()), float(exposure.mean())


def run_seed(seed: int, fit_markets: int, holdout_markets: int, confirm_markets: int):
    rho = -0.4
    gamma = 2.0
    lam = 6.0
    cfg = ModelConfig(capacity=12.0)
    search = SearchConfig(
        kappa_min=0.0,
        kappa_max=1.0,
        kappa_points=31,
        reserve_points=31,
        top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )
    kappas = [float(x) for x in np.linspace(0.0, 1.0, 31)]
    split = make_market_splits(
        seed, cfg, rho, fit_markets, holdout_markets, confirm_markets
    )

    z_fit = np.random.default_rng(
        deterministic_seed(seed, "score-noise-fit")
    ).standard_normal(split.fit.reliability.shape)
    z_hold = np.random.default_rng(
        deterministic_seed(seed, "score-noise-holdout")
    ).standard_normal(split.holdout.reliability.shape)
    z_confirm = np.random.default_rng(
        deterministic_seed(seed, "score-noise-confirm")
    ).standard_normal(split.confirm.reliability.shape)
    incidents_fit = incident_outcomes(
        split.fit, cfg, gamma, deterministic_seed(seed, "incident-fit")
    )
    incidents_hold = incident_outcomes(
        split.holdout, cfg, gamma, deterministic_seed(seed, "incident-holdout")
    )

    rows = []
    for sigma in SIGMAS:
        observed_fit = observed_sample(split.fit, sigma, z_fit, cfg)
        observed_hold = observed_sample(split.holdout, sigma, z_hold, cfg)
        observed_confirm = observed_sample(split.confirm, sigma, z_confirm, cfg)
        fit_prepared = {
            k: prepare_markets(observed_fit, cfg, k, gamma) for k in kappas
        }
        hold_prepared = {
            k: prepare_markets(observed_hold, cfg, k, gamma) for k in kappas
        }
        baseline_tables = {
            k: estimate_coefficients_sla(fit_prepared[k], search, sla=MARGIN_ONLY)
            for k in kappas
        }
        fit_sorted_incidents = {
            k: sorted_realized_exposure(observed_fit, incidents_fit, k)
            for k in kappas
        }
        hold_sorted_incidents = {
            k: sorted_realized_exposure(observed_hold, incidents_hold, k)
            for k in kappas
        }
        calibrated_tables = {
            k: outcome_calibrated_table(
                fit_prepared[k], baseline_tables[k], fit_sorted_incidents[k]
            )
            for k in kappas
        }

        policies = {
            "proxy_score": {
                "RAAP": select_baseline(
                    baseline_tables, hold_prepared, cfg, kappas, lam, True, "RAAP"
                ),
                "RANK": select_baseline(
                    baseline_tables,
                    hold_prepared,
                    cfg,
                    kappas,
                    lam,
                    False,
                    "rank_allowance",
                ),
            },
            "realized_incidents": {
                "RAAP": select_calibrated(
                    calibrated_tables,
                    hold_prepared,
                    hold_sorted_incidents,
                    cfg,
                    kappas,
                    lam,
                    True,
                    "RAAP_outcome_calibrated",
                ),
                "RANK": select_calibrated(
                    calibrated_tables,
                    hold_prepared,
                    hold_sorted_incidents,
                    cfg,
                    kappas,
                    lam,
                    False,
                    "rank_allowance_outcome_calibrated",
                ),
            },
        }

        for information_set, selected in policies.items():
            raap = settle_on_latent(
                selected["RAAP"], split.confirm, observed_confirm, cfg, gamma, lam
            )
            rank = settle_on_latent(
                selected["RANK"], split.confirm, observed_confirm, cfg, gamma, lam
            )
            rows.append(
                {
                    "rho": rho,
                    "capacity": 12.0,
                    "lam": lam,
                    "gamma": gamma,
                    "sigma": sigma,
                    "seed": seed,
                    "information_set": information_set,
                    "fit_markets": fit_markets,
                    "holdout_markets": holdout_markets,
                    "confirmation_markets": confirm_markets,
                    "kappa_RAAP": selected["RAAP"].kappa,
                    "reserve_q_RAAP": selected["RAAP"].reserve_quantile,
                    "J_RAAP": raap[0],
                    "R_RAAP": raap[1],
                    "L_RAAP": raap[2],
                    "J_RANK": rank[0],
                    "delta_rep": 100.0 * (raap[0] - rank[0]) / abs(rank[0]),
                }
            )
        print(
            f"seed={seed} sigma={sigma:.1f} "
            f"k_proxy={policies['proxy_score']['RAAP'].kappa:.3f} "
            f"k_inc={policies['realized_incidents']['RAAP'].kappa:.3f}",
            flush=True,
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fit-markets", type=int, default=800)
    parser.add_argument("--holdout-markets", type=int, default=1800)
    parser.add_argument("--confirmation-markets", type=int, default=2400)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "outcome_calibrated_noise_runs",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = run_seed(
        args.seed,
        args.fit_markets,
        args.holdout_markets,
        args.confirmation_markets,
    )
    path = args.output_dir / f"outcome_calibrated_noise_seed_{args.seed}.csv"
    result.to_csv(path, index=False)
    print(path)


if __name__ == "__main__":
    main()
