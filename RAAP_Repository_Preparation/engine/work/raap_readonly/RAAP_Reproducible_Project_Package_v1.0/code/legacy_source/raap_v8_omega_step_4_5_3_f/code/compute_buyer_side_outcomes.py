"""Buyer-side and distributional outcomes for the benchmark environments.

This is a reporting extension of the existing simulation, not a new model.
For every frozen benchmark policy it records gross buyer value, payments,
buyer surplus, and transfer-free welfare on the confirmation markets.  It
also reports admission and quota incidence by ex ante reputation quartile.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.baseline_fixed_plan import (
    evaluate_fixed_plan,
    fit_fixed_plan_candidates,
    select_fixed_plan_on_holdout,
)
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import MarketSamples, exposure_per_unit
from ecr_raap.mechanism import (
    per_market_payment_coefficients,
    prepare_markets,
)
from ecr_raap.optimize import Policy, evaluate_policy, select_on_holdout
from ecr_raap.optimize_sla import candidates_for_table_sla, estimate_coefficients_sla
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits


POLICY_ORDER = ("RAAP", "RANK", "POSTED")
QUARTILE_LABELS = ("Q1 (lowest)", "Q2", "Q3", "Q4 (highest)")


def select_rank_policy(
    samples_fit: MarketSamples,
    samples_holdout: MarketSamples,
    cfg: ModelConfig,
    search: SearchConfig,
    kappa: float,
    gamma: float,
    lam: float,
    label: str,
) -> Policy:
    fit = prepare_markets(samples_fit, cfg, kappa, gamma)
    hold = prepare_markets(samples_holdout, cfg, kappa, gamma)
    table = estimate_coefficients_sla(fit, search, sla=MARGIN_ONLY)
    candidates = candidates_for_table_sla(table, kappa, lam, cfg, True, label)
    candidates = sorted(
        candidates,
        key=lambda p: (-p.fit_objective, p.reserve_quantile, p.reserve),
    )[:5]
    selected, _ = select_on_holdout(
        candidates, {kappa: hold}, lam, tolerance_fraction=0.0
    )
    return selected


def rank_policy_buyer_arrays(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: Policy,
) -> dict[str, np.ndarray]:
    """Return sorted buyer-level allocation, payment, and value arrays."""
    kappa = float(policy.kappa)
    scale = np.asarray(samples.reliability, float) ** kappa
    scores = scale * np.asarray(samples.valuation, float)
    order = np.argsort(-scores, axis=1, kind="stable")

    sorted_scores = np.take_along_axis(scores, order, axis=1)
    sorted_value = np.take_along_axis(np.asarray(samples.valuation, float), order, axis=1)
    sorted_reliability = np.take_along_axis(
        np.asarray(samples.reliability, float), order, axis=1
    )
    sorted_inverse_scale = np.take_along_axis(1.0 / scale, order, axis=1)
    sorted_exposure = exposure_per_unit(sorted_reliability, cfg, gamma)

    quota = np.asarray(policy.quota, float)
    admitted = sorted_scores >= float(policy.reserve)
    allocation = admitted * quota[None, :]

    # For the buyer occupying rank j, removing that buyer makes the rival at
    # layer m>=j equal to the overall score at rank m+1.  The tail sum below
    # is exactly the layered critical-payment formula, vectorized by rank.
    increments = quota[:-1] - quota[1:]
    layer_terms = increments[None, :] * np.maximum(
        float(policy.reserve), sorted_scores[:, 1:]
    )
    tail = np.cumsum(layer_terms[:, ::-1], axis=1)[:, ::-1]
    score_payment = np.full_like(sorted_scores, quota[-1] * float(policy.reserve))
    score_payment[:, :-1] += tail
    payment = admitted * score_payment * sorted_inverse_scale
    gross_value = sorted_value * allocation

    # Internal identity check against the production aggregate-payment code.
    prepared = prepare_markets(samples, cfg, kappa, gamma)
    aggregate_payment = per_market_payment_coefficients(
        prepared, float(policy.reserve)
    ) @ quota
    if not np.allclose(payment.sum(axis=1), aggregate_payment, rtol=1e-10, atol=1e-10):
        raise AssertionError("buyer-level payments do not reproduce aggregate revenue")

    return {
        "reliability": sorted_reliability,
        "admitted": admitted,
        "allocation": allocation,
        "payment": payment,
        "gross_value": gross_value,
        "buyer_surplus": gross_value - payment,
        "exposure": sorted_exposure * allocation,
    }


def posted_buyer_arrays(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    price: float,
    quota: float,
) -> dict[str, np.ndarray]:
    value = np.asarray(samples.valuation, float)
    reliability = np.asarray(samples.reliability, float)
    admitted = value >= float(price)
    allocation = admitted * float(quota)
    payment = admitted * float(price) * float(quota)
    gross_value = value * allocation
    return {
        "reliability": reliability,
        "admitted": admitted,
        "allocation": allocation,
        "payment": payment,
        "gross_value": gross_value,
        "buyer_surplus": gross_value - payment,
        "exposure": exposure_per_unit(reliability, cfg, gamma) * allocation,
    }


def reputation_cutoffs(cfg: ModelConfig) -> np.ndarray:
    raw = beta_dist.ppf([0.25, 0.50, 0.75], cfg.reliability_a, cfg.reliability_b)
    return cfg.reliability_floor + (1.0 - cfg.reliability_floor) * raw


def summarize_policy(
    arrays: dict[str, np.ndarray],
    cutoffs: np.ndarray,
    rho: float,
    seed: int,
    label: str,
    lam: float,
) -> tuple[dict, list[dict]]:
    payment_market = arrays["payment"].sum(axis=1)
    gross_market = arrays["gross_value"].sum(axis=1)
    buyer_surplus_market = arrays["buyer_surplus"].sum(axis=1)
    exposure_market = arrays["exposure"].sum(axis=1)
    allocation_market = arrays["allocation"].sum(axis=1)

    if np.min(arrays["buyer_surplus"]) < -1e-8:
        raise AssertionError("negative realized buyer surplus violates ex post IR")

    provider_objective = payment_market - lam * exposure_market
    welfare = gross_market - lam * exposure_market
    if not np.allclose(
        welfare, provider_objective + buyer_surplus_market, rtol=1e-11, atol=1e-11
    ):
        raise AssertionError("transfer-free welfare identity failed")

    overall = {
        "rho": rho,
        "seed": seed,
        "policy": label,
        "gross_buyer_value": float(gross_market.mean()),
        "payment_revenue": float(payment_market.mean()),
        "buyer_surplus": float(buyer_surplus_market.mean()),
        "exposure": float(exposure_market.mean()),
        "provider_objective": float(provider_objective.mean()),
        "social_welfare": float(welfare.mean()),
        "mean_admission_count": float(arrays["admitted"].sum(axis=1).mean()),
        "mean_allocated_quota": float(allocation_market.mean()),
        "negative_utility_count": int(np.sum(arrays["buyer_surplus"] < -1e-8)),
    }

    groups = np.digitize(arrays["reliability"], cutoffs, right=False)
    total_quota = float(arrays["allocation"].sum())
    total_surplus = float(arrays["buyer_surplus"].sum())
    incidence: list[dict] = []
    for q in range(4):
        mask = groups == q
        population = int(mask.sum())
        admitted = int((arrays["admitted"] & mask).sum())
        allocated = float((arrays["allocation"] * mask).sum())
        surplus = float((arrays["buyer_surplus"] * mask).sum())
        incidence.append(
            {
                "rho": rho,
                "seed": seed,
                "policy": label,
                "reputation_quartile": q + 1,
                "quartile_label": QUARTILE_LABELS[q],
                "population_count": population,
                "admission_rate": admitted / population,
                "mean_quota_per_potential_buyer": allocated / population,
                "quota_share": allocated / total_quota if total_quota > 0 else np.nan,
                "buyer_surplus_share": surplus / total_surplus if total_surplus > 0 else np.nan,
            }
        )
    return overall, incidence


def ci(values: pd.Series) -> tuple[float, float, float]:
    x = values.to_numpy(float)
    mean = float(x.mean())
    half = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return mean, mean - half, mean + half


def aggregate_with_ci(frame: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for group_key, group in frame.groupby(keys, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = dict(zip(keys, group_key))
        row["runs"] = len(group)
        for metric in metrics:
            mean, lo, hi = ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kappa-summary",
        type=Path,
        default=ROOT / "data" / "kappa_extension_summary.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data" / "buyer_side"
    )
    parser.add_argument("--fit-markets", type=int, default=800)
    parser.add_argument("--holdout-markets", type=int, default=1800)
    parser.add_argument("--confirmation-markets", type=int, default=2400)
    args = parser.parse_args()

    selected = pd.read_csv(args.kappa_summary)
    cfg = ModelConfig(capacity=12.0)
    search = SearchConfig(
        kappa_min=0.0,
        kappa_max=1.0,
        kappa_points=31,
        reserve_points=31,
        top_reserves_per_kappa=5,
        near_optimal_tolerance=0.0,
    )
    gamma = 2.0
    lam = 6.0
    cutoffs = reputation_cutoffs(cfg)
    overall_rows: list[dict] = []
    incidence_rows: list[dict] = []
    policy_rows: list[dict] = []

    for record in selected.itertuples(index=False):
        seed = int(record.seed)
        rho = float(record.rho)
        kappa = float(record.kappa_baseline)
        split = make_market_splits(
            seed,
            cfg,
            rho,
            args.fit_markets,
            args.holdout_markets,
            args.confirmation_markets,
        )
        raap = select_rank_policy(
            split.fit, split.holdout, cfg, search, kappa, gamma, lam, "RAAP"
        )
        rank = select_rank_policy(
            split.fit, split.holdout, cfg, search, 0.0, gamma, lam, "rank_allowance"
        )
        fixed, _, _ = fit_fixed_plan_candidates(
            split.fit, cfg, gamma, lam, MARGIN_ONLY
        )
        posted, _ = select_fixed_plan_on_holdout(
            fixed, split.holdout, cfg, gamma, lam
        )

        if abs(raap.reserve_quantile - float(record.reserve_q_baseline)) > 1e-10:
            raise AssertionError("reconstructed RAAP reserve does not match M2 run")

        policies = {
            "RAAP": rank_policy_buyer_arrays(split.confirm, cfg, gamma, raap),
            "RANK": rank_policy_buyer_arrays(split.confirm, cfg, gamma, rank),
            "POSTED": posted_buyer_arrays(
                split.confirm, cfg, gamma, posted.price, posted.quota
            ),
        }
        production_raap = evaluate_policy(
            prepare_markets(split.confirm, cfg, raap.kappa, gamma), raap, lam
        )
        production_posted = evaluate_fixed_plan(
            split.confirm, cfg, gamma, posted, lam
        )

        for label in POLICY_ORDER:
            overall, incidence = summarize_policy(
                policies[label], cutoffs, rho, seed, label, lam
            )
            overall_rows.append(overall)
            incidence_rows.extend(incidence)

        if not np.isclose(
            overall_rows[-3]["provider_objective"],
            float(production_raap["objective"].mean()),
            atol=1e-10,
        ):
            raise AssertionError("RAAP buyer-side reconstruction changed objective")
        if not np.isclose(
            overall_rows[-1]["provider_objective"],
            float(production_posted["objective"].mean()),
            atol=1e-10,
        ):
            raise AssertionError("posted-price buyer-side reconstruction changed objective")

        policy_rows.extend(
            [
                {
                    "rho": rho,
                    "seed": seed,
                    "policy": "RAAP",
                    "kappa": raap.kappa,
                    "reserve": raap.reserve,
                    "reserve_quantile": raap.reserve_quantile,
                    "quota": json.dumps(np.asarray(raap.quota, float).tolist()),
                },
                {
                    "rho": rho,
                    "seed": seed,
                    "policy": "RANK",
                    "kappa": rank.kappa,
                    "reserve": rank.reserve,
                    "reserve_quantile": rank.reserve_quantile,
                    "quota": json.dumps(np.asarray(rank.quota, float).tolist()),
                },
                {
                    "rho": rho,
                    "seed": seed,
                    "policy": "POSTED",
                    "kappa": 0.0,
                    "reserve": posted.price,
                    "reserve_quantile": posted.price_quantile,
                    "quota": json.dumps([posted.quota] * cfg.n_buyers),
                },
            ]
        )
        print(
            f"seed={seed} rho={rho:+.1f} kappa={raap.kappa:.3f} "
            f"U={overall_rows[-3]['buyer_surplus']:.3f} "
            f"W={overall_rows[-3]['social_welfare']:.3f}",
            flush=True,
        )

    overall = pd.DataFrame(overall_rows)
    incidence = pd.DataFrame(incidence_rows)
    policy = pd.DataFrame(policy_rows)
    overall_summary = aggregate_with_ci(
        overall,
        ["rho", "policy"],
        [
            "gross_buyer_value",
            "payment_revenue",
            "buyer_surplus",
            "provider_objective",
            "social_welfare",
            "mean_admission_count",
            "mean_allocated_quota",
        ],
    )
    incidence_summary = aggregate_with_ci(
        incidence,
        ["rho", "policy", "reputation_quartile", "quartile_label"],
        [
            "admission_rate",
            "mean_quota_per_potential_buyer",
            "quota_share",
            "buyer_surplus_share",
        ],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    overall.to_csv(args.output_dir / "buyer_outcomes_seed_level.csv", index=False)
    incidence.to_csv(args.output_dir / "reputation_incidence_seed_level.csv", index=False)
    policy.to_csv(args.output_dir / "selected_policies.csv", index=False)
    overall_summary.to_csv(args.output_dir / "buyer_outcomes_summary.csv", index=False)
    incidence_summary.to_csv(
        args.output_dir / "reputation_incidence_summary.csv", index=False
    )
    pd.DataFrame(
        {
            "cutoff": ["Q1/Q2", "Q2/Q3", "Q3/Q4"],
            "reputation": cutoffs,
        }
    ).to_csv(args.output_dir / "reputation_quartile_cutoffs.csv", index=False)

    print("\nOverall benchmark means:")
    print(
        overall.groupby(["rho", "policy"])[
            ["buyer_surplus", "provider_objective", "social_welfare"]
        ].mean()
    )
    print("\nRAAP reputation incidence means:")
    print(
        incidence[incidence.policy == "RAAP"]
        .groupby(["rho", "quartile_label"])[["admission_rate", "quota_share"]]
        .mean()
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
