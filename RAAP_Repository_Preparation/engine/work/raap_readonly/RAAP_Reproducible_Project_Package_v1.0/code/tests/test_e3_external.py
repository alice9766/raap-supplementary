from __future__ import annotations

import math

import numpy as np

from ecr_raap.baseline_fixed_plan import FixedPlanPolicy
from ecr_raap.baselines_omega import evaluate_fixed_plan_omega
from ecr_raap.config import ModelConfig
from ecr_raap.e3_external import (
    mean_matched_lognormal_mu,
    posted_buyer_metrics,
    ranked_buyer_metrics,
    student_t_interval,
    truncated_lognormal_mean,
)
from ecr_raap.environment import sample_markets
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import OmegaPolicy, evaluate_policy_omega


def test_mean_matching_preserves_reference_truncated_mean() -> None:
    quantile = 0.9995
    reference = truncated_lognormal_mean(1.5, 0.85, quantile)
    expected = {0.55: 1.7057118042623116, 1.15: 1.2089280960027216}
    for sigma, locked_mu in expected.items():
        mu = mean_matched_lognormal_mu(1.5, 0.85, sigma, quantile)
        assert abs(mu - locked_mu) <= 1e-14
        assert abs(truncated_lognormal_mean(mu, sigma, quantile) - reference) <= 1e-12


def test_ranked_buyer_accounting_identities() -> None:
    cfg = ModelConfig(n_buyers=4, capacity=3.0)
    samples = sample_markets(80, cfg, -0.4, 112233)
    policy = OmegaPolicy(
        policy_class="RAAP",
        kappa=0.5,
        reserve=0.0,
        reserve_quantile=0.0,
        quota=np.array([1.25, 0.75, 0.5, 0.5]),
        fit_objective=0.0,
        fit_revenue=0.0,
        fit_exposure=0.0,
        fit_capacity=0.0,
        quota_levels=3,
        positive_upgrades=2,
        no_trade=False,
        fit_exceedance=0.0,
        fit_exceedance_probability=0.0,
        omega=1.0,
        capacity_limit=cfg.capacity,
    )
    outcomes = evaluate_policy_omega(
        prepare_markets(samples, cfg, policy.kappa, 2.0),
        policy,
        6.0,
        omega=1.0,
        cfg=cfg,
    )
    metrics = ranked_buyer_metrics(samples, cfg, 2.0, policy, outcomes, 6.0, 1.0)
    assert metrics["minimum_buyer_surplus"] >= -1e-10
    assert metrics["payment_identity_max_residual"] <= 1e-10
    assert metrics["provider_identity_max_residual"] <= 1e-10
    assert metrics["transfer_identity_max_residual"] <= 1e-10


def test_posted_buyer_accounting_identities() -> None:
    cfg = ModelConfig(n_buyers=4, capacity=3.0)
    samples = sample_markets(80, cfg, 0.4, 445566)
    policy = FixedPlanPolicy(
        price=2.0,
        quota=0.75,
        k_eps_fit=4,
        fit_objective=0.0,
        fit_revenue=0.0,
        fit_exposure=0.0,
        price_quantile=0.25,
    )
    outcomes = evaluate_fixed_plan_omega(samples, cfg, 2.0, policy, 6.0, 1.0)
    metrics = posted_buyer_metrics(samples, policy, outcomes, 6.0, 1.0)
    assert metrics["minimum_buyer_surplus"] >= -1e-10
    assert metrics["payment_identity_max_residual"] <= 1e-10
    assert metrics["provider_identity_max_residual"] <= 1e-10
    assert metrics["transfer_identity_max_residual"] <= 1e-10


def test_bonferroni_student_interval_is_wider_than_pointwise() -> None:
    values = np.arange(1.0, 21.0)
    mean1, se1, low1, high1 = student_t_interval(values, family_size=1)
    mean30, se30, low30, high30 = student_t_interval(values, family_size=30)
    assert math.isclose(mean1, mean30)
    assert math.isclose(se1, se30)
    assert low30 < low1 < mean1 < high1 < high30
