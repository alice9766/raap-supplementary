"""Locked helpers for the S4-P1 E3 external-robustness experiment.

The module contains only pre-result design calculations, buyer-side accounting,
and the predeclared Student-t interval rules.  Policy selection remains in the
production omega optimizer.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, t as student_t

from .baseline_fixed_plan import FixedPlanPolicy
from .config import ModelConfig
from .environment import MarketSamples
from .mechanism import per_market_payment_coefficients, prepare_markets
from .optimize_omega import OmegaPolicy


def truncated_lognormal_mean(mu: float, sigma: float, quantile: float) -> float:
    """Mean of Lognormal(mu, sigma) conditional on its lower ``quantile`` mass."""
    if not np.isfinite(mu):
        raise ValueError("mu must be finite")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be positive and finite")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie strictly between zero and one")
    cutoff_z = float(norm.ppf(float(quantile)))
    return float(
        math.exp(float(mu) + 0.5 * float(sigma) ** 2)
        * norm.cdf(cutoff_z - float(sigma))
        / float(quantile)
    )


def mean_matched_lognormal_mu(
    reference_mu: float,
    reference_sigma: float,
    target_sigma: float,
    quantile: float,
) -> float:
    """Unique mu matching the truncated mean of the reference distribution."""
    target_mean = truncated_lognormal_mean(
        reference_mu, reference_sigma, quantile
    )
    cutoff_z = float(norm.ppf(float(quantile)))
    return float(
        math.log(
            target_mean
            * float(quantile)
            / float(norm.cdf(cutoff_z - float(target_sigma)))
        )
        - 0.5 * float(target_sigma) ** 2
    )


def ranked_buyer_metrics(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: OmegaPolicy,
    outcomes: dict[str, np.ndarray],
    liability_price: float,
    omega: float,
) -> dict[str, float]:
    """Return U, G, and T for a frozen score-ranked policy."""
    if policy.no_trade:
        gross_market = np.zeros(samples.markets, dtype=float)
        surplus_market = np.zeros(samples.markets, dtype=float)
        minimum_buyer_surplus = 0.0
        payment_residual = 0.0
    else:
        scale = np.asarray(samples.reliability, dtype=float) ** float(policy.kappa)
        scores = scale * np.asarray(samples.valuation, dtype=float)
        order = np.argsort(-scores, axis=1, kind="stable")
        sorted_scores = np.take_along_axis(scores, order, axis=1)
        sorted_value = np.take_along_axis(
            np.asarray(samples.valuation, dtype=float), order, axis=1
        )
        sorted_inverse_scale = np.take_along_axis(1.0 / scale, order, axis=1)
        quota = np.asarray(policy.quota, dtype=float)
        admitted = sorted_scores >= float(policy.reserve)
        allocation = admitted * quota[None, :]

        increments = quota[:-1] - quota[1:]
        layer_terms = increments[None, :] * np.maximum(
            float(policy.reserve), sorted_scores[:, 1:]
        )
        tail = np.cumsum(layer_terms[:, ::-1], axis=1)[:, ::-1]
        score_payment = np.full_like(
            sorted_scores, quota[-1] * float(policy.reserve)
        )
        score_payment[:, :-1] += tail
        payment = admitted * score_payment * sorted_inverse_scale
        gross = sorted_value * allocation
        surplus = gross - payment
        minimum_buyer_surplus = float(np.min(surplus))
        if minimum_buyer_surplus < -1e-8:
            raise AssertionError("ranked policy violates ex-post IR")

        aggregate_payment = per_market_payment_coefficients(
            prepare_markets(samples, cfg, policy.kappa, gamma), policy.reserve
        ) @ quota
        payment_residual = float(
            np.max(np.abs(payment.sum(axis=1) - aggregate_payment))
        )
        if payment_residual > 1e-9:
            raise AssertionError("buyer payments do not reproduce ranked revenue")
        gross_market = gross.sum(axis=1)
        surplus_market = surplus.sum(axis=1)

    return _finish_buyer_metrics(
        gross_market,
        surplus_market,
        outcomes,
        liability_price,
        omega,
        minimum_buyer_surplus,
        payment_residual,
    )


def posted_buyer_metrics(
    samples: MarketSamples,
    policy: FixedPlanPolicy,
    outcomes: dict[str, np.ndarray],
    liability_price: float,
    omega: float,
) -> dict[str, float]:
    """Return U, G, and T for a frozen single-tier posted-price policy."""
    if policy.no_trade:
        gross_market = np.zeros(samples.markets, dtype=float)
        surplus_market = np.zeros(samples.markets, dtype=float)
        minimum_buyer_surplus = 0.0
        payment_residual = 0.0
    else:
        value = np.asarray(samples.valuation, dtype=float)
        admitted = value >= float(policy.price)
        allocation = admitted * float(policy.quota)
        payment = admitted * float(policy.price) * float(policy.quota)
        gross = value * allocation
        surplus = gross - payment
        gross_market = gross.sum(axis=1)
        surplus_market = surplus.sum(axis=1)
        minimum_buyer_surplus = float(np.min(surplus))
        if minimum_buyer_surplus < -1e-8:
            raise AssertionError("posted-price policy violates ex-post IR")
        payment_residual = float(
            np.max(
                np.abs(
                    payment.sum(axis=1)
                    - np.asarray(outcomes["revenue"], dtype=float)
                )
            )
        )
        if payment_residual > 1e-9:
            raise AssertionError("buyer payments do not reproduce posted revenue")

    return _finish_buyer_metrics(
        gross_market,
        surplus_market,
        outcomes,
        liability_price,
        omega,
        minimum_buyer_surplus,
        payment_residual,
    )


def _finish_buyer_metrics(
    gross_market: np.ndarray,
    surplus_market: np.ndarray,
    outcomes: dict[str, np.ndarray],
    liability_price: float,
    omega: float,
    minimum_buyer_surplus: float,
    payment_residual: float,
) -> dict[str, float]:
    revenue = np.asarray(outcomes["revenue"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    objective = np.asarray(outcomes["objective"], dtype=float)
    provider_target = revenue - float(liability_price) * exposure - float(omega) * excess
    provider_residual = float(np.max(np.abs(objective - provider_target)))
    if provider_residual > 1e-9:
        raise AssertionError("provider objective identity failed")
    transfer_free = surplus_market + objective
    accounting_target = (
        gross_market - float(liability_price) * exposure - float(omega) * excess
    )
    transfer_residual = float(np.max(np.abs(transfer_free - accounting_target)))
    if transfer_residual > 1e-9:
        raise AssertionError("T=U+J transfer-free identity failed")
    return {
        "U": float(np.mean(surplus_market)),
        "G": float(np.mean(gross_market)),
        "T": float(np.mean(transfer_free)),
        "minimum_buyer_surplus": float(minimum_buyer_surplus),
        "payment_identity_max_residual": float(payment_residual),
        "provider_identity_max_residual": provider_residual,
        "transfer_identity_max_residual": transfer_residual,
    }


def student_t_interval(
    values: np.ndarray,
    *,
    confidence: float = 0.95,
    family_size: int = 1,
) -> tuple[float, float, float, float]:
    """Mean, standard error, and Bonferroni two-sided Student-t interval."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < 2 or not np.isfinite(array).all():
        raise ValueError("values must be a finite one-dimensional sample of size >= 2")
    if not 0.0 < confidence < 1.0 or int(family_size) < 1:
        raise ValueError("invalid confidence or family size")
    mean = float(array.mean())
    standard_error = float(array.std(ddof=1) / math.sqrt(array.size))
    alpha = (1.0 - float(confidence)) / int(family_size)
    critical = float(student_t.ppf(1.0 - alpha / 2.0, array.size - 1))
    half = critical * standard_error
    return mean, standard_error, mean - half, mean + half
