from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import ModelConfig
from .environment import MarketSamples, exposure_per_unit


@dataclass(frozen=True)
class PreparedMarkets:
    kappa: float
    sorted_scores: np.ndarray
    sorted_reliability: np.ndarray
    sorted_exposure: np.ndarray
    sorted_inverse_scale: np.ndarray

    @property
    def markets(self) -> int:
        return int(self.sorted_scores.shape[0])

    @property
    def n_buyers(self) -> int:
        return int(self.sorted_scores.shape[1])


def prepare_markets(samples: MarketSamples, cfg: ModelConfig, kappa: float, gamma: float) -> PreparedMarkets:
    if kappa < 0:
        raise ValueError("kappa must be nonnegative")
    scale = np.asarray(samples.reliability, dtype=float) ** float(kappa)
    scores = scale * np.asarray(samples.valuation, dtype=float)
    order = np.argsort(-scores, axis=1, kind="stable")
    return PreparedMarkets(
        kappa=float(kappa),
        sorted_scores=np.take_along_axis(scores, order, axis=1),
        sorted_reliability=np.take_along_axis(samples.reliability, order, axis=1),
        sorted_exposure=np.take_along_axis(exposure_per_unit(samples.reliability, cfg, gamma), order, axis=1),
        sorted_inverse_scale=np.take_along_axis(1.0 / scale, order, axis=1),
    )


def exact_allocation(report: float, reliability: float, kappa: float, rival_scores: np.ndarray,
                     quotas: np.ndarray, reserve: float) -> float:
    own_score = (float(reliability) ** float(kappa)) * float(report)
    if own_score < reserve:
        return 0.0
    rank = int(np.sum(np.asarray(rival_scores, dtype=float) > own_score))
    return float(np.asarray(quotas, dtype=float)[rank])


def layered_critical_payment(report: float, reliability: float, kappa: float, rival_scores: np.ndarray,
                             quotas: np.ndarray, reserve: float) -> float:
    quotas = np.asarray(quotas, dtype=float)
    rivals = np.sort(np.asarray(rival_scores, dtype=float))[::-1]
    if quotas.size != rivals.size + 1:
        raise ValueError("quota length must equal total number of buyers")
    scale = float(reliability) ** float(kappa)
    if scale <= 0:
        raise ValueError("score scale must be positive")
    own_score = scale * float(report)
    if own_score < reserve:
        return 0.0
    rank = int(np.sum(rivals > own_score))
    payment = float(quotas[-1] * reserve / scale)
    increments = quotas[:-1] - quotas[1:]
    if rank < quotas.size - 1:
        thresholds = np.maximum(reserve, rivals) / scale
        payment += float(increments[rank:] @ thresholds[rank:])
    return payment


def allocation_integral_payment(report: float, reliability: float, kappa: float, rival_scores: np.ndarray,
                                quotas: np.ndarray, reserve: float) -> float:
    x = exact_allocation(report, reliability, kappa, rival_scores, quotas, reserve)
    if x <= 0:
        return 0.0
    scale = float(reliability) ** float(kappa)
    rivals = np.asarray(rival_scores, dtype=float)
    thresholds = np.concatenate((np.maximum(reserve, rivals) / scale, [reserve / scale]))
    points = np.unique(np.concatenate(([0.0, report], thresholds[(thresholds > 0) & (thresholds < report)])))
    integral = 0.0
    for left, right in zip(points[:-1], points[1:]):
        midpoint = 0.5 * (left + right)
        integral += exact_allocation(midpoint, reliability, kappa, rivals, quotas, reserve) * (right - left)
    return float(report * x - integral)


def per_market_payment_coefficients(prepared: PreparedMarkets, reserve: float) -> np.ndarray:
    admitted = prepared.sorted_scores >= float(reserve)
    weighted = admitted * prepared.sorted_inverse_scale
    cumulative = np.cumsum(weighted, axis=1)
    h = np.empty_like(prepared.sorted_scores)
    h[:, :-1] = np.maximum(float(reserve), prepared.sorted_scores[:, 1:]) * cumulative[:, :-1]
    h[:, -1] = float(reserve) * cumulative[:, -1]
    coefficients = np.empty_like(h)
    coefficients[:, 0] = h[:, 0]
    coefficients[:, 1:] = h[:, 1:] - h[:, :-1]
    return coefficients


def per_market_outcomes(prepared: PreparedMarkets, reserve: float, quota: np.ndarray,
                        liability_price: float) -> dict[str, np.ndarray]:
    quota = np.asarray(quota, dtype=float)
    admitted = prepared.sorted_scores >= float(reserve)
    revenue = per_market_payment_coefficients(prepared, reserve) @ quota
    exposure = (prepared.sorted_exposure * admitted) @ quota
    realized_quota = admitted @ quota
    return {
        "revenue": revenue,
        "exposure": exposure,
        "objective": revenue - float(liability_price) * exposure,
        # Realized aggregate quota sum_i x_i, per market. This is S in the SLA
        # audit, NOT the capacity limit C. New SLA code must read this key.
        "realized_quota": realized_quota,
        "capacity": realized_quota,  # legacy alias; do not use in SLA code
        "admission_count": admitted.sum(axis=1).astype(float),
    }
