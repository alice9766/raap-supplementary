from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    n_buyers: int = 16
    capacity: float = 12.0
    quota_floor: float = 0.50
    quota_cap: float = 3.00
    reliability_floor: float = 0.20
    reliability_a: float = 2.0
    reliability_b: float = 5.0
    value_mu: float = 1.50
    value_sigma: float = 0.85
    value_truncation_quantile: float = 0.9995


@dataclass(frozen=True)
class SearchConfig:
    kappa_min: float = 0.0
    kappa_max: float = 1.0
    kappa_points: int = 31
    reserve_points: int = 31
    reserve_quantile_upper: float = 0.995
    top_reserves_per_kappa: int = 5
    near_optimal_tolerance: float = 0.0


@dataclass(frozen=True)
class SampleConfig:
    optimization_markets: int = 800
    holdout_markets: int = 1800
    confirmation_markets: int = 2400
