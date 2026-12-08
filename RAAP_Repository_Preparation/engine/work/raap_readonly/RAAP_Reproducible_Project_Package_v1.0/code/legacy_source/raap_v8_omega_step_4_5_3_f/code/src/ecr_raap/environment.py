from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import beta as beta_dist, lognorm, norm

from .config import ModelConfig


@dataclass(frozen=True)
class MarketSamples:
    reliability: np.ndarray
    valuation: np.ndarray

    @property
    def markets(self) -> int:
        return int(self.reliability.shape[0])

    @property
    def n_buyers(self) -> int:
        return int(self.reliability.shape[1])


def sample_markets(markets: int, cfg: ModelConfig, rho: float, seed: int) -> MarketSamples:
    if not abs(float(rho)) < 1.0:
        raise ValueError("rho must satisfy abs(rho) < 1 for a nondegenerate Gaussian copula")
    rng = np.random.default_rng(seed)
    z_e = rng.standard_normal((markets, cfg.n_buyers))
    z_v = rho * z_e + math.sqrt(1.0 - rho * rho) * rng.standard_normal((markets, cfg.n_buyers))
    u_e = np.clip(norm.cdf(z_e), 1e-12, 1 - 1e-12)
    u_v = np.clip(norm.cdf(z_v), 1e-12, 1 - 1e-12)
    raw_e = beta_dist.ppf(u_e, cfg.reliability_a, cfg.reliability_b)
    reliability = cfg.reliability_floor + (1.0 - cfg.reliability_floor) * raw_e
    valuation = lognorm.ppf(
        u_v * cfg.value_truncation_quantile,
        s=cfg.value_sigma,
        scale=np.exp(cfg.value_mu),
    )
    return MarketSamples(reliability.astype(float), valuation.astype(float))


def exposure_per_unit(reliability: np.ndarray, cfg: ModelConfig, gamma: float) -> np.ndarray:
    scaled = np.maximum((1.0 - np.asarray(reliability)) / (1.0 - cfg.reliability_floor), 0.0)
    return scaled ** gamma
