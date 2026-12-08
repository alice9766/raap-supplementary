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


def _markets_from_latent(
    z_e: np.ndarray,
    z_v: np.ndarray,
    cfg: ModelConfig,
) -> MarketSamples:
    if np.asarray(z_e).shape != np.asarray(z_v).shape:
        raise ValueError("z_e and z_v must have identical shapes")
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


def sample_markets(markets: int, cfg: ModelConfig, rho: float, seed: int) -> MarketSamples:
    if not abs(float(rho)) < 1.0:
        raise ValueError("rho must satisfy abs(rho) < 1 for a nondegenerate Gaussian copula")
    rng = np.random.default_rng(seed)
    z_e = rng.standard_normal((markets, cfg.n_buyers))
    z_v = rho * z_e + math.sqrt(1.0 - rho * rho) * rng.standard_normal((markets, cfg.n_buyers))
    return _markets_from_latent(z_e, z_v, cfg)


def latent_gaussian_common_shock(
    markets: int,
    n_buyers: int,
    rho: float,
    tau: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a margin-preserving common valuation shock.

    ``rho`` is the within-buyer latent Gaussian correlation between valuation
    and reliability. ``tau`` is the cross-buyer latent correlation between any
    two valuation coordinates in the same market. Reliability coordinates do
    not receive the common shock.

    The construction is

      Z_v,it = sqrt(tau) Z_t + sqrt(1-tau) eps_v,it,
      Z_e,it = eps_e,it,
      Corr(eps_v,it, eps_e,it) = rho / sqrt(1-tau).

    Hence both latent margins remain standard normal, the within-buyer
    correlation remains ``rho``, and cross-buyer valuation correlation equals
    ``tau``. Draw order deliberately preserves exact ``tau=0`` parity with
    :func:`sample_markets`.
    """
    if int(markets) <= 0 or int(n_buyers) <= 0:
        raise ValueError("markets and n_buyers must be positive")
    if not 0.0 <= float(tau) < 1.0:
        raise ValueError("tau must satisfy 0 <= tau < 1")
    residual_scale = math.sqrt(1.0 - float(tau))
    residual_corr = float(rho) / residual_scale
    if not abs(residual_corr) < 1.0:
        raise ValueError(
            "common-shock specification requires abs(rho) < sqrt(1-tau)"
        )
    rng = np.random.default_rng(seed)
    z_e = rng.standard_normal((int(markets), int(n_buyers)))
    innovation = rng.standard_normal((int(markets), int(n_buyers)))
    market_shock = rng.standard_normal((int(markets), 1))
    eps_v = (
        residual_corr * z_e
        + math.sqrt(1.0 - residual_corr * residual_corr) * innovation
    )
    z_v = math.sqrt(float(tau)) * market_shock + residual_scale * eps_v
    return z_e.astype(float), z_v.astype(float)


def sample_markets_common_shock(
    markets: int,
    cfg: ModelConfig,
    rho: float,
    tau: float,
    seed: int,
) -> MarketSamples:
    z_e, z_v = latent_gaussian_common_shock(
        markets, cfg.n_buyers, rho, tau, seed
    )
    return _markets_from_latent(z_e, z_v, cfg)


def exposure_per_unit(reliability: np.ndarray, cfg: ModelConfig, gamma: float) -> np.ndarray:
    scaled = np.maximum((1.0 - np.asarray(reliability)) / (1.0 - cfg.reliability_floor), 0.0)
    return scaled ** gamma
