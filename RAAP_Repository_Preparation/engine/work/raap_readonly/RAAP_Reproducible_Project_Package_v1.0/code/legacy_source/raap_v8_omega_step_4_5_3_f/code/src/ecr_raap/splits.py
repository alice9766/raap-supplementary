"""
splits.py  (S1)

Tagged deterministic market splits.

The legacy runner used arithmetic seed offsets:

    opt  = sample_markets(..., seed + 11)
    hold = sample_markets(..., seed + 37)
    conf = sample_markets(..., seed + 73)

Two root seeds differing by 26 make A's holdout seed equal B's optimization
seed. Under that collision the first `min(markets)` rows of `reliability` are
bit-identical across the two splits (valuation is not, because the position of
the z_v draw depends on the total array size). Current production and bridge
seeds do not collide, but the hazard is latent and the fix is free.

`deterministic_seed(root, tag)` already exists in intervals.py. Using it removes
the entire collision class.

Split identity is established by hashing the SAMPLE CONTENT, not by market ids
(this codebase draws three independent samples; it never partitions a pool) and
not by the seed integer (equal seeds with different draw logic yield different
samples).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ModelConfig
from .environment import MarketSamples, sample_markets
from .intervals import deterministic_seed, stable_object_hash


FIT_TAG = "fit"
HOLDOUT_TAG = "holdout"
CONFIRM_TAG = "confirm"


def market_sample_hash(samples: MarketSamples) -> str:
    """Content hash of a market sample. Both arrays enter the digest."""
    return stable_object_hash({
        "reliability": samples.reliability,
        "valuation": samples.valuation,
    })


@dataclass(frozen=True)
class MarketSplitBundle:
    fit: MarketSamples
    holdout: MarketSamples
    confirm: MarketSamples
    fit_hash: str
    holdout_hash: str
    confirm_hash: str
    root_seed: int
    fit_seed: int
    holdout_seed: int
    confirm_seed: int

    def as_protocol_record(self) -> dict:
        """Row consumed by protocol_checks.check_same_split."""
        return {
            "fit_hash": self.fit_hash,
            "holdout_hash": self.holdout_hash,
            "confirm_hash": self.confirm_hash,
        }


def make_market_splits(
    root_seed: int,
    cfg: ModelConfig,
    rho: float,
    fit_markets: int,
    holdout_markets: int,
    confirm_markets: int,
) -> MarketSplitBundle:
    fit_seed = deterministic_seed(root_seed, FIT_TAG)
    holdout_seed = deterministic_seed(root_seed, HOLDOUT_TAG)
    confirm_seed = deterministic_seed(root_seed, CONFIRM_TAG)

    fit = sample_markets(fit_markets, cfg, rho, fit_seed)
    holdout = sample_markets(holdout_markets, cfg, rho, holdout_seed)
    confirm = sample_markets(confirm_markets, cfg, rho, confirm_seed)

    return MarketSplitBundle(
        fit=fit, holdout=holdout, confirm=confirm,
        fit_hash=market_sample_hash(fit),
        holdout_hash=market_sample_hash(holdout),
        confirm_hash=market_sample_hash(confirm),
        root_seed=int(root_seed),
        fit_seed=int(fit_seed),
        holdout_seed=int(holdout_seed),
        confirm_seed=int(confirm_seed),
    )
