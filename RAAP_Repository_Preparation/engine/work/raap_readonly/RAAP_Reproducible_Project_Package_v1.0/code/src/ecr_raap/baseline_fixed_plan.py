"""Single-tier posted-price benchmark under the common SLA requirement.

The benchmark is independently optimized over its posted price and included
API-call allowance and uses the same exposure objective and service standard
as the RAAP policy classes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import ModelConfig
from .environment import MarketSamples, exposure_per_unit
from .intervals import stable_object_hash
from .sla_admission import (
    SLAConfig,
    admission_counts,
    k_series_from_counts,
    uniform_quota_sla,
)


MECHANISM_ID = "posted_price"


@dataclass(frozen=True)
class FixedPlanPolicy:
    price: float
    quota: float
    k_eps_fit: int
    fit_objective: float
    fit_revenue: float
    fit_exposure: float
    price_quantile: float
    no_trade: bool = False
    policy_class: str = MECHANISM_ID


@dataclass(frozen=True)
class FixedPlanGrid:
    prices: np.ndarray
    quantiles: np.ndarray
    n_points: int
    upper_quantile: float
    source: str = "fit_split_only"

    @property
    def spec_hash(self) -> str:
        return stable_object_hash({
            "mechanism": MECHANISM_ID, "n_points": self.n_points,
            "upper_quantile": self.upper_quantile, "prices": self.prices,
        })


def price_grid(fit: MarketSamples, n_points: int = 31,
               upper_quantile: float = 0.995) -> FixedPlanGrid:
    """Predeclared, derived from the FIT sample only. Never touches confirmation."""
    flat = np.asarray(fit.valuation, dtype=float).ravel()
    probs = np.linspace(0.0, upper_quantile, n_points)
    prices = np.unique(np.concatenate(([0.0], np.quantile(flat, probs))))
    quantiles = np.asarray([float(np.mean(flat <= p)) for p in prices])
    return FixedPlanGrid(prices=prices, quantiles=quantiles,
                         n_points=int(n_points), upper_quantile=float(upper_quantile))


def _per_market_arrays(samples: MarketSamples, cfg: ModelConfig, gamma: float,
                       price: float, quota: float, liability_price: float) -> dict:
    admitted = np.asarray(samples.valuation, dtype=float) >= float(price)
    ell = exposure_per_unit(samples.reliability, cfg, gamma)

    revenue = float(price) * float(quota) * admitted.sum(axis=1)
    exposure = float(quota) * (ell * admitted).sum(axis=1)
    realized_quota = float(quota) * admitted.sum(axis=1)

    return {
        "revenue": revenue,
        "exposure": exposure,
        "objective": revenue - float(liability_price) * exposure,
        "realized_quota": realized_quota,
        "capacity": realized_quota,          # legacy alias
        "admission_count": admitted.sum(axis=1).astype(float),
        "_admitted": admitted,
    }


def evaluate_fixed_plan(samples: MarketSamples, cfg: ModelConfig, gamma: float,
                        policy: FixedPlanPolicy, liability_price: float) -> dict:
    """Same outcome schema as mechanism.per_market_outcomes, so the SLA audit,
    the K sentinel and the paired interval machinery all consume it unchanged."""
    if policy.no_trade:
        z = np.zeros(samples.markets)
        return {"revenue": z.copy(), "exposure": z.copy(), "objective": z.copy(),
                "realized_quota": z.copy(), "capacity": z.copy(),
                "admission_count": z.copy()}
    out = _per_market_arrays(samples, cfg, gamma, policy.price, policy.quota,
                             liability_price)
    out.pop("_admitted")
    return out


def fit_fixed_plan_candidates(
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    sla: SLAConfig,
    grid: FixedPlanGrid | None = None,
) -> tuple[list[FixedPlanPolicy], FixedPlanGrid, dict]:
    """Build posted-price candidates on the fit sample. Returns (candidates, grid, metadata)."""
    grid = grid or price_grid(fit)
    n = cfg.n_buyers
    ell = exposure_per_unit(fit.reliability, cfg, gamma)

    # Admission indicator per price: (T, markets, n_buyers)
    admitted = np.asarray(fit.valuation, dtype=float)[None, :, :] >= grid.prices[:, None, None]
    counts = admission_counts(admitted)                 # (T, markets)
    series = k_series_from_counts(counts, n, sla)       # SHARED K entry point

    out: list[FixedPlanPolicy] = []
    for t, price in enumerate(grid.prices):
        k = series.k_at(t)

        # SLA floor test for a common quota: K * d_floor <= C
        if cfg.quota_floor * k > cfg.capacity + 1e-9:
            continue

        # Net coefficient sum, averaged over fit markets.
        net = float(np.mean(((float(price) - liability_price * ell) * admitted[t]).sum(axis=1)))
        d = uniform_quota_sla(net > 0.0, k, cfg)        # SHARED quota rule
        if d is None:
            continue

        arrays = _per_market_arrays(fit, cfg, gamma, float(price), d, liability_price)
        objective = float(arrays["objective"].mean())
        if objective <= 0:
            continue

        assert d * k <= cfg.capacity + 1e-8, "Posted-price SLA prefix violated"

        out.append(FixedPlanPolicy(
            price=float(price), quota=float(d), k_eps_fit=int(k),
            fit_objective=objective,
            fit_revenue=float(arrays["revenue"].mean()),
            fit_exposure=float(arrays["exposure"].mean()),
            price_quantile=float(grid.quantiles[t]),
        ))

    if not out:
        out.append(FixedPlanPolicy(float("inf"), 0.0, 0, 0.0, 0.0, 0.0, 1.0, True))

    metadata = {
        "mechanism_id": MECHANISM_ID,
        # grid_count is the DECLARED budget; candidate_count is what survives the
        # SLA floor, net-positivity and objective-positivity filters. Reporting
        # only the latter would let a reviewer read a filter as a design choice.
        "grid_count": int(grid.prices.size),
        "candidate_count": len(out),
        "grid_spec_hash": grid.spec_hash,
        "grid_source": grid.source,
        "grid_seed": None,
        "used_splits": ["fit"],
        "uses_confirmation": False,
    }
    return out, grid, metadata


def select_fixed_plan_on_holdout(
    candidates: list[FixedPlanPolicy],
    holdout: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
) -> tuple[FixedPlanPolicy, dict]:
    """Selection uses HOLDOUT only. Deterministic tie-break: higher admission,
    then lower price quantile."""
    scored = []
    for p in candidates:
        out = evaluate_fixed_plan(holdout, cfg, gamma, p, liability_price)
        scored.append((p, out, float(out["objective"].mean())))
    best = max(x[2] for x in scored)
    scale = max(1.0, abs(best))
    eligible = [x for x in scored if x[2] >= best - 1e-6 * scale]
    eligible.sort(key=lambda x: (-float(x[1]["admission_count"].mean()),
                                 x[0].price_quantile, x[0].price))
    return eligible[0][0], eligible[0][1]


def holdout_selection_hash(policy: FixedPlanPolicy, holdout_hash: str) -> str:
    return stable_object_hash({"mechanism": MECHANISM_ID, "policy": policy,
                               "holdout": holdout_hash})
