"""Buyer-selected multi-tier posted menus for private diagnostic use only.

This module is deliberately absent from the public submission package.  It
implements independently optimized posted price--allowance menus under the
same exposure objective and planning-period capacity standard as the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from math import lgamma

import numpy as np

from .baseline_fixed_plan import FixedPlanPolicy, price_grid
from .config import ModelConfig
from .environment import MarketSamples, exposure_per_unit
from .intervals import stable_object_hash


MECHANISM_ID = "buyer_selected_posted_menu"


@dataclass(frozen=True)
class PostedMenuPolicy:
    thresholds: np.ndarray
    allowances: np.ndarray
    total_prices: np.ndarray
    requested_tiers: int
    fit_objective: float
    fit_revenue: float
    fit_exposure: float
    design_violation: float
    threshold_quantiles: np.ndarray
    source: str
    no_trade: bool = False
    policy_class: str = MECHANISM_ID

    @property
    def effective_tiers(self) -> int:
        return 0 if self.no_trade else int(self.allowances.size)

    @property
    def policy_hash(self) -> str:
        return stable_object_hash({
            "mechanism": MECHANISM_ID,
            "thresholds": self.thresholds,
            "allowances": self.allowances,
            "total_prices": self.total_prices,
            "requested_tiers": self.requested_tiers,
            "source": self.source,
        })


@dataclass(frozen=True)
class MenuSearchConfig:
    threshold_points: int = 31
    threshold_upper_quantile: float = 0.995
    coarse_allowance_step: float = 0.50
    refine_steps: tuple[float, ...] = (0.25, 0.125)
    coarse_keep: int = 80
    fit_finalists: int = 250
    eps_design: float = 0.04


def menu_total_prices(thresholds: np.ndarray, allowances: np.ndarray) -> np.ndarray:
    thresholds = np.asarray(thresholds, dtype=float)
    allowances = np.asarray(allowances, dtype=float)
    if thresholds.ndim != 1 or allowances.ndim != 1:
        raise ValueError("thresholds and allowances must be one-dimensional")
    if thresholds.size != allowances.size or thresholds.size == 0:
        raise ValueError("threshold and allowance counts must match and be positive")
    if np.any(np.diff(thresholds) < -1e-12):
        raise ValueError("upgrade thresholds must be weakly increasing")
    if np.any(np.diff(allowances) <= 1e-12):
        raise ValueError("allowances must be strictly increasing")
    increments = np.diff(np.concatenate(([0.0], allowances)))
    return np.cumsum(increments * thresholds)


def choose_from_bundles(
    values: np.ndarray,
    allowances: np.ndarray,
    total_prices: np.ndarray,
) -> np.ndarray:
    """Generic utility-maximizing choice, with exit indexed by zero.

    Ties are broken toward the larger allowance.  This helper is also used by
    the dominated-bundle validation test.
    """
    values = np.asarray(values, dtype=float)
    allowances = np.asarray(allowances, dtype=float)
    total_prices = np.asarray(total_prices, dtype=float)
    if allowances.shape != total_prices.shape or allowances.ndim != 1:
        raise ValueError("allowances and total_prices must be matching vectors")
    utilities = values[..., None] * allowances - total_prices
    utilities = np.concatenate((np.zeros(values.shape + (1,)), utilities), axis=-1)
    # np.argmax keeps the first maximum; reverse so a tie selects the higher tier.
    return utilities.shape[-1] - 1 - np.argmax(utilities[..., ::-1], axis=-1)


def prune_strictly_dominated_bundles(
    allowances: np.ndarray,
    total_prices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove a bundle weakly worse in allowance and weakly higher in price."""
    d = np.asarray(allowances, dtype=float)
    p = np.asarray(total_prices, dtype=float)
    keep = np.ones(d.size, dtype=bool)
    for i in range(d.size):
        for j in range(d.size):
            if i == j:
                continue
            if d[j] >= d[i] - 1e-12 and p[j] <= p[i] + 1e-12:
                if d[j] > d[i] + 1e-12 or p[j] < p[i] - 1e-12:
                    keep[i] = False
                    break
    order = np.argsort(d[keep], kind="stable")
    return d[keep][order], p[keep][order]


def evaluate_posted_menu(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: PostedMenuPolicy,
    liability_price: float,
) -> dict[str, np.ndarray]:
    if policy.no_trade:
        z = np.zeros(samples.markets)
        return {
            "revenue": z.copy(), "exposure": z.copy(), "objective": z.copy(),
            "realized_quota": z.copy(), "capacity": z.copy(),
            "admission_count": z.copy(),
        }
    chosen = choose_from_bundles(
        samples.valuation, policy.allowances, policy.total_prices
    )
    allowance_lookup = np.concatenate(([0.0], policy.allowances))
    price_lookup = np.concatenate(([0.0], policy.total_prices))
    buyer_allowance = allowance_lookup[chosen]
    buyer_price = price_lookup[chosen]
    ell = exposure_per_unit(samples.reliability, cfg, gamma)
    revenue = buyer_price.sum(axis=1)
    exposure = (buyer_allowance * ell).sum(axis=1)
    realized = buyer_allowance.sum(axis=1)
    return {
        "revenue": revenue,
        "exposure": exposure,
        "objective": revenue - float(liability_price) * exposure,
        "realized_quota": realized,
        "capacity": realized,
        "admission_count": (chosen > 0).sum(axis=1).astype(float),
    }


def _multinomial_states(n: int, paid_tiers: int) -> tuple[np.ndarray, np.ndarray]:
    paid = []
    for counts in product(range(n + 1), repeat=paid_tiers):
        if sum(counts) <= n:
            paid.append(counts)
    paid_counts = np.asarray(paid, dtype=int)
    exit_count = n - paid_counts.sum(axis=1)
    states = np.column_stack((exit_count, paid_counts))
    log_coeff = np.asarray([
        lgamma(n + 1.0) - sum(lgamma(int(x) + 1.0) for x in row)
        for row in states
    ])
    return states, log_coeff


def _state_probabilities(
    category_probabilities: np.ndarray,
    states: np.ndarray,
    log_coeff: np.ndarray,
) -> np.ndarray:
    probs = np.asarray(category_probabilities, dtype=float)
    probs = np.maximum(probs, 0.0)
    probs = probs / probs.sum()
    logp = log_coeff.copy()
    for j, p in enumerate(probs):
        if p <= 0.0:
            logp[states[:, j] > 0] = -np.inf
        else:
            logp += states[:, j] * np.log(p)
    out = np.exp(logp)
    # Numerical normalization keeps the exact-state audit stable at 1e-12.
    return out / out.sum()


def _category_probabilities(flat_values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    v = np.sort(np.asarray(flat_values, dtype=float))
    idx = np.searchsorted(v, np.asarray(thresholds, dtype=float), side="left")
    counts = np.diff(np.concatenate(([0], idx, [v.size])))
    return counts.astype(float) / float(v.size)


def exact_design_violation_probability(
    fit_values: np.ndarray,
    thresholds: np.ndarray,
    allowances: np.ndarray,
    n_buyers: int,
    capacity: float,
) -> float:
    probs = _category_probabilities(np.asarray(fit_values).ravel(), thresholds)
    states, log_coeff = _multinomial_states(n_buyers, len(allowances))
    pmf = _state_probabilities(probs, states, log_coeff)
    loads = states[:, 1:] @ np.asarray(allowances, dtype=float)
    return float(pmf[loads > float(capacity) + 1e-12].sum())


def fixed_plan_to_menu(
    policy: FixedPlanPolicy,
    fit: MarketSamples,
    cfg: ModelConfig,
) -> PostedMenuPolicy:
    if policy.no_trade:
        return PostedMenuPolicy(
            np.asarray([np.inf]), np.asarray([0.0]), np.asarray([0.0]), 1,
            0.0, 0.0, 0.0, 0.0, np.asarray([1.0]), "fixed-plan-no-trade", True,
        )
    thresholds = np.asarray([policy.price], dtype=float)
    allowances = np.asarray([policy.quota], dtype=float)
    total_prices = thresholds * allowances
    violation = exact_design_violation_probability(
        fit.valuation, thresholds, allowances, cfg.n_buyers, cfg.capacity
    )
    return PostedMenuPolicy(
        thresholds=thresholds,
        allowances=allowances,
        total_prices=total_prices,
        requested_tiers=1,
        fit_objective=float(policy.fit_objective),
        fit_revenue=float(policy.fit_revenue),
        fit_exposure=float(policy.fit_exposure),
        design_violation=violation,
        threshold_quantiles=np.asarray([policy.price_quantile], dtype=float),
        source="existing-single-tier",
    )


def _tail_coefficients(
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    thresholds: np.ndarray,
    liability_price: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(fit.valuation, dtype=float).ravel()
    ell = exposure_per_unit(fit.reliability, cfg, gamma).ravel()
    probs = np.empty(len(thresholds))
    ell_tail = np.empty(len(thresholds))
    for j, tau in enumerate(thresholds):
        above = values >= float(tau)
        probs[j] = float(above.mean())
        ell_tail[j] = float(np.mean(ell * above))
    revenue = np.asarray(thresholds, dtype=float) * probs
    net = revenue - float(liability_price) * ell_tail
    return revenue, ell_tail, net


def _allowance_grid(cfg: ModelConfig, step: float, tiers: int) -> np.ndarray:
    values = np.arange(cfg.quota_floor, cfg.quota_cap + 1e-9, float(step))
    return np.asarray(list(combinations(values.tolist(), tiers)), dtype=float)


def _frontier_scaled(
    allowances: np.ndarray,
    states: np.ndarray,
    pmf: np.ndarray,
    cfg: ModelConfig,
    eps_design: float,
) -> np.ndarray:
    d = np.asarray(allowances, dtype=float)
    loads = states[:, 1:] @ d
    positive = loads > 1e-14
    if not np.any(positive):
        return d
    ratios = cfg.capacity / loads[positive]
    weights = pmf[positive]
    order = np.argsort(ratios)
    ratios = ratios[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    crossing = np.flatnonzero(cumulative > eps_design + 1e-14)
    chance_scale = ratios[crossing[0]] if crossing.size else np.inf
    cap_scale = cfg.quota_cap / float(d[-1])
    scale = min(float(chance_scale), float(cap_scale))
    return d * max(1.0, scale)


def _policy_from_arrays(
    thresholds: np.ndarray,
    quantiles: np.ndarray,
    allowances: np.ndarray,
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    design_violation: float,
    source: str,
) -> PostedMenuPolicy:
    total_prices = menu_total_prices(thresholds, allowances)
    increments = np.diff(np.concatenate(([0.0], allowances)))
    rev_coeff, exp_coeff, _ = _tail_coefficients(
        fit, cfg, gamma, thresholds, liability_price
    )
    revenue = cfg.n_buyers * float(increments @ rev_coeff)
    exposure = cfg.n_buyers * float(increments @ exp_coeff)
    return PostedMenuPolicy(
        thresholds=np.asarray(thresholds, dtype=float),
        allowances=np.asarray(allowances, dtype=float),
        total_prices=total_prices,
        requested_tiers=int(len(allowances)),
        fit_objective=revenue - float(liability_price) * exposure,
        fit_revenue=revenue,
        fit_exposure=exposure,
        design_violation=float(design_violation),
        threshold_quantiles=np.asarray(quantiles, dtype=float),
        source=source,
    )


def _top_unique(policies: list[PostedMenuPolicy], keep: int) -> list[PostedMenuPolicy]:
    unique: dict[str, PostedMenuPolicy] = {}
    for p in policies:
        old = unique.get(p.policy_hash)
        if old is None or p.fit_objective > old.fit_objective:
            unique[p.policy_hash] = p
    return sorted(
        unique.values(),
        key=lambda p: (-p.fit_objective, p.effective_tiers,
                       tuple(p.threshold_quantiles), tuple(p.allowances)),
    )[:keep]


def fit_strict_menu_candidates(
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    tiers: int,
    search: MenuSearchConfig,
) -> tuple[list[PostedMenuPolicy], dict]:
    """Fit exact-tier menu candidates without using holdout or confirmation."""
    if tiers not in (2, 3):
        raise ValueError("strict diagnostic menus are implemented for 2 or 3 tiers")
    grid = price_grid(
        fit, n_points=search.threshold_points,
        upper_quantile=search.threshold_upper_quantile,
    )
    threshold_combos = list(combinations(range(grid.prices.size), tiers))
    allowance_grid = _allowance_grid(cfg, search.coarse_allowance_step, tiers)
    states, log_coeff = _multinomial_states(cfg.n_buyers, tiers)
    flat_values = np.asarray(fit.valuation, dtype=float).ravel()
    coarse: list[PostedMenuPolicy] = []
    evaluated = 0

    for idx in threshold_combos:
        thresholds = grid.prices[list(idx)]
        quantiles = grid.quantiles[list(idx)]
        probs = _category_probabilities(flat_values, thresholds)
        pmf = _state_probabilities(probs, states, log_coeff)
        loads = states[:, 1:] @ allowance_grid.T
        violations = pmf @ (loads > cfg.capacity + 1e-12)
        rev_coeff, exp_coeff, net_coeff = _tail_coefficients(
            fit, cfg, gamma, thresholds, liability_price
        )
        increments = np.diff(
            np.column_stack((np.zeros(allowance_grid.shape[0]), allowance_grid)),
            axis=1,
        )
        objectives = cfg.n_buyers * (increments @ net_coeff)
        feasible = np.flatnonzero(
            (violations <= search.eps_design + 1e-12) & (objectives > 0.0)
        )
        evaluated += allowance_grid.shape[0]
        for a in feasible:
            coarse.append(_policy_from_arrays(
                thresholds, quantiles, allowance_grid[a], fit, cfg, gamma,
                liability_price, float(violations[a]), "coarse-exhaustive",
            ))

    coarse_top = _top_unique(coarse, search.coarse_keep)
    refined: list[PostedMenuPolicy] = list(coarse_top)
    offsets = np.asarray([-1.0, 0.0, 1.0])
    for base in coarse_top:
        probs = _category_probabilities(flat_values, base.thresholds)
        pmf = _state_probabilities(probs, states, log_coeff)
        candidates = [base.allowances]
        for step in search.refine_steps:
            for shift in product(offsets, repeat=tiers):
                d = base.allowances + float(step) * np.asarray(shift)
                if d[0] < cfg.quota_floor - 1e-12 or d[-1] > cfg.quota_cap + 1e-12:
                    continue
                if np.any(np.diff(d) <= 1e-10):
                    continue
                candidates.append(d)
                candidates.append(_frontier_scaled(d, states, pmf, cfg, search.eps_design))
        unique_allowances = np.unique(np.round(np.asarray(candidates), 12), axis=0)
        loads = states[:, 1:] @ unique_allowances.T
        violations = pmf @ (loads > cfg.capacity + 1e-12)
        for a, d in enumerate(unique_allowances):
            if violations[a] > search.eps_design + 1e-12:
                continue
            p = _policy_from_arrays(
                base.thresholds, base.threshold_quantiles, d, fit, cfg, gamma,
                liability_price, float(violations[a]), "local-refinement",
            )
            if p.fit_objective > 0.0:
                refined.append(p)

    finalists = _top_unique(refined, search.fit_finalists)
    metadata = {
        "mechanism_id": MECHANISM_ID,
        "strict_tiers": tiers,
        "threshold_grid_count": int(grid.prices.size),
        "threshold_combinations": int(len(threshold_combos)),
        "coarse_allowance_combinations": int(allowance_grid.shape[0]),
        "coarse_candidates_evaluated": int(evaluated),
        "coarse_feasible_positive": int(len(coarse)),
        "refined_candidates_before_dedup": int(len(refined)),
        "fit_finalists": int(len(finalists)),
        "fit_only": True,
        "uses_holdout_for_construction": False,
        "uses_confirmation": False,
        "search_hash": stable_object_hash(search),
    }
    return finalists, metadata


def select_posted_menu_on_holdout(
    candidates: list[PostedMenuPolicy],
    holdout: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
) -> tuple[PostedMenuPolicy, dict[str, np.ndarray]]:
    scored = []
    for p in candidates:
        out = evaluate_posted_menu(holdout, cfg, gamma, p, liability_price)
        scored.append((p, out, float(out["objective"].mean())))
    best = max(x[2] for x in scored)
    scale = max(1.0, abs(best))
    eligible = [x for x in scored if x[2] >= best - 1e-6 * scale]
    eligible.sort(key=lambda x: (
        x[0].effective_tiers,
        -float(x[1]["admission_count"].mean()),
        tuple(x[0].threshold_quantiles),
        tuple(x[0].allowances),
    ))
    return eligible[0][0], eligible[0][1]
