"""Posted-price and buyer-selected-menu benchmarks under J_omega.

Both benchmark classes retain the V7 demand model, SLA estimator, quota bounds,
price grids, allowance grids, and deterministic selection rules.  Only the
objective is extended to R-lambda L-omega O.  The functions accept the complete
omega grid so expensive menu-state calculations are shared across sensitivities.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations, product

import numpy as np

from .baseline_fixed_plan import FixedPlanGrid, FixedPlanPolicy, evaluate_fixed_plan, price_grid
from .baseline_posted_menu import (
    MenuSearchConfig,
    PostedMenuPolicy,
    _allowance_grid,
    _category_probabilities,
    _frontier_scaled,
    _multinomial_states,
    _state_probabilities,
    _tail_coefficients,
    _top_unique,
    evaluate_posted_menu,
    fixed_plan_to_menu,
    menu_total_prices,
)
from .config import ModelConfig
from .environment import MarketSamples, exposure_per_unit
from .sla_admission import SLAConfig, admission_counts, k_series_from_counts


TOL = 1e-12


def _omega_values(omegas) -> tuple[float, ...]:
    values = tuple(float(x) for x in omegas)
    if not values or any(not np.isfinite(x) or x < 0.0 for x in values):
        raise ValueError("omegas must be a nonempty collection of finite nonnegative values")
    if len(set(values)) != len(values):
        raise ValueError("omegas must not contain duplicates")
    return values


def _add_omega_terms(outcomes: dict, capacity: float, omega: float) -> dict:
    out = dict(outcomes)
    realized = np.asarray(out["realized_quota"], dtype=float)
    excess = np.maximum(realized - float(capacity), 0.0)
    out.update({
        "exceedance": excess,
        "overage": excess,
        "omega_exceedance": float(omega) * excess,
        "exceedance_indicator": (realized > float(capacity) + TOL).astype(float),
    })
    return out


def evaluate_fixed_plan_omega(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: FixedPlanPolicy,
    liability_price: float,
    omega: float,
) -> dict:
    base = evaluate_fixed_plan(samples, cfg, gamma, policy, liability_price)
    out = _add_omega_terms(base, cfg.capacity, omega)
    out["objective"] = (
        np.asarray(base["revenue"], dtype=float)
        - float(liability_price) * np.asarray(base["exposure"], dtype=float)
        - float(omega) * np.asarray(out["exceedance"], dtype=float)
    )
    return out


def fit_fixed_plan_candidates_omega_grid(
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    sla: SLAConfig,
    omegas,
    grid: FixedPlanGrid | None = None,
) -> tuple[dict[float, list[FixedPlanPolicy]], FixedPlanGrid, dict]:
    """Fit an exact common-quota candidate for every (price, omega) pair."""
    omega_grid = _omega_values(omegas)
    grid = grid or price_grid(fit)
    values = np.asarray(fit.valuation, dtype=float)
    ell = exposure_per_unit(fit.reliability, cfg, gamma)
    admitted = values[None, :, :] >= grid.prices[:, None, None]
    counts = admission_counts(admitted)
    series = k_series_from_counts(counts, cfg.n_buyers, sla)
    result: dict[float, list[FixedPlanPolicy]] = {omega: [] for omega in omega_grid}

    for row, price in enumerate(grid.prices):
        k_prefix = series.k_at(row)
        upper = (
            cfg.quota_cap
            if k_prefix == 0
            else min(cfg.quota_cap, cfg.capacity / float(k_prefix))
        )
        if upper < cfg.quota_floor - TOL:
            continue
        count = counts[row].astype(float)
        revenue_per_unit = float(price) * float(np.mean(count))
        exposure_per_quota = float(np.mean((ell * admitted[row]).sum(axis=1)))
        net_per_unit = revenue_per_unit - float(liability_price) * exposure_per_quota
        if net_per_unit <= 0.0:
            continue

        quotas = [float(cfg.quota_floor), float(upper)]
        for admitted_count in range(1, cfg.n_buyers + 1):
            breakpoint = cfg.capacity / float(admitted_count)
            if cfg.quota_floor - TOL <= breakpoint <= upper + TOL:
                quotas.append(float(np.clip(breakpoint, cfg.quota_floor, upper)))
        quotas = sorted(set(quotas))

        for omega in omega_grid:
            best: tuple[float, float, float, float, float] | None = None
            for quota in quotas:
                revenue = revenue_per_unit * quota
                exposure = exposure_per_quota * quota
                overage = float(np.mean(np.maximum(quota * count - cfg.capacity, 0.0)))
                objective = revenue - float(liability_price) * exposure - omega * overage
                candidate = (objective, quota, revenue, exposure, overage)
                if best is None or candidate[0] > best[0] + TOL:
                    best = candidate
            assert best is not None
            objective, quota, revenue, exposure, _ = best
            if objective <= 0.0:
                continue
            result[omega].append(FixedPlanPolicy(
                price=float(price),
                quota=float(quota),
                k_eps_fit=int(k_prefix),
                fit_objective=float(objective),
                fit_revenue=float(revenue),
                fit_exposure=float(exposure),
                price_quantile=float(grid.quantiles[row]),
            ))

    for omega in omega_grid:
        if not result[omega]:
            result[omega].append(FixedPlanPolicy(
                float("inf"), 0.0, 0, 0.0, 0.0, 0.0, 1.0, True
            ))
    metadata = {
        "mechanism_id": "posted_price_omega",
        "omega_grid": list(omega_grid),
        "grid_count": int(grid.prices.size),
        "candidate_counts": {str(k): len(v) for k, v in result.items()},
        "eps_design": float(sla.eps_design),
        "fit_only": True,
    }
    return result, grid, metadata


def select_fixed_plan_on_holdout_omega(
    candidates: list[FixedPlanPolicy],
    holdout: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    omega: float,
) -> tuple[FixedPlanPolicy, dict]:
    scored = []
    for policy in candidates:
        out = evaluate_fixed_plan_omega(
            holdout, cfg, gamma, policy, liability_price, omega
        )
        scored.append((policy, out, float(np.mean(out["objective"]))))
    best = max(item[2] for item in scored)
    scale = max(1.0, abs(best))
    eligible = [item for item in scored if item[2] >= best - 1e-6 * scale]
    eligible.sort(key=lambda item: (
        -float(np.mean(item[1]["admission_count"])),
        item[0].price_quantile,
        item[0].price,
        item[0].quota,
    ))
    return eligible[0][0], eligible[0][1]


def evaluate_posted_menu_omega(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: PostedMenuPolicy,
    liability_price: float,
    omega: float,
) -> dict:
    base = evaluate_posted_menu(samples, cfg, gamma, policy, liability_price)
    out = _add_omega_terms(base, cfg.capacity, omega)
    out["objective"] = (
        np.asarray(base["revenue"], dtype=float)
        - float(liability_price) * np.asarray(base["exposure"], dtype=float)
        - float(omega) * np.asarray(out["exceedance"], dtype=float)
    )
    return out


def _menu_policy(
    thresholds: np.ndarray,
    quantiles: np.ndarray,
    allowances: np.ndarray,
    revenue: float,
    exposure: float,
    objective: float,
    design_violation: float,
    source: str,
) -> PostedMenuPolicy:
    return PostedMenuPolicy(
        thresholds=np.asarray(thresholds, dtype=float),
        allowances=np.asarray(allowances, dtype=float),
        total_prices=menu_total_prices(thresholds, allowances),
        requested_tiers=int(len(allowances)),
        fit_objective=float(objective),
        fit_revenue=float(revenue),
        fit_exposure=float(exposure),
        design_violation=float(design_violation),
        threshold_quantiles=np.asarray(quantiles, dtype=float),
        source=source,
    )


def _simple_top(policies: list[PostedMenuPolicy], keep: int) -> list[PostedMenuPolicy]:
    return sorted(
        policies,
        key=lambda p: (
            -p.fit_objective,
            p.effective_tiers,
            tuple(p.threshold_quantiles),
            tuple(p.allowances),
        ),
    )[:keep]


def fit_strict_menu_candidates_omega_grid(
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    tiers: int,
    search: MenuSearchConfig,
    omegas,
) -> tuple[dict[float, list[PostedMenuPolicy]], dict]:
    """Fit strict two- or three-tier candidates for every omega in one pass."""
    if tiers not in (2, 3):
        raise ValueError("tiers must be 2 or 3")
    omega_grid = _omega_values(omegas)
    grid = price_grid(
        fit,
        n_points=search.threshold_points,
        upper_quantile=search.threshold_upper_quantile,
    )
    threshold_combos = list(combinations(range(grid.prices.size), tiers))
    allowance_grid = _allowance_grid(cfg, search.coarse_allowance_step, tiers)
    states, log_coeff = _multinomial_states(cfg.n_buyers, tiers)
    flat_values = np.asarray(fit.valuation, dtype=float).ravel()
    coarse: dict[float, list[PostedMenuPolicy]] = {omega: [] for omega in omega_grid}
    evaluated = 0

    for combo_index, idx in enumerate(threshold_combos, start=1):
        thresholds = grid.prices[list(idx)]
        quantiles = grid.quantiles[list(idx)]
        probs = _category_probabilities(flat_values, thresholds)
        pmf = _state_probabilities(probs, states, log_coeff)
        loads = states[:, 1:] @ allowance_grid.T
        violations = pmf @ (loads > cfg.capacity + TOL)
        expected_excess = pmf @ np.maximum(loads - cfg.capacity, 0.0)
        rev_coeff, exp_coeff, _ = _tail_coefficients(
            fit, cfg, gamma, thresholds, liability_price
        )
        increments = np.diff(
            np.column_stack((np.zeros(allowance_grid.shape[0]), allowance_grid)),
            axis=1,
        )
        revenues = cfg.n_buyers * (increments @ rev_coeff)
        exposures = cfg.n_buyers * (increments @ exp_coeff)
        base_objective = revenues - float(liability_price) * exposures
        feasible_design = violations <= search.eps_design + TOL
        evaluated += allowance_grid.shape[0]

        for omega in omega_grid:
            objectives = base_objective - omega * expected_excess
            feasible = np.flatnonzero(feasible_design & (objectives > 0.0))
            for a in feasible:
                coarse[omega].append(_menu_policy(
                    thresholds, quantiles, allowance_grid[a],
                    float(revenues[a]), float(exposures[a]), float(objectives[a]),
                    float(violations[a]), "omega-coarse-exhaustive",
                ))

        if combo_index % 100 == 0:
            for omega in omega_grid:
                if len(coarse[omega]) > search.coarse_keep * 25:
                    coarse[omega] = _simple_top(coarse[omega], search.coarse_keep)

    for omega in omega_grid:
        coarse[omega] = _simple_top(coarse[omega], search.coarse_keep)

    finalists: dict[float, list[PostedMenuPolicy]] = {}
    offsets = np.asarray([-1.0, 0.0, 1.0])
    for omega in omega_grid:
        refined: list[PostedMenuPolicy] = list(coarse[omega])
        for base in coarse[omega]:
            probs = _category_probabilities(flat_values, base.thresholds)
            pmf = _state_probabilities(probs, states, log_coeff)
            candidate_allowances = [base.allowances]
            for step in search.refine_steps:
                for shift in product(offsets, repeat=tiers):
                    allowance = base.allowances + float(step) * np.asarray(shift)
                    if allowance[0] < cfg.quota_floor - TOL:
                        continue
                    if allowance[-1] > cfg.quota_cap + TOL:
                        continue
                    if np.any(np.diff(allowance) <= 1e-10):
                        continue
                    candidate_allowances.append(allowance)
                    candidate_allowances.append(_frontier_scaled(
                        allowance, states, pmf, cfg, search.eps_design
                    ))
            unique_allowances = np.unique(
                np.round(np.asarray(candidate_allowances), 12), axis=0
            )
            loads = states[:, 1:] @ unique_allowances.T
            violations = pmf @ (loads > cfg.capacity + TOL)
            expected_excess = pmf @ np.maximum(loads - cfg.capacity, 0.0)
            rev_coeff, exp_coeff, _ = _tail_coefficients(
                fit, cfg, gamma, base.thresholds, liability_price
            )
            increments = np.diff(
                np.column_stack((np.zeros(unique_allowances.shape[0]), unique_allowances)),
                axis=1,
            )
            revenues = cfg.n_buyers * (increments @ rev_coeff)
            exposures = cfg.n_buyers * (increments @ exp_coeff)
            objectives = (
                revenues - float(liability_price) * exposures
                - omega * expected_excess
            )
            feasible = np.flatnonzero(
                (violations <= search.eps_design + TOL) & (objectives > 0.0)
            )
            for a in feasible:
                refined.append(_menu_policy(
                    base.thresholds, base.threshold_quantiles, unique_allowances[a],
                    float(revenues[a]), float(exposures[a]), float(objectives[a]),
                    float(violations[a]), "omega-local-refinement",
                ))
        finalists[omega] = _top_unique(refined, search.fit_finalists)

    metadata = {
        "mechanism_id": "buyer_selected_posted_menu_omega",
        "strict_tiers": int(tiers),
        "omega_grid": list(omega_grid),
        "threshold_grid_count": int(grid.prices.size),
        "threshold_combinations": int(len(threshold_combos)),
        "coarse_allowance_combinations": int(allowance_grid.shape[0]),
        "coarse_candidates_evaluated": int(evaluated),
        "coarse_keep": int(search.coarse_keep),
        "fit_finalists": int(search.fit_finalists),
        "finalist_counts": {str(k): len(v) for k, v in finalists.items()},
        "fit_only": True,
    }
    return finalists, metadata


def select_posted_menu_on_holdout_omega(
    candidates: list[PostedMenuPolicy],
    holdout: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    omega: float,
) -> tuple[PostedMenuPolicy, dict]:
    scored = []
    for policy in candidates:
        out = evaluate_posted_menu_omega(
            holdout, cfg, gamma, policy, liability_price, omega
        )
        scored.append((policy, out, float(np.mean(out["objective"]))))
    best = max(item[2] for item in scored)
    scale = max(1.0, abs(best))
    eligible = [item for item in scored if item[2] >= best - 1e-6 * scale]
    eligible.sort(key=lambda item: (
        item[0].effective_tiers,
        -float(np.mean(item[1]["admission_count"])),
        tuple(item[0].threshold_quantiles),
        tuple(item[0].allowances),
    ))
    return eligible[0][0], eligible[0][1]


def up_to_three_menu_candidates_by_omega(
    fixed_candidates: dict[float, list[FixedPlanPolicy]],
    fit: MarketSamples,
    cfg: ModelConfig,
    strict_two: dict[float, list[PostedMenuPolicy]],
    strict_three: dict[float, list[PostedMenuPolicy]],
) -> dict[float, list[PostedMenuPolicy]]:
    out: dict[float, list[PostedMenuPolicy]] = {}
    for omega, policies in fixed_candidates.items():
        one = [fixed_plan_to_menu(policy, fit, cfg) for policy in policies]
        out[omega] = one + strict_two[omega] + strict_three[omega]
    return out
