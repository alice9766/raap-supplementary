"""Audited cap-expansion variant of the score-tiered-menu search.

Buyers are assigned to fixed reliability-score bins. Each bin receives its own
buyer-selected price/allowance menu, while design feasibility is evaluated on
the aggregate load across every bin. The search is finite and auditable; it is
not represented as a continuous-domain optimum.  This module preserves the
formal-v3 decision logic and adds explicit diagnostics for every configured
parent, partial-beam, and joint-finalist cap.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import heapq
from itertools import combinations, product
import json
from typing import Iterable

import numpy as np

from .baseline_posted_menu import choose_from_bundles, menu_total_prices
from .config import ModelConfig
from .environment import MarketSamples, exposure_per_unit


TOL = 1e-12


def _hash_payload(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ScoreTieredSearchConfig:
    threshold_points: int = 15
    threshold_upper_quantile: float = 0.995
    max_tiers: int = 4
    exhaustive_tiers: int = 3
    adaptive_parent_keep: int = 80
    coarse_allowance_step: float = 0.5
    refine_steps: tuple[float, ...] = (0.25, 0.125, 0.0625)
    load_bins: int = 12
    coarse_keep_per_load_bin: int = 12
    coarse_global_keep_per_tier: int = 80
    group_finalists: int = 140
    joint_partial_keep: int = 350
    joint_finalists: int = 750
    eps_design: float = 0.04


@dataclass(frozen=True)
class ScoreGroupMenu:
    group_index: int
    thresholds: np.ndarray
    threshold_quantiles: np.ndarray
    threshold_indices: np.ndarray
    allowances: np.ndarray
    total_prices: np.ndarray
    fit_objective: float
    fit_revenue: float
    fit_exposure: float
    fit_expected_excess: float
    fit_expected_load: float
    design_violation: float
    source: str
    no_trade: bool = False

    @property
    def effective_tiers(self) -> int:
        return 0 if self.no_trade else int(self.allowances.size)

    @property
    def policy_hash(self) -> str:
        return _hash_payload({
            "group_index": self.group_index,
            "thresholds": np.asarray(self.thresholds).tolist(),
            "allowances": np.asarray(self.allowances).tolist(),
            "source": self.source,
            "no_trade": self.no_trade,
        })


@dataclass(frozen=True)
class ScoreTieredMenuPolicy:
    cut_quantiles: np.ndarray
    cut_values: np.ndarray
    group_menus: tuple[ScoreGroupMenu, ...]
    fit_objective: float
    fit_revenue: float
    fit_exposure: float
    fit_expected_excess: float
    design_violation: float
    source: str
    no_trade: bool = False
    policy_class: str = "score_tiered_menu"

    @property
    def effective_tiers(self) -> int:
        return int(sum(menu.effective_tiers for menu in self.group_menus))

    @property
    def max_group_tiers(self) -> int:
        return max((menu.effective_tiers for menu in self.group_menus), default=0)

    @property
    def policy_hash(self) -> str:
        return _hash_payload({
            "cut_quantiles": np.asarray(self.cut_quantiles).tolist(),
            "cut_values": np.asarray(self.cut_values).tolist(),
            "groups": [menu.policy_hash for menu in self.group_menus],
            "source": self.source,
        })


def reliability_cut_values(samples: MarketSamples, cut_quantiles: Iterable[float]) -> np.ndarray:
    quantiles = np.asarray(tuple(float(x) for x in cut_quantiles), dtype=float)
    if quantiles.ndim != 1 or np.any(np.diff(quantiles) <= 0.0):
        raise ValueError("cut quantiles must be a strictly increasing vector")
    if np.any((quantiles <= 0.0) | (quantiles >= 1.0)):
        raise ValueError("cut quantiles must lie strictly inside (0,1)")
    return np.asarray(np.quantile(samples.reliability.ravel(), quantiles), dtype=float)


def reliability_groups(samples: MarketSamples, cut_values: np.ndarray) -> np.ndarray:
    cuts = np.asarray(cut_values, dtype=float)
    if cuts.ndim != 1 or np.any(np.diff(cuts) <= 0.0):
        if cuts.size:
            raise ValueError("cut values must be strictly increasing")
    return np.digitize(np.asarray(samples.reliability, dtype=float), cuts, right=False)


def _threshold_grid(
    fit: MarketSamples,
    group_mask: np.ndarray,
    search: ScoreTieredSearchConfig,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(fit.valuation, dtype=float)[group_mask]
    if values.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    requested = np.linspace(0.0, search.threshold_upper_quantile, search.threshold_points)
    prices = np.unique(np.quantile(values, requested))
    quantiles = np.asarray([np.mean(values <= price) for price in prices], dtype=float)
    return prices.astype(float), quantiles


def _allowance_grid(cfg: ModelConfig, step: float, tiers: int) -> np.ndarray:
    values = np.arange(cfg.quota_floor, cfg.quota_cap + 1e-9, float(step))
    if tiers == 1:
        return values[:, None]
    combos = list(combinations(values.tolist(), tiers))
    return np.asarray(combos, dtype=float)


def _push_heap(heap: list, item: tuple, keep: int) -> None:
    if keep <= 0:
        return
    if len(heap) < keep:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def _candidate_metrics(
    threshold_indices: np.ndarray,
    thresholds: np.ndarray,
    allowances: np.ndarray,
    tail_counts: np.ndarray,
    tail_exposure: np.ndarray,
    capacity: float,
    liability_price: float,
    omega: float,
) -> dict[str, float | np.ndarray]:
    increments = np.diff(np.concatenate(([0.0], np.asarray(allowances, dtype=float))))
    selected_counts = tail_counts[np.asarray(threshold_indices, dtype=int)]
    selected_exposure = tail_exposure[np.asarray(threshold_indices, dtype=int)]
    realized_load = increments @ selected_counts
    revenue = float(increments @ (np.asarray(thresholds) * selected_counts.mean(axis=1)))
    exposure = float(increments @ selected_exposure.mean(axis=1))
    excess = np.maximum(realized_load - float(capacity), 0.0)
    return {
        "revenue": revenue,
        "exposure": exposure,
        "expected_excess": float(excess.mean()),
        "expected_load": float(realized_load.mean()),
        "violation": float(np.mean(realized_load > float(capacity) + TOL)),
        "objective": float(revenue - liability_price * exposure - omega * excess.mean()),
        "realized_load": realized_load,
    }


def _group_policy(
    group_index: int,
    threshold_indices: np.ndarray,
    threshold_grid: np.ndarray,
    quantile_grid: np.ndarray,
    allowances: np.ndarray,
    metrics: dict,
    source: str,
) -> ScoreGroupMenu:
    idx = np.asarray(threshold_indices, dtype=int)
    thresholds = np.asarray(threshold_grid[idx], dtype=float)
    return ScoreGroupMenu(
        group_index=int(group_index),
        thresholds=thresholds,
        threshold_quantiles=np.asarray(quantile_grid[idx], dtype=float),
        threshold_indices=idx,
        allowances=np.asarray(allowances, dtype=float),
        total_prices=menu_total_prices(thresholds, allowances),
        fit_objective=float(metrics["objective"]),
        fit_revenue=float(metrics["revenue"]),
        fit_exposure=float(metrics["exposure"]),
        fit_expected_excess=float(metrics["expected_excess"]),
        fit_expected_load=float(metrics["expected_load"]),
        design_violation=float(metrics["violation"]),
        source=source,
    )


def _unique_group_policies(policies: Iterable[ScoreGroupMenu]) -> list[ScoreGroupMenu]:
    unique: dict[str, ScoreGroupMenu] = {}
    for policy in policies:
        old = unique.get(policy.policy_hash)
        if old is None or policy.fit_objective > old.fit_objective:
            unique[policy.policy_hash] = policy
    return list(unique.values())


def _diverse_group_finalists(
    policies: Iterable[ScoreGroupMenu],
    search: ScoreTieredSearchConfig,
    cfg: ModelConfig,
) -> list[ScoreGroupMenu]:
    policies = _unique_group_policies(policies)
    selected: dict[str, ScoreGroupMenu] = {}
    ordered = sorted(
        policies,
        key=lambda p: (
            -p.fit_objective,
            p.effective_tiers,
            p.design_violation,
            tuple(p.threshold_quantiles),
            tuple(p.allowances),
        ),
    )
    global_keep = max(1, search.group_finalists // 2)
    for policy in ordered[:global_keep]:
        selected[policy.policy_hash] = policy
    per_cell = max(1, search.group_finalists // max(1, search.max_tiers * search.load_bins))
    cells: dict[tuple[int, int], list[ScoreGroupMenu]] = {}
    for policy in ordered:
        load_bin = min(
            search.load_bins - 1,
            int(search.load_bins * policy.fit_expected_load / max(1e-12, 1.5 * cfg.capacity)),
        )
        cells.setdefault((policy.effective_tiers, load_bin), []).append(policy)
    for cell in cells.values():
        for policy in cell[:per_cell]:
            selected[policy.policy_hash] = policy
    return sorted(
        selected.values(),
        key=lambda p: (-p.fit_objective, p.effective_tiers, p.policy_hash),
    )[: search.group_finalists]


def fit_score_group_menu_candidates(
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    omega: float,
    cut_values: np.ndarray,
    group_index: int,
    search: ScoreTieredSearchConfig,
) -> tuple[list[ScoreGroupMenu], dict]:
    groups = reliability_groups(fit, cut_values)
    group_mask = groups == int(group_index)
    thresholds, threshold_quantiles = _threshold_grid(fit, group_mask, search)
    if thresholds.size == 0:
        no_trade = ScoreGroupMenu(
            int(group_index), np.asarray([]), np.asarray([]), np.asarray([], dtype=int),
            np.asarray([]), np.asarray([]), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            "empty-group-no-trade", True,
        )
        return [no_trade], {"group_index": group_index, "empty_group": True}

    values = np.asarray(fit.valuation, dtype=float)
    ell = exposure_per_unit(fit.reliability, cfg, gamma)
    tail_counts = np.asarray([
        np.sum(group_mask & (values >= threshold), axis=1)
        for threshold in thresholds
    ], dtype=float)
    tail_exposure = np.asarray([
        np.sum(ell * (group_mask & (values >= threshold)), axis=1)
        for threshold in thresholds
    ], dtype=float)
    all_coarse: list[ScoreGroupMenu] = []
    evaluated = 0
    parent_policies: list[ScoreGroupMenu] = []
    adaptive_parent_pool_sizes: dict[str, int] = {}
    adaptive_parent_cap_active: dict[str, bool] = {}

    for tiers in range(1, search.max_tiers + 1):
        if thresholds.size < tiers:
            continue
        allowance_grid = _allowance_grid(cfg, search.coarse_allowance_step, tiers)
        increments_grid = np.diff(
            np.column_stack((np.zeros(allowance_grid.shape[0]), allowance_grid)), axis=1
        )
        global_heap: list[tuple] = []
        bin_heaps: dict[int, list[tuple]] = {b: [] for b in range(search.load_bins)}
        serial = 0
        if tiers <= search.exhaustive_tiers:
            threshold_combinations = combinations(range(thresholds.size), tiers)
        else:
            adaptive_parent_pool_sizes[str(tiers)] = len(parent_policies)
            adaptive_parent_cap_active[str(tiers)] = bool(
                len(parent_policies) > search.adaptive_parent_keep
            )
            adaptive: set[tuple[int, ...]] = set()
            for parent in sorted(
                parent_policies, key=lambda policy: -policy.fit_objective
            )[: search.adaptive_parent_keep]:
                parent_idx = tuple(int(x) for x in parent.threshold_indices)
                for new_index in range(thresholds.size):
                    candidate = tuple(sorted((*parent_idx, int(new_index))))
                    if len(set(candidate)) == tiers:
                        adaptive.add(candidate)
            # Always retain a deterministic evenly spaced seed tuple.
            seed = tuple(int(x) for x in np.linspace(
                0, thresholds.size - 1, tiers
            ).round())
            if len(set(seed)) == tiers:
                adaptive.add(seed)
            threshold_combinations = sorted(adaptive)
        for idx_tuple in threshold_combinations:
            idx = np.asarray(idx_tuple, dtype=int)
            mean_counts = tail_counts[idx].mean(axis=1)
            mean_exposure = tail_exposure[idx].mean(axis=1)
            net_coeff = thresholds[idx] * mean_counts - liability_price * mean_exposure
            base_objective = increments_grid @ net_coeff
            mean_load = increments_grid @ mean_counts
            for allowance_row in np.flatnonzero(base_objective > 0.0):
                serial += 1
                score = float(base_objective[allowance_row])
                load = float(mean_load[allowance_row])
                load_bin = min(
                    search.load_bins - 1,
                    int(search.load_bins * load / max(1e-12, 1.5 * cfg.capacity)),
                )
                item = (
                    score,
                    serial,
                    tuple(int(x) for x in idx_tuple),
                    tuple(float(x) for x in allowance_grid[allowance_row]),
                )
                _push_heap(global_heap, item, search.coarse_global_keep_per_tier)
                _push_heap(
                    bin_heaps[load_bin], item, search.coarse_keep_per_load_bin
                )
            evaluated += allowance_grid.shape[0]

        raw = global_heap + [item for heap in bin_heaps.values() for item in heap]
        unique_raw = {
            (item[2], item[3]): item for item in sorted(raw, reverse=True)
        }.values()
        feasible: list[ScoreGroupMenu] = []
        for _, _, idx_tuple, allowance_tuple in unique_raw:
            idx = np.asarray(idx_tuple, dtype=int)
            allowance = np.asarray(allowance_tuple, dtype=float)
            metrics = _candidate_metrics(
                idx, thresholds[idx], allowance, tail_counts, tail_exposure,
                cfg.capacity, liability_price, omega,
            )
            if metrics["objective"] <= 0.0 or metrics["violation"] > search.eps_design + TOL:
                continue
            feasible.append(_group_policy(
                group_index, idx, thresholds, threshold_quantiles, allowance,
                metrics, "coarse-load-diverse",
            ))

        feasible.sort(key=lambda p: -p.fit_objective)
        refinement_bases = feasible[: search.coarse_global_keep_per_tier]
        refined: list[ScoreGroupMenu] = list(feasible)
        shifts = tuple(product((-1.0, 0.0, 1.0), repeat=tiers))
        for base in refinement_bases:
            candidates: set[tuple[float, ...]] = {tuple(base.allowances.tolist())}
            for step in search.refine_steps:
                for shift in shifts:
                    allowance = base.allowances + float(step) * np.asarray(shift)
                    if allowance[0] < cfg.quota_floor - TOL:
                        continue
                    if allowance[-1] > cfg.quota_cap + TOL:
                        continue
                    if allowance.size > 1 and np.any(np.diff(allowance) <= 1e-10):
                        continue
                    candidates.add(tuple(np.round(allowance, 12).tolist()))
            for allowance_tuple in candidates:
                allowance = np.asarray(allowance_tuple, dtype=float)
                metrics = _candidate_metrics(
                    base.threshold_indices, base.thresholds, allowance,
                    tail_counts, tail_exposure, cfg.capacity, liability_price, omega,
                )
                if metrics["objective"] <= 0.0 or metrics["violation"] > search.eps_design + TOL:
                    continue
                refined.append(_group_policy(
                    group_index, base.threshold_indices, thresholds,
                    threshold_quantiles, allowance, metrics, "local-refinement",
                ))
        all_coarse.extend(refined)
        parent_policies = _unique_group_policies(refined)

    no_trade = ScoreGroupMenu(
        group_index=int(group_index),
        thresholds=np.asarray([], dtype=float),
        threshold_quantiles=np.asarray([], dtype=float),
        threshold_indices=np.asarray([], dtype=int),
        allowances=np.asarray([], dtype=float),
        total_prices=np.asarray([], dtype=float),
        fit_objective=0.0,
        fit_revenue=0.0,
        fit_exposure=0.0,
        fit_expected_excess=0.0,
        fit_expected_load=0.0,
        design_violation=0.0,
        source="group-no-trade",
        no_trade=True,
    )
    finalists = _diverse_group_finalists([no_trade, *all_coarse], search, cfg)
    if no_trade.policy_hash not in {p.policy_hash for p in finalists}:
        finalists[-1:] = [no_trade]
    metadata = {
        "group_index": int(group_index),
        "threshold_grid_count": int(thresholds.size),
        "max_tiers": int(search.max_tiers),
        "exhaustive_tiers": int(search.exhaustive_tiers),
        "adaptive_parent_keep": int(search.adaptive_parent_keep),
        "adaptive_parent_pool_sizes": adaptive_parent_pool_sizes,
        "adaptive_parent_cap_active": adaptive_parent_cap_active,
        "coarse_candidates_evaluated": int(evaluated),
        "feasible_refined_candidates": int(len(all_coarse)),
        "group_finalists": int(len(finalists)),
        "fit_only": True,
        "shared_capacity_not_yet_applied": True,
    }
    return finalists, metadata


def evaluate_score_group_menu(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: ScoreGroupMenu,
    cut_values: np.ndarray,
) -> dict[str, np.ndarray]:
    zeros = np.zeros(samples.markets, dtype=float)
    if policy.no_trade:
        return {
            "revenue": zeros.copy(),
            "exposure": zeros.copy(),
            "realized_quota": zeros.copy(),
            "admission_count": zeros.copy(),
        }
    group_mask = reliability_groups(samples, cut_values) == policy.group_index
    chosen = choose_from_bundles(
        samples.valuation, policy.allowances, policy.total_prices
    )
    allowance_lookup = np.concatenate(([0.0], policy.allowances))
    price_lookup = np.concatenate(([0.0], policy.total_prices))
    buyer_allowance = np.where(group_mask, allowance_lookup[chosen], 0.0)
    buyer_price = np.where(group_mask, price_lookup[chosen], 0.0)
    ell = exposure_per_unit(samples.reliability, cfg, gamma)
    return {
        "revenue": buyer_price.sum(axis=1),
        "exposure": (buyer_allowance * ell).sum(axis=1),
        "realized_quota": buyer_allowance.sum(axis=1),
        "admission_count": (group_mask & (chosen > 0)).sum(axis=1).astype(float),
    }


def _joint_policy(
    cut_quantiles: np.ndarray,
    cut_values: np.ndarray,
    group_menus: tuple[ScoreGroupMenu, ...],
    revenue: np.ndarray,
    exposure: np.ndarray,
    load: np.ndarray,
    liability_price: float,
    omega: float,
    capacity: float,
    source: str,
) -> ScoreTieredMenuPolicy:
    excess = np.maximum(load - float(capacity), 0.0)
    return ScoreTieredMenuPolicy(
        cut_quantiles=np.asarray(cut_quantiles, dtype=float),
        cut_values=np.asarray(cut_values, dtype=float),
        group_menus=tuple(group_menus),
        fit_objective=float(np.mean(revenue - liability_price * exposure - omega * excess)),
        fit_revenue=float(revenue.mean()),
        fit_exposure=float(exposure.mean()),
        fit_expected_excess=float(excess.mean()),
        design_violation=float(np.mean(load > float(capacity) + TOL)),
        source=source,
        no_trade=all(menu.no_trade for menu in group_menus),
    )


def _top_joint_unique(
    policies: Iterable[ScoreTieredMenuPolicy], keep: int
) -> list[ScoreTieredMenuPolicy]:
    unique: dict[str, ScoreTieredMenuPolicy] = {}
    for policy in policies:
        old = unique.get(policy.policy_hash)
        if old is None or policy.fit_objective > old.fit_objective:
            unique[policy.policy_hash] = policy
    return sorted(
        unique.values(),
        key=lambda p: (
            -p.fit_objective,
            p.effective_tiers,
            p.design_violation,
            p.policy_hash,
        ),
    )[:keep]


def combine_score_group_menus(
    fit: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    omega: float,
    cut_quantiles: np.ndarray,
    cut_values: np.ndarray,
    group_libraries: tuple[list[ScoreGroupMenu], ...],
    search: ScoreTieredSearchConfig,
) -> tuple[list[ScoreTieredMenuPolicy], dict]:
    n_groups = len(group_libraries)
    if n_groups not in (1, 2, 3):
        raise ValueError("joint score-tiered search supports one, two, or three groups")
    evaluated: list[list[dict[str, np.ndarray]]] = []
    for library in group_libraries:
        evaluated.append([
            evaluate_score_group_menu(fit, cfg, gamma, policy, cut_values)
            for policy in library
        ])

    candidates: list[ScoreTieredMenuPolicy] = []
    if n_groups == 1:
        for i, menu in enumerate(group_libraries[0]):
            piece = evaluated[0][i]
            revenue = piece["revenue"]
            exposure = piece["exposure"]
            load = piece["realized_quota"]
            excess = np.maximum(load - cfg.capacity, 0.0)
            violation = float(np.mean(load > cfg.capacity + TOL))
            objective = float(np.mean(
                revenue - liability_price * exposure - omega * excess
            ))
            if objective <= 0.0 or violation > search.eps_design + TOL:
                continue
            candidates.append(_joint_policy(
                cut_quantiles, cut_values, (menu,), revenue, exposure, load,
                liability_price, omega, cfg.capacity,
                "unconditioned-boundary-shared-capacity",
            ))
        finalists = _top_joint_unique(candidates, search.joint_finalists)
        metadata = {
            "groups": 1,
            "group_library_sizes": [len(group_libraries[0])],
            "partial_feasible_pairs": 0,
            "joint_feasible_candidates": len(candidates),
            "joint_finalists": len(finalists),
            "joint_finalist_keep": int(search.joint_finalists),
            "joint_finalist_cap_active": bool(
                len(candidates) > search.joint_finalists
            ),
            "joint_partial_keep": int(search.joint_partial_keep),
            "joint_partial_cap_active": False,
            "shared_capacity_applied": True,
            "fit_only": True,
            "unconditioned_boundary": True,
        }
        return finalists, metadata

    partials: list[tuple[float, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for i, first in enumerate(group_libraries[0]):
        a = evaluated[0][i]
        for j, second in enumerate(group_libraries[1]):
            b = evaluated[1][j]
            revenue = a["revenue"] + b["revenue"]
            exposure = a["exposure"] + b["exposure"]
            load = a["realized_quota"] + b["realized_quota"]
            excess = np.maximum(load - cfg.capacity, 0.0)
            violation = float(np.mean(load > cfg.capacity + TOL))
            objective = float(np.mean(
                revenue - liability_price * exposure - omega * excess
            ))
            if objective <= 0.0 or violation > search.eps_design + TOL:
                continue
            if n_groups == 2:
                candidates.append(_joint_policy(
                    cut_quantiles, cut_values, (first, second), revenue, exposure,
                    load, liability_price, omega, cfg.capacity, "joint-shared-capacity",
                ))
            else:
                partials.append((objective, i, j, revenue, exposure, load))

    if n_groups == 3:
        partials.sort(key=lambda item: -item[0])
        selected_partials = list(partials[: max(1, search.joint_partial_keep // 2)])
        # Preserve lower-load partials that may combine better with group three.
        load_ordered = sorted(partials, key=lambda item: float(item[5].mean()))
        stride = max(1, len(load_ordered) // max(1, search.joint_partial_keep // 2))
        selected_partials.extend(load_ordered[::stride][: search.joint_partial_keep // 2])
        unique_partial: dict[tuple[int, int], tuple] = {
            (item[1], item[2]): item for item in selected_partials
        }
        for _, i, j, revenue12, exposure12, load12 in unique_partial.values():
            for k, third in enumerate(group_libraries[2]):
                c = evaluated[2][k]
                revenue = revenue12 + c["revenue"]
                exposure = exposure12 + c["exposure"]
                load = load12 + c["realized_quota"]
                excess = np.maximum(load - cfg.capacity, 0.0)
                violation = float(np.mean(load > cfg.capacity + TOL))
                objective = float(np.mean(
                    revenue - liability_price * exposure - omega * excess
                ))
                if objective <= 0.0 or violation > search.eps_design + TOL:
                    continue
                candidates.append(_joint_policy(
                    cut_quantiles, cut_values,
                    (group_libraries[0][i], group_libraries[1][j], third),
                    revenue, exposure, load, liability_price, omega, cfg.capacity,
                    "joint-shared-capacity-beam",
                ))

    finalists = _top_joint_unique(candidates, search.joint_finalists)
    metadata = {
        "groups": n_groups,
        "group_library_sizes": [len(x) for x in group_libraries],
        "partial_feasible_pairs": len(partials),
        "joint_partial_keep": int(search.joint_partial_keep),
        "joint_partial_cap_active": bool(
            n_groups == 3 and len(partials) > search.joint_partial_keep
        ),
        "joint_feasible_candidates": len(candidates),
        "joint_finalists": len(finalists),
        "joint_finalist_keep": int(search.joint_finalists),
        "joint_finalist_cap_active": bool(
            len(candidates) > search.joint_finalists
        ),
        "shared_capacity_applied": True,
        "fit_only": True,
    }
    return finalists, metadata


def evaluate_score_tiered_menu(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: ScoreTieredMenuPolicy,
    liability_price: float,
    omega: float,
) -> dict[str, np.ndarray]:
    zeros = np.zeros(samples.markets, dtype=float)
    if policy.no_trade:
        return {
            "revenue": zeros.copy(), "exposure": zeros.copy(),
            "objective": zeros.copy(), "realized_quota": zeros.copy(),
            "capacity": zeros.copy(), "admission_count": zeros.copy(),
            "exceedance": zeros.copy(), "exceedance_indicator": zeros.copy(),
        }
    pieces = [
        evaluate_score_group_menu(samples, cfg, gamma, menu, policy.cut_values)
        for menu in policy.group_menus
    ]
    revenue = sum((piece["revenue"] for piece in pieces), np.zeros(samples.markets))
    exposure = sum((piece["exposure"] for piece in pieces), np.zeros(samples.markets))
    realized = sum((piece["realized_quota"] for piece in pieces), np.zeros(samples.markets))
    admission = sum((piece["admission_count"] for piece in pieces), np.zeros(samples.markets))
    excess = np.maximum(realized - cfg.capacity, 0.0)
    return {
        "revenue": revenue,
        "exposure": exposure,
        "objective": revenue - liability_price * exposure - omega * excess,
        "realized_quota": realized,
        "capacity": realized,
        "admission_count": admission,
        "exceedance": excess,
        "exceedance_indicator": (realized > cfg.capacity + TOL).astype(float),
    }


def select_score_tiered_menu_on_holdout(
    candidates: Iterable[ScoreTieredMenuPolicy],
    holdout: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    liability_price: float,
    omega: float,
    tolerance_fraction: float = 0.0,
) -> tuple[ScoreTieredMenuPolicy, dict[str, np.ndarray]]:
    scored = []
    for policy in candidates:
        out = evaluate_score_tiered_menu(
            holdout, cfg, gamma, policy, liability_price, omega
        )
        scored.append((policy, out, float(np.mean(out["objective"]))))
    if not scored:
        raise ValueError("score-tiered candidate set is empty")
    best = max(item[2] for item in scored)
    scale = max(1.0, abs(best))
    eligible = [
        item for item in scored
        if item[2] >= best - tolerance_fraction * scale
    ]
    eligible.sort(key=lambda item: (
        item[0].effective_tiers,
        -float(np.mean(item[1]["admission_count"])),
        tuple(item[0].cut_quantiles),
        item[0].policy_hash,
    ))
    return eligible[0][0], eligible[0][1]
