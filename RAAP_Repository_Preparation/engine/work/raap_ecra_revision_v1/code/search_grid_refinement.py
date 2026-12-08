from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.stats import beta

from ecr_raap.baseline_fixed_plan import FixedPlanGrid
from ecr_raap.mechanism import PreparedMarkets, per_market_payment_coefficients
from ecr_raap.optimize_sla import SLACoefficientTable
from ecr_raap.sla_admission import SLAConfig, admission_counts, k_series_from_counts


@dataclass(frozen=True)
class RefinedThresholdGrid:
    values: np.ndarray
    empirical_quantiles: np.ndarray
    origins: tuple[str, ...]
    switch_quantiles: tuple[tuple[int, float], ...]
    legacy_values: np.ndarray

    def origin_for(self, value: float) -> str:
        exact = np.flatnonzero(self.values == float(value))
        if exact.size:
            return self.origins[int(exact[0])]
        close = np.flatnonzero(np.isclose(self.values, float(value), atol=0.0, rtol=1e-14))
        if close.size != 1:
            raise KeyError(f"threshold {value!r} is not uniquely represented")
        return self.origins[int(close[0])]


def binomial_switch_quantiles(
    n_buyers: int,
    eps_design: float,
    upper_quantile: float = 1.0,
) -> tuple[tuple[int, float], ...]:
    """Return u_k satisfying P(Binomial(n, 1-u_k) <= k) = 1-eps."""
    if int(n_buyers) <= 0:
        raise ValueError("n_buyers must be positive")
    if not 0.0 < float(eps_design) < 1.0:
        raise ValueError("eps_design must lie in (0, 1)")
    if not 0.0 < float(upper_quantile) <= 1.0:
        raise ValueError("upper_quantile must lie in (0, 1]")
    out: list[tuple[int, float]] = []
    for k in range(int(n_buyers)):
        u = float(beta.ppf(1.0 - float(eps_design), int(n_buyers) - k, k + 1))
        if u <= float(upper_quantile) + 1e-15:
            out.append((k, u))
    return tuple(out)


def _record(store: dict[float, set[str]], value: float, label: str) -> None:
    if np.isfinite(value) and value >= 0.0:
        store.setdefault(float(value), set()).add(str(label))


def build_refined_threshold_grid(
    values: np.ndarray,
    *,
    n_buyers: int,
    eps_design: float,
    refined_points: int = 61,
    legacy_points: int = 31,
    upper_quantile: float = 0.995,
    include_switches: bool = True,
) -> RefinedThresholdGrid:
    """Create a nested empirical threshold grid from fit-split values only.

    Each theoretical Binomial switch contributes the interpolated empirical
    quantile and realizable thresholds immediately to its two sides.  Crossing
    those thresholds can change the fitted admission probability and K_eps.
    """
    flat = np.asarray(values, dtype=float).ravel()
    if flat.size == 0 or not np.isfinite(flat).all():
        raise ValueError("values must be a nonempty finite array")
    if int(refined_points) < 2 or int(legacy_points) < 2:
        raise ValueError("grid sizes must be at least two")
    if int(refined_points) < int(legacy_points):
        raise ValueError("refined_points must not be smaller than legacy_points")

    store: dict[float, set[str]] = {}
    _record(store, 0.0, "zero")

    legacy_probs = np.linspace(0.0, float(upper_quantile), int(legacy_points))
    legacy_values = np.unique(np.concatenate(([0.0], np.quantile(flat, legacy_probs))))
    for value in legacy_values:
        _record(store, float(value), "legacy-grid")

    refined_probs = np.linspace(0.0, float(upper_quantile), int(refined_points))
    for value in np.unique(np.concatenate(([0.0], np.quantile(flat, refined_probs)))):
        _record(store, float(value), "refined-grid")

    switches = binomial_switch_quantiles(n_buyers, eps_design, upper_quantile)
    if include_switches:
        ordered = np.sort(flat)
        last = ordered.size - 1
        for k, u in switches:
            position = float(u) * last
            lower_index = int(np.floor(position))
            upper_index = int(np.ceil(position))
            interpolated = float(np.quantile(flat, u))
            lower = float(ordered[lower_index])
            upper = float(ordered[upper_index])
            _record(store, interpolated, f"switch-k{k}-interpolated")
            _record(store, lower, f"switch-k{k}-left")
            _record(store, float(np.nextafter(upper, np.inf)), f"switch-k{k}-right")

    grid_values = np.asarray(sorted(store), dtype=float)
    quantiles = np.asarray([float(np.mean(flat <= value)) for value in grid_values])
    origins = tuple("+".join(sorted(store[float(value)])) for value in grid_values)
    return RefinedThresholdGrid(
        values=grid_values,
        empirical_quantiles=quantiles,
        origins=origins,
        switch_quantiles=switches,
        legacy_values=np.asarray(legacy_values, dtype=float),
    )


def estimate_coefficients_on_grid(
    prepared: PreparedMarkets,
    grid: RefinedThresholdGrid,
    *,
    sla: SLAConfig,
) -> SLACoefficientTable:
    reserves = np.asarray(grid.values, dtype=float)
    quantiles = np.asarray(grid.empirical_quantiles, dtype=float)
    n_reserve = reserves.size
    n_buyers = prepared.n_buyers
    revenue = np.empty((n_reserve, n_buyers))
    exposure = np.empty((n_reserve, n_buyers))
    admission = np.empty((n_reserve, n_buyers))
    admission_rate = np.empty(n_reserve)
    counts = np.empty((n_reserve, prepared.markets), dtype=int)

    for row, reserve in enumerate(reserves):
        admitted = prepared.sorted_scores >= float(reserve)
        revenue[row] = per_market_payment_coefficients(prepared, float(reserve)).mean(axis=0)
        exposure[row] = (prepared.sorted_exposure * admitted).mean(axis=0)
        admission[row] = admitted.mean(axis=0)
        admission_rate[row] = float(admitted.mean())
        counts[row] = admission_counts(admitted)

    series = k_series_from_counts(counts, n_buyers, sla)
    return SLACoefficientTable(
        reserve=reserves,
        reserve_quantile=quantiles,
        revenue=revenue,
        exposure=exposure,
        admission=admission,
        admission_rate=admission_rate,
        admitted_counts=series.admitted_counts,
        alpha_hat=series.alpha_hat,
        k_eps=series.k_eps,
        m_calib=series.m_calib,
        eps_design=sla.eps_design,
        k_method=sla.k_method,
        ucb_conf=sla.ucb_conf,
    )


def fixed_plan_grid_from_refined(grid: RefinedThresholdGrid) -> FixedPlanGrid:
    return FixedPlanGrid(
        prices=np.asarray(grid.values, dtype=float),
        quantiles=np.asarray(grid.empirical_quantiles, dtype=float),
        n_points=int(grid.values.size),
        upper_quantile=float(np.max(grid.empirical_quantiles)),
        source="fit_split_refined_grid_with_binomial_switches",
    )


def contains_values(container: Iterable[float], required: Iterable[float]) -> bool:
    values = np.asarray(tuple(container), dtype=float)
    return all(bool(np.any(values == float(item))) for item in required)
