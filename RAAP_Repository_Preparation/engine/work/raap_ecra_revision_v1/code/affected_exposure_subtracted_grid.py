from __future__ import annotations

import numpy as np

from search_grid_refinement import RefinedThresholdGrid


def estimate_exposure_subtracted_on_grid(
    prepared: object,
    grid: RefinedThresholdGrid,
    *,
    sla: object,
) -> object:
    from ecr_raap.exposure_subtracted import (
        per_market_payment_coefficients_exposure_subtracted,
    )
    from ecr_raap.optimize_sla import SLACoefficientTable
    from ecr_raap.sla_admission import admission_counts, k_series_from_counts

    reserves = np.asarray(grid.values, dtype=float)
    quantiles = np.asarray(grid.empirical_quantiles, dtype=float)
    n_reserve = int(reserves.size)
    n_buyers = int(prepared.n_buyers)
    revenue = np.empty((n_reserve, n_buyers), dtype=float)
    exposure = np.empty((n_reserve, n_buyers), dtype=float)
    admission = np.empty((n_reserve, n_buyers), dtype=float)
    admission_rate = np.empty(n_reserve, dtype=float)
    counts = np.empty((n_reserve, int(prepared.markets)), dtype=int)
    for row, reserve in enumerate(reserves):
        admitted = np.asarray(prepared.sorted_scores) >= float(reserve)
        revenue[row] = per_market_payment_coefficients_exposure_subtracted(
            prepared, float(reserve)
        ).mean(axis=0)
        exposure[row] = (
            np.asarray(prepared.sorted_exposure) * admitted
        ).mean(axis=0)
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
