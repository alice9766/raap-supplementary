from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from search_grid_refinement import (
    RefinedThresholdGrid,
    build_refined_threshold_grid,
    contains_values,
    estimate_coefficients_on_grid,
)


@dataclass(frozen=True)
class NestedThresholdGrids:
    grid31: RefinedThresholdGrid
    grid61: RefinedThresholdGrid
    grid121: RefinedThresholdGrid

    def as_mapping(self) -> Mapping[int, RefinedThresholdGrid]:
        return {31: self.grid31, 61: self.grid61, 121: self.grid121}


def nested_weight_grid(
    minimum: float,
    maximum: float,
    points: int,
    parent_points: Iterable[int] = (31, 61),
) -> tuple[float, ...]:
    values: set[float] = set()
    for count in tuple(parent_points) + (int(points),):
        if int(count) < 2:
            raise ValueError("grid sizes must be at least two")
        values.update(
            float(round(x, 12))
            for x in np.linspace(float(minimum), float(maximum), int(count))
        )
    return tuple(sorted(values))


def nested_weight_sets(
    minimum: float, maximum: float
) -> dict[int, tuple[float, ...]]:
    grids = {
        count: tuple(
            float(round(value, 12))
            for value in np.linspace(float(minimum), float(maximum), count)
        )
        for count in (31, 61, 121)
    }
    if not set(grids[31]).issubset(grids[61]):
        raise AssertionError("31-point weight grid is not contained in 61 points")
    if not set(grids[61]).issubset(grids[121]):
        raise AssertionError("61-point weight grid is not contained in 121 points")
    return grids


def iid_point_alpha_grid(
    score_values: np.ndarray,
    *,
    n_buyers: int,
    eps_design: float,
    refined_points: int = 121,
    upper_quantile: float = 0.995,
) -> RefinedThresholdGrid:
    return build_refined_threshold_grid(
        score_values,
        n_buyers=int(n_buyers),
        eps_design=float(eps_design),
        refined_points=int(refined_points),
        legacy_points=31,
        upper_quantile=float(upper_quantile),
        include_switches=True,
    )


def hard_cap_threshold_grid(
    score_values: np.ndarray,
    *,
    n_buyers: int,
    eps_design: float,
    refined_points: int = 121,
    upper_quantile: float = 0.995,
) -> RefinedThresholdGrid:
    return build_refined_threshold_grid(
        score_values,
        n_buyers=int(n_buyers),
        eps_design=float(eps_design),
        refined_points=int(refined_points),
        legacy_points=31,
        upper_quantile=float(upper_quantile),
        include_switches=False,
    )


def joint_admission_switch_values(
    sorted_scores: np.ndarray,
    sla: object,
    upper_quantile: float = 0.995,
) -> tuple[float, ...]:
    """Locate empirical k-epsilon transitions using the joint count sample.

    The search is over realizable score thresholds.  At each transition both
    the score and its immediate right neighbor are retained, so the two sides
    of the admission-count change remain available to the policy search.
    """

    values = np.asarray(sorted_scores, dtype=float)
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("sorted_scores must be a nonempty finite matrix")
    flat = values.ravel()
    ceiling = float(np.quantile(flat, float(upper_quantile)))
    eps = float(getattr(sla, "eps_design"))
    if not 0.0 < eps < 1.0:
        raise ValueError("sla.eps_design must lie in (0, 1)")
    markets, n_buyers = values.shape
    required_markets = int(np.ceil((1.0 - eps) * markets - 1e-12))
    out: set[float] = set()
    # N(r) <= k iff the (k+1)-th highest score is strictly below r.  The
    # empirical (1-eps) requirement therefore changes at one order statistic
    # across markets for each k.  Retain both realizable sides of each switch.
    for k in range(n_buyers):
        pivotal = float(np.partition(values[:, k], required_markets - 1)[
            required_markets - 1
        ])
        if 0.0 <= pivotal <= ceiling:
            out.add(pivotal)
            out.add(float(np.nextafter(pivotal, np.inf)))
    return tuple(sorted(out))


def nested_threshold_grids(
    score_values: np.ndarray,
    *,
    n_buyers: int,
    eps_design: float,
    method: str,
    sla: object,
    upper_quantile: float = 0.995,
) -> NestedThresholdGrids:
    grids: dict[int, RefinedThresholdGrid] = {}
    for points in (31, 61, 121):
        if method == "iid_binomial":
            grids[points] = build_refined_threshold_grid(
                score_values,
                n_buyers=int(n_buyers),
                eps_design=float(eps_design),
                refined_points=points,
                legacy_points=31,
                upper_quantile=float(upper_quantile),
                include_switches=points > 31,
            )
        elif method == "joint_admission_count":
            if points == 31:
                grids[points] = build_refined_threshold_grid(
                    score_values,
                    n_buyers=int(n_buyers),
                    eps_design=float(eps_design),
                    refined_points=31,
                    legacy_points=31,
                    upper_quantile=float(upper_quantile),
                    include_switches=False,
                )
            else:
                grids[points] = joint_admission_threshold_grid(
                    score_values,
                    n_buyers=int(n_buyers),
                    eps_design=float(eps_design),
                    sla=sla,
                    refined_points=points,
                    upper_quantile=float(upper_quantile),
                )
        elif method == "hard_cap":
            grids[points] = hard_cap_threshold_grid(
                score_values,
                n_buyers=int(n_buyers),
                eps_design=float(eps_design),
                refined_points=points,
                upper_quantile=float(upper_quantile),
            )
        else:
            raise ValueError(f"unknown threshold method: {method}")
    if not contains_values(grids[61].values, grids[31].values):
        raise AssertionError("31-point threshold candidates are missing from 61 points")
    if not contains_values(grids[121].values, grids[61].values):
        raise AssertionError("61-point threshold candidates are missing from 121 points")
    return NestedThresholdGrids(grids[31], grids[61], grids[121])


def joint_admission_threshold_grid(
    score_values: np.ndarray,
    *,
    n_buyers: int,
    eps_design: float,
    sla: object,
    refined_points: int = 121,
    upper_quantile: float = 0.995,
) -> RefinedThresholdGrid:
    base = hard_cap_threshold_grid(
        score_values,
        n_buyers=n_buyers,
        eps_design=eps_design,
        refined_points=refined_points,
        upper_quantile=upper_quantile,
    )
    switches = joint_admission_switch_values(score_values, sla, upper_quantile)
    store: dict[float, set[str]] = {
        float(value): set(origin.split("+"))
        for value, origin in zip(base.values, base.origins)
    }
    for value in switches:
        store.setdefault(float(value), set()).add("joint-count-switch")
    values = np.asarray(sorted(store), dtype=float)
    flat = np.asarray(score_values, dtype=float).ravel()
    quantiles = np.asarray([float(np.mean(flat <= value)) for value in values])
    origins = tuple("+".join(sorted(store[float(value)])) for value in values)
    return RefinedThresholdGrid(
        values=values,
        empirical_quantiles=quantiles,
        origins=origins,
        switch_quantiles=tuple(),
        legacy_values=base.legacy_values,
    )


def coefficient_table_for_method(
    prepared: object,
    *,
    method: str,
    sla: object,
    eps_design: float,
    refined_points: int = 121,
    upper_quantile: float = 0.995,
) -> tuple[RefinedThresholdGrid, object]:
    scores = np.asarray(prepared.sorted_scores, dtype=float)
    if method == "iid_binomial":
        grid = iid_point_alpha_grid(
            scores,
            n_buyers=int(prepared.n_buyers),
            eps_design=eps_design,
            refined_points=refined_points,
            upper_quantile=upper_quantile,
        )
    elif method == "joint_admission_count":
        grid = joint_admission_threshold_grid(
            scores,
            n_buyers=int(prepared.n_buyers),
            eps_design=eps_design,
            sla=sla,
            refined_points=refined_points,
            upper_quantile=upper_quantile,
        )
    elif method == "hard_cap":
        grid = hard_cap_threshold_grid(
            scores,
            n_buyers=int(prepared.n_buyers),
            eps_design=eps_design,
            refined_points=refined_points,
            upper_quantile=upper_quantile,
        )
    else:
        raise ValueError(f"unknown threshold method: {method}")
    return grid, estimate_coefficients_on_grid(prepared, grid, sla=sla)
