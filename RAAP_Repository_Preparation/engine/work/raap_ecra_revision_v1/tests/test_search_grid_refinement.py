from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from search_grid_refinement import (
    binomial_switch_quantiles,
    build_refined_threshold_grid,
    contains_values,
)


ROOT = Path(__file__).resolve().parents[1]


def test_switch_quantiles_solve_defining_equation() -> None:
    switches = binomial_switch_quantiles(16, 0.04, 0.995)
    assert len(switches) == 15
    assert switches[0][0] == 1
    for k, u in switches:
        assert abs(float(binom.cdf(k, 16, 1.0 - u)) - 0.96) <= 2e-12


def test_refined_grid_contains_every_legacy_value_and_posted_switch() -> None:
    rng = np.random.default_rng(12345)
    values = np.exp(rng.normal(size=(800, 16)))
    grid = build_refined_threshold_grid(
        values,
        n_buyers=16,
        eps_design=0.04,
        refined_points=61,
        legacy_points=31,
        upper_quantile=0.995,
    )
    assert contains_values(grid.values, grid.legacy_values)
    k4 = dict(grid.switch_quantiles)[4]
    target = float(np.quantile(values.ravel(), k4))
    assert np.any(grid.values == target)
    assert "switch-k4-interpolated" in grid.origin_for(target)


def test_switch_candidates_bracket_empirical_admission_probability() -> None:
    values = np.linspace(0.1, 20.0, 800 * 16).reshape(800, 16)
    grid = build_refined_threshold_grid(
        values,
        n_buyers=16,
        eps_design=0.04,
        refined_points=61,
        legacy_points=31,
        upper_quantile=0.995,
    )
    u = dict(grid.switch_quantiles)[4]
    switch_values = [
        value for value, origin in zip(grid.values, grid.origins)
        if "switch-k4" in origin
    ]
    admissions = [float(np.mean(values.ravel() >= value)) for value in switch_values]
    target = 1.0 - u
    assert min(admissions) <= target <= max(admissions)


def test_protocol_keeps_future_samples_unmaterialized() -> None:
    protocol = json.loads((ROOT / "configs" / "revision_protocol_v1.json").read_text())
    future = protocol["future_evaluation"]
    assert future["economic_confirmation"]["status"] == "RESERVED_NOT_MATERIALIZED"
    assert future["sla_risk"]["status"] == "RESERVED_NOT_MATERIALIZED"
    assert protocol["sample_use"]["generate_confirmation_in_c1"] is False


def test_c1_runner_does_not_call_the_three_way_split_builder() -> None:
    source = (ROOT / "code" / "run_c1_search_refinement.py").read_text()
    assert "make_market_splits" not in source
    assert 'deterministic_seed(root_seed, "fit")' in source
    assert 'deterministic_seed(root_seed, "holdout")' in source
