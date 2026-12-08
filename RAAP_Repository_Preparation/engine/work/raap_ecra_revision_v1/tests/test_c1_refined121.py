from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from search_grid_refinement import build_refined_threshold_grid, contains_values


ROOT = Path(__file__).resolve().parents[1]


def test_121_grid_contains_the_61_grid_values() -> None:
    rng = np.random.default_rng(9876)
    values = rng.lognormal(size=(800, 16))
    grid61 = build_refined_threshold_grid(
        values,
        n_buyers=16,
        eps_design=0.04,
        refined_points=61,
        legacy_points=31,
        upper_quantile=0.995,
    )
    grid121 = build_refined_threshold_grid(
        values,
        n_buyers=16,
        eps_design=0.04,
        refined_points=121,
        legacy_points=61,
        upper_quantile=0.995,
    )
    assert contains_values(grid121.values, grid61.values)


def test_adaptive_config_does_not_generate_confirmation() -> None:
    config = json.loads((ROOT / "configs" / "c1_adaptive_refinement_v1.json").read_text())
    assert config["parent_search_version"] == "refined61_switch"
    assert config["search_version"] == "refined121_switch"
    assert config["generate_confirmation"] is False


def test_121_runner_uses_only_fit_and_holdout_seed_tags() -> None:
    source = (ROOT / "code" / "run_c1_refined121.py").read_text()
    assert 'deterministic_seed(root_seed, "fit")' in source
    assert 'deterministic_seed(root_seed, "holdout")' in source
    assert "make_market_splits" not in source
