from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent / "raap_readonly" / "RAAP_Reproducible_Project_Package_v1.0"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(PACKAGE / "code" / "src"))

from ecr_raap.config import ModelConfig
from ecr_raap.environment import sample_markets
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import candidates_for_table_omega
from ecr_raap.sla_admission import MARGIN_ONLY

from search_grid_refinement import build_refined_threshold_grid, estimate_coefficients_on_grid
from two_level_candidates import candidates_for_table_two_level


def test_fixed_outer_coordinate_classes_are_nested_on_fit_sample():
    cfg = ModelConfig(n_buyers=16, capacity=12.0, quota_floor=0.5, quota_cap=3.0)
    fit = sample_markets(180, cfg, -0.4, 91347)
    prepared = prepare_markets(fit, cfg, 0.7, 2.0)
    grid = build_refined_threshold_grid(
        prepared.sorted_scores,
        n_buyers=cfg.n_buyers,
        eps_design=0.04,
        refined_points=17,
        legacy_points=9,
        upper_quantile=0.995,
        include_switches=True,
    )
    table = estimate_coefficients_on_grid(prepared, grid, sla=MARGIN_ONLY)
    one = candidates_for_table_omega(
        table, 0.7, 6.0, cfg, False, "one_level", omega=1.0
    )
    two = candidates_for_table_two_level(table, 0.7, 6.0, cfg, omega=1.0)
    full = candidates_for_table_omega(
        table, 0.7, 6.0, cfg, True, "full_raap", omega=1.0
    )
    one_by_reserve = {round(float(p.reserve), 13): p for p in one if not p.no_trade}
    two_by_reserve = {round(float(p.reserve), 13): p for p in two if not p.no_trade}
    full_by_reserve = {round(float(p.reserve), 13): p for p in full if not p.no_trade}
    common = set(one_by_reserve) & set(two_by_reserve) & set(full_by_reserve)
    assert common
    for reserve in common:
        assert two_by_reserve[reserve].fit_objective + 2e-8 >= one_by_reserve[reserve].fit_objective
        assert full_by_reserve[reserve].fit_objective + 2e-8 >= two_by_reserve[reserve].fit_objective
        assert two_by_reserve[reserve].quota_levels <= 2
        assert full_by_reserve[reserve].quota_levels <= 3
