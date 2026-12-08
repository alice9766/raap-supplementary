from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "code" / "src"
sys.path.insert(0, str(SRC))

from ecr_raap.config import ModelConfig, SampleConfig, SearchConfig
from ecr_raap.environment import exposure_per_unit
from ecr_raap.mechanism import allocation_integral_payment, layered_critical_payment
from ecr_raap.quota_solver_sla import solve_quota_generic_lp, solve_quota_sla
from ecr_raap.splits import make_market_splits


def test_submission_defaults_match_main_protocol() -> None:
    sample = SampleConfig()
    search = SearchConfig()
    assert (sample.optimization_markets, sample.holdout_markets, sample.confirmation_markets) == (800, 1800, 2400)
    assert search.kappa_min == 0.0
    assert search.kappa_max == 1.0
    assert search.near_optimal_tolerance == 0.0


def test_exposure_normalization_and_monotonicity() -> None:
    cfg = ModelConfig(reliability_floor=0.2)
    e = np.array([0.2, 0.4, 0.7, 1.0])
    ell = exposure_per_unit(e, cfg, gamma=2.0)
    assert np.isclose(ell[0], 1.0)
    assert np.isclose(ell[-1], 0.0)
    assert np.all(np.diff(ell) <= 0.0)


def test_layered_payment_matches_allocation_integral() -> None:
    rng = np.random.default_rng(20260713)
    quotas = np.array([3.0, 3.0, 2.0, 0.5, 0.5, 0.5])
    for _ in range(50):
        reliability = float(rng.uniform(0.25, 1.0))
        kappa = float(rng.uniform(0.0, 1.0))
        reserve = float(rng.uniform(0.3, 1.2))
        rivals = rng.uniform(0.2, 3.0, quotas.size - 1)
        report = float(rng.uniform(0.1, 5.0))
        layered = layered_critical_payment(report, reliability, kappa, rivals, quotas, reserve)
        integral = allocation_integral_payment(report, reliability, kappa, rivals, quotas, reserve)
        assert np.isclose(layered, integral, atol=1e-9, rtol=1e-9)


def test_exact_quota_solver_matches_generic_lp() -> None:
    rng = np.random.default_rng(20260714)
    for _ in range(40):
        c = rng.normal(size=16)
        k = int(rng.integers(1, 9))
        capacity = 12.0
        floor = 0.5
        cap = 3.0
        exact = solve_quota_sla(c, k, capacity, floor, cap)
        generic = solve_quota_generic_lp(c, k, capacity, floor, cap)
        assert exact["status"] == "optimal"
        assert generic["status"] == "optimal"
        assert np.isclose(exact["objective"], generic["objective"], atol=1e-8, rtol=1e-8)
        assert exact["n_levels"] <= 3
        assert np.all(np.diff(exact["quota"]) <= 1e-9)
        assert exact["capacity_use"] <= capacity + 1e-8


def test_fit_selection_confirmation_splits_are_distinct() -> None:
    bundle = make_market_splits(2026071201, ModelConfig(), rho=-0.4, fit_markets=50, holdout_markets=60, confirm_markets=70)
    assert len({bundle.fit_hash, bundle.holdout_hash, bundle.confirm_hash}) == 3
    assert len({bundle.fit_seed, bundle.holdout_seed, bundle.confirm_seed}) == 3


def test_score_noise_submission_protocol_and_boundary() -> None:
    d = pd.read_csv(ROOT / "data" / "score_noise_c12.csv")
    assert d.shape[0] == 40
    assert d["seed"].nunique() == 10
    assert set(d["sigma"]) == {0.0, 0.2, 0.4, 0.8}
    assert (d[["fit_markets", "holdout_markets", "confirmation_markets"]].drop_duplicates().to_numpy() == np.array([[800, 1800, 2400]])).all()
    assert d["kappa_RAAP"].between(0.0, 1.0).all()
    severe = d[np.isclose(d["sigma"], 0.8)].copy()
    severe["delta_rep"] = 100.0 * (severe["J_RAAP"] - severe["J_RANK"]) / severe["J_RANK"].abs()
    assert (severe["delta_rep"] < 0.0).all()
    assert (severe["kappa_RAAP"] > 0.0).all()
    assert d["violation_ucb_RAAP"].max() < 0.05


def test_alignment_boundary_refinement_protocol() -> None:
    d = pd.read_csv(ROOT / "data" / "alignment_boundary_validation.csv")
    refined = d[d["kappa_grid_points"] == 61]
    assert refined["seed"].nunique() == 20
    assert set(refined["lam"]) == {4.0, 6.0, 8.0, 10.0}
    assert refined["kappa_RAAP"].between(0.0, 1.0).all()
    high = refined[np.isclose(refined["lam"], 10.0)]
    assert (high["kappa_RAAP"] > 0.0).all()
    assert high["delta_rep"].mean() > 0.5


def test_main_cube_uses_only_declared_policy_classes_and_sla() -> None:
    d = pd.read_csv(ROOT / "data" / "expanded_master_cube.csv")
    allowed = {"RAAP", "reputation_uniform", "rank_allowance", "posted_price"}
    assert set(d["mechanism"].unique()).issubset(allowed)
    assert d["kappa"].dropna().between(0.0, 1.0).all()
    main = d[(d["capacity"].isin([8.0, 12.0, 14.0])) & (d["rho"].isin([-0.4, 0.0, 0.4]))]
    assert main["violation_ucb"].dropna().max() < 0.05


def main() -> None:
    tests = (
        test_submission_defaults_match_main_protocol,
        test_exposure_normalization_and_monotonicity,
        test_layered_payment_matches_allocation_integral,
        test_exact_quota_solver_matches_generic_lp,
        test_fit_selection_confirmation_splits_are_distinct,
        test_score_noise_submission_protocol_and_boundary,
        test_alignment_boundary_refinement_protocol,
        test_main_cube_uses_only_declared_policy_classes_and_sla,
    )
    for test in tests:
        test()
    print(f"submission package tests: PASS ({len(tests)} checks)")


if __name__ == "__main__":
    main()
