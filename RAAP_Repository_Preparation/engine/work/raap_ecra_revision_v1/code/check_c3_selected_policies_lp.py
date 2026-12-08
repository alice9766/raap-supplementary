from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def fixed_break_lp(c, prob, m, k, capacity, floor, cap, omega) -> float:
    n = len(c)
    admitted = np.arange(n + 1, dtype=float)
    alpha = np.minimum(admitted, float(m))
    beta = np.maximum(admitted - float(m), 0.0)
    objective = np.concatenate(([
        -float(np.sum(c[:m])), -float(np.sum(c[m:]))
    ], float(omega) * prob))
    rows = []
    bounds = []
    monotone = np.zeros(n + 3)
    monotone[1] = 1.0
    monotone[0] = -1.0
    rows.append(monotone)
    bounds.append(0.0)
    if k > 0:
        sla = np.zeros(n + 3)
        sla[0] = min(m, k)
        sla[1] = max(k - m, 0)
        rows.append(sla)
        bounds.append(capacity)
    for count in range(n + 1):
        excess = np.zeros(n + 3)
        excess[0] = alpha[count]
        excess[1] = beta[count]
        excess[2 + count] = -1.0
        rows.append(excess)
        bounds.append(capacity)
    result = linprog(
        objective,
        A_ub=np.asarray(rows),
        b_ub=np.asarray(bounds),
        bounds=[(floor, cap), (floor, cap)] + [(0.0, None)] * (n + 1),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return -float(result.fun)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.revision_root.resolve()
    package = args.package_root.resolve()
    sys.path.insert(0, str(package / "code" / "src"))
    sys.path.insert(0, str(root / "code"))

    from ecr_raap.config import ModelConfig
    from ecr_raap.environment import sample_markets
    from ecr_raap.exceedance import admission_count_probabilities
    from ecr_raap.intervals import deterministic_seed
    from ecr_raap.mechanism import prepare_markets, per_market_payment_coefficients
    from ecr_raap.sla_admission import MARGIN_ONLY
    from search_grid_refinement import build_refined_threshold_grid, estimate_coefficients_on_grid

    config = json.loads((root / "configs" / "c3_two_level_v1.json").read_text())
    base = json.loads((root / "configs" / "c1_search_refinement_v1.json").read_text())
    model = base["model"]
    cfg = ModelConfig(
        n_buyers=int(model["n_buyers"]),
        capacity=float(model["capacity"]),
        quota_floor=float(model["quota_floor"]),
        quota_cap=float(model["quota_cap"]),
    )
    lam = float(model["lambda"])
    omega = float(model["omega"])
    gamma = float(model["gamma"])
    data = pd.read_csv(root / "results" / "c3" / "c3_seed_policy_results.csv")

    records = []
    for (root_seed, rho), group in data.groupby(["root_seed", "rho"], sort=True):
        fit = sample_markets(
            int(base["samples"]["fit"]), cfg, float(rho),
            int(deterministic_seed(int(root_seed), "fit")),
        )
        selection = sample_markets(
            int(base["samples"]["selection"]), cfg, float(rho),
            int(deterministic_seed(int(root_seed), "holdout")),
        )
        prepared_selection = {}
        for row in group.itertuples(index=False):
            kappa = float(row.kappa)
            if kappa not in prepared_selection:
                prepared_selection[kappa] = prepare_markets(selection, cfg, kappa, gamma)
            prepared = prepared_selection[kappa]
            quota = np.asarray(json.loads(row.quota_vector), dtype=float)
            admitted = prepared.sorted_scores >= float(row.reserve)
            revenue = per_market_payment_coefficients(prepared, float(row.reserve)) @ quota
            exposure = (prepared.sorted_exposure * admitted) @ quota
            load = admitted @ quota
            objective = revenue - lam * exposure - omega * np.maximum(load - cfg.capacity, 0.0)
            direct_selection = float(objective.mean())
            record = {
                "root_seed": int(root_seed),
                "rho": float(rho),
                "mechanism": str(row.mechanism),
                "reported_selection_J": float(row.selection_J),
                "direct_selection_J": direct_selection,
                "selection_residual": direct_selection - float(row.selection_J),
                "reported_fit_J": float(row.fit_J),
                "lp_fit_J": float("nan"),
                "lp_fit_residual": float("nan"),
            }

            if row.mechanism == "up_to_two_levels":
                prepared_fit = prepare_markets(fit, cfg, kappa, gamma)
                grid = build_refined_threshold_grid(
                    prepared_fit.sorted_scores,
                    n_buyers=cfg.n_buyers,
                    eps_design=float(model["eps_design"]),
                    refined_points=int(config["threshold_quantile_points"]),
                    legacy_points=int(config["legacy_threshold_quantile_points"]),
                    upper_quantile=float(config["threshold_quantile_upper"]),
                    include_switches=bool(config["include_binomial_switch_quantiles"]),
                )
                table = estimate_coefficients_on_grid(prepared_fit, grid, sla=MARGIN_ONLY)
                matches = np.flatnonzero(np.isclose(
                    table.reserve, float(row.reserve), atol=0.0, rtol=1e-14
                ))
                if matches.size != 1:
                    raise AssertionError("selected two-level reserve did not map uniquely")
                index = int(matches[0])
                net = table.revenue[index] - lam * table.exposure[index]
                prob = admission_count_probabilities(
                    table.admitted_counts[index], cfg.n_buyers
                )
                lp_value = max(
                    fixed_break_lp(
                        net, prob, m, int(table.k_eps[index]), cfg.capacity,
                        cfg.quota_floor, cfg.quota_cap, omega,
                    )
                    for m in range(1, cfg.n_buyers)
                )
                record["lp_fit_J"] = lp_value
                record["lp_fit_residual"] = lp_value - float(row.fit_J)
            records.append(record)

    frame = pd.DataFrame(records).sort_values(["rho", "root_seed", "mechanism"])
    output = root / "results" / "c3" / "c3_selected_policy_independent_check.csv"
    frame.to_csv(output, index=False, float_format="%.17g")
    selection_max = float(frame["selection_residual"].abs().max())
    lp_max = float(
        frame.loc[frame["mechanism"] == "up_to_two_levels", "lp_fit_residual"].abs().max()
    )
    report = {
        "status": "PASS" if selection_max <= 1e-10 and lp_max <= 2e-8 else "FAIL",
        "selected_policies_directly_recomputed": int(len(frame)),
        "selected_two_level_policies_checked_by_independent_lp": int(
            (frame["mechanism"] == "up_to_two_levels").sum()
        ),
        "selection_J_max_absolute_residual": selection_max,
        "two_level_fit_J_max_absolute_lp_residual": lp_max,
    }
    (root / "results" / "c3" / "c3_independent_check.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    if report["status"] != "PASS":
        raise RuntimeError(report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
