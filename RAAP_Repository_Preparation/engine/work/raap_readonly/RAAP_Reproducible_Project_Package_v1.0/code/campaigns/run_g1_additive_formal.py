"""Formal Gate-1 exposure-subtracted comparison.

Execution is deliberately two-stage:

1. fit and select every additive policy; apply the predeclared eta-boundary
   rule without evaluating confirmation outcomes;
2. write and reload the frozen policy file, then evaluate the untouched
   confirmation markets together with the already-frozen RAAP and rank policies.

The script refuses to overwrite an existing formal output directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.exposure_subtracted import (
    ExposureSubtractedPolicy,
    candidates_for_exposure_subtracted_table,
    estimate_coefficients_exposure_subtracted,
    evaluate_exposure_subtracted_policy,
    prepare_exposure_subtracted_markets,
    select_exposure_subtracted_on_holdout,
    top_exposure_subtracted_candidates,
)
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import OmegaPolicy, evaluate_policy_omega
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _grid(spec: dict) -> tuple[float, ...]:
    return tuple(float(x) for x in np.linspace(
        float(spec["minimum"]), float(spec["maximum"]), int(spec["points"])
    ))


def _stats(out: dict[str, np.ndarray], lam: float, omega: float) -> dict[str, float]:
    revenue = np.asarray(out["revenue"], dtype=float)
    exposure = np.asarray(out["exposure"], dtype=float)
    objective = np.asarray(out["objective"], dtype=float)
    realized = np.asarray(out["realized_quota"], dtype=float)
    excess = np.asarray(out["exceedance"], dtype=float)
    indicator = np.asarray(out["exceedance_indicator"], dtype=float)
    identity = objective - (revenue - lam * exposure - omega * excess)
    positive = excess[excess > 0.0]
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "lambda_L": float(lam * exposure.mean()),
        "O": float(excess.mean()),
        "omega_O": float(omega * excess.mean()),
        "admission_count": float(np.asarray(out["admission_count"]).mean()),
        "exceedance_frequency": float(indicator.mean()),
        "conditional_excess": float(positive.mean()) if positive.size else 0.0,
        "mean_realized_quota": float(realized.mean()),
        "objective_identity_max_residual": float(np.max(np.abs(identity))),
    }


def _row_for_reserve(table, reserve: float) -> int | None:
    if not np.isfinite(reserve):
        return None
    exact = np.flatnonzero(table.reserve == float(reserve))
    if exact.size:
        return int(exact[0])
    close = np.flatnonzero(np.isclose(table.reserve, reserve, atol=0.0, rtol=1e-14))
    if close.size != 1:
        raise RuntimeError(f"cannot map reserve={reserve} to a coefficient row")
    return int(close[0])


def _serialize_additive(
    policy: ExposureSubtractedPolicy,
    root_seed: int,
    rho: float,
    split,
    table,
    fit_out,
    selection_out,
) -> dict:
    row = _row_for_reserve(table, policy.reserve)
    return {
        "root_seed": int(root_seed),
        "rho": float(rho),
        "policy_class": policy.policy_class,
        "eta": float(policy.eta),
        "theta": float(policy.theta),
        "reserve": float(policy.reserve),
        "reserve_quantile": float(policy.reserve_quantile),
        "quota": [float(x) for x in np.asarray(policy.quota, dtype=float)],
        "fit_objective": float(policy.fit_objective),
        "fit_revenue": float(policy.fit_revenue),
        "fit_exposure": float(policy.fit_exposure),
        "fit_capacity": float(policy.fit_capacity),
        "quota_levels": int(policy.quota_levels),
        "positive_upgrades": int(policy.positive_upgrades),
        "no_trade": bool(policy.no_trade),
        "fit_exceedance": float(policy.fit_exceedance),
        "fit_exceedance_probability": float(policy.fit_exceedance_probability),
        "omega": float(policy.omega),
        "capacity_limit": float(policy.capacity_limit),
        "k_eps": 0 if row is None else int(table.k_eps[row]),
        "fit_hash": split.fit_hash,
        "selection_hash": split.holdout_hash,
        "confirmation_hash": split.confirm_hash,
        "fit_stats": _stats(fit_out, 6.0, 1.0),
        "selection_stats": _stats(selection_out, 6.0, 1.0),
    }


def _deserialize_additive(record: dict) -> ExposureSubtractedPolicy:
    return ExposureSubtractedPolicy(
        policy_class=record["policy_class"],
        eta=float(record["eta"]),
        theta=float(record["theta"]),
        reserve=float(record["reserve"]),
        reserve_quantile=float(record["reserve_quantile"]),
        quota=np.asarray(record["quota"], dtype=float),
        fit_objective=float(record["fit_objective"]),
        fit_revenue=float(record["fit_revenue"]),
        fit_exposure=float(record["fit_exposure"]),
        fit_capacity=float(record["fit_capacity"]),
        quota_levels=int(record["quota_levels"]),
        positive_upgrades=int(record["positive_upgrades"]),
        no_trade=bool(record["no_trade"]),
        fit_exceedance=float(record["fit_exceedance"]),
        fit_exceedance_probability=float(record["fit_exceedance_probability"]),
        omega=float(record["omega"]),
        capacity_limit=float(record["capacity_limit"]),
    )


def _baseline_row(
    baseline: pd.DataFrame, root_seed: int, rho: float, mechanism: str
) -> pd.Series:
    mask = (
        (baseline["root_seed"] == int(root_seed))
        & np.isclose(baseline["rho"], float(rho), atol=1e-12, rtol=0.0)
        & np.isclose(baseline["capacity"], 12.0)
        & np.isclose(baseline["lam"], 6.0)
        & np.isclose(baseline["gamma"], 2.0)
        & np.isclose(baseline["omega"], 1.0)
        & (baseline["mechanism"] == mechanism)
    )
    rows = baseline.loc[mask]
    if len(rows) != 1:
        raise RuntimeError(
            f"expected one baseline row for root={root_seed}, rho={rho}, "
            f"mechanism={mechanism}; found {len(rows)}"
        )
    return rows.iloc[0]


def _baseline_policy(row: pd.Series) -> OmegaPolicy:
    quota = np.asarray(json.loads(row["quota_vector"]), dtype=float)
    return OmegaPolicy(
        policy_class=str(row["mechanism"]),
        kappa=float(row["kappa"]),
        reserve=float(row["reserve"]),
        reserve_quantile=float(row["reserve_quantile"]),
        quota=quota,
        fit_objective=float(row["fit_J"]),
        fit_revenue=float(row["fit_R"]),
        fit_exposure=float(row["fit_L"]),
        fit_capacity=float(row["fit_mean_S_over_C"] * row["capacity"]),
        quota_levels=int(row["quota_levels"]),
        positive_upgrades=int(row["positive_increments"]),
        no_trade=bool(row["no_trade"]),
        fit_exceedance=float(row["fit_O"]),
        fit_exceedance_probability=float(row["fit_violation_rate"]),
        omega=float(row["omega"]),
        capacity_limit=float(row["capacity"]),
    )


def _select_cell(
    root_seed: int,
    rho: float,
    etas: tuple[float, ...],
    cfg: ModelConfig,
    search: SearchConfig,
    cfg_json: dict,
) -> dict:
    split = make_market_splits(
        root_seed,
        cfg,
        rho,
        int(cfg_json["fit_markets"]),
        int(cfg_json["selection_markets"]),
        int(cfg_json["confirmation_markets"]),
    )
    lam = float(cfg_json["lambda"])
    omega = float(cfg_json["omega"])
    gamma = float(cfg_json["gamma"])
    fit_prepared = {
        eta: prepare_exposure_subtracted_markets(split.fit, cfg, eta, lam, gamma)
        for eta in etas
    }
    selection_prepared = {
        eta: prepare_exposure_subtracted_markets(split.holdout, cfg, eta, lam, gamma)
        for eta in etas
    }
    tables = {
        eta: estimate_coefficients_exposure_subtracted(
            fit_prepared[eta], search, sla=MARGIN_ONLY
        ) for eta in etas
    }
    finalists: list[ExposureSubtractedPolicy] = []
    for eta in etas:
        candidates = candidates_for_exposure_subtracted_table(
            tables[eta], eta, lam, cfg, tiered=True, omega=omega
        )
        selected, _ = select_exposure_subtracted_on_holdout(
            top_exposure_subtracted_candidates(
                candidates, search.top_reserves_per_kappa
            ),
            selection_prepared,
            lam,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=0.0,
        )
        finalists.append(selected)
    selected, selection_out = select_exposure_subtracted_on_holdout(
        finalists,
        selection_prepared,
        lam,
        omega=omega,
        cfg=cfg,
        tolerance_fraction=0.0,
    )
    fit_out = evaluate_exposure_subtracted_policy(
        fit_prepared[selected.eta], selected, lam, omega=omega, cfg=cfg
    )
    return _serialize_additive(
        selected, root_seed, rho, split, tables[selected.eta], fit_out, selection_out
    )


def _run_selection_grid(
    etas: tuple[float, ...], cfg: ModelConfig, search: SearchConfig, cfg_json: dict
) -> list[dict]:
    records: list[dict] = []
    for root_seed in cfg_json["root_seeds"]:
        for rho in cfg_json["rho"]:
            records.append(
                _select_cell(int(root_seed), float(rho), etas, cfg, search, cfg_json)
            )
            print(
                f"selected root={int(root_seed)} rho={float(rho):+.1f}",
                flush=True,
            )
    return records


def _interval(values: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    if x.size < 2:
        return mean, float("nan"), float("nan")
    sem = float(x.std(ddof=1) / np.sqrt(x.size))
    half = float(student_t.ppf(0.975, x.size - 1) * sem)
    return mean, mean - half, mean + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "successor" / "g1_additive_formal.json",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg_json = _read_json(config_path)
    output = ROOT / cfg_json["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite nonempty formal directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    cfg = ModelConfig(capacity=float(cfg_json["capacity"]))
    reserve = cfg_json["reserve_grid"]
    search = SearchConfig(
        reserve_points=int(reserve["points"]),
        reserve_quantile_upper=float(reserve["quantile_upper"]),
        top_reserves_per_kappa=int(reserve["top_per_eta"]),
        near_optimal_tolerance=0.0,
    )
    initial_etas = _grid(cfg_json["initial_eta_grid"])
    initial_records = _run_selection_grid(initial_etas, cfg, search, cfg_json)
    initial_upper = float(cfg_json["initial_eta_grid"]["maximum"])
    initial_hits = float(np.mean([
        np.isclose(record["eta"], initial_upper) for record in initial_records
    ]))
    boundary_trigger = float(cfg_json["boundary_rule"]["upper_hit_fraction_trigger"])
    boundary_audit = {
        "initial_grid": cfg_json["initial_eta_grid"],
        "initial_upper_hit_fraction": initial_hits,
        "trigger": boundary_trigger,
        "initial_grid_discarded": bool(initial_hits > boundary_trigger),
    }

    if initial_hits > boundary_trigger:
        final_grid_spec = cfg_json["boundary_rule"]["expanded_eta_grid"]
        final_etas = _grid(final_grid_spec)
        final_records = _run_selection_grid(final_etas, cfg, search, cfg_json)
        final_upper = float(final_grid_spec["maximum"])
        final_hits = float(np.mean([
            np.isclose(record["eta"], final_upper) for record in final_records
        ]))
        boundary_audit.update({
            "expanded_grid": final_grid_spec,
            "expanded_upper_hit_fraction": final_hits,
        })
        if final_hits > boundary_trigger:
            boundary_audit["status"] = "HALT_BEFORE_CONFIRMATION"
            with (output / "boundary_audit.json").open("w", encoding="utf-8") as handle:
                json.dump(boundary_audit, handle, indent=2, sort_keys=True)
            raise SystemExit("expanded eta grid still hits the predeclared boundary trigger")
    else:
        final_grid_spec = cfg_json["initial_eta_grid"]
        final_records = initial_records
        final_hits = initial_hits
    boundary_audit.update({
        "final_grid": final_grid_spec,
        "final_upper_hit_fraction": final_hits,
        "status": "PASS_BEFORE_CONFIRMATION",
    })
    with (output / "boundary_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(boundary_audit, handle, indent=2, sort_keys=True)

    frozen = {
        "config_sha256": _sha256(config_path),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "confirmation_evaluated": False,
        "final_eta_grid": final_grid_spec,
        "policies": final_records,
    }
    frozen_path = output / "selected_policies_pre_confirmation.json"
    with frozen_path.open("w", encoding="utf-8") as handle:
        json.dump(frozen, handle, indent=2, sort_keys=True)

    # Confirmation stage begins only after the frozen policy file is closed.
    frozen_reloaded = _read_json(frozen_path)
    baseline_path = ROOT / cfg_json["frozen_baseline_policy_source"]
    baseline = pd.read_csv(baseline_path)
    outcome_rows: list[dict] = []
    baseline_max_gap = 0.0
    for record in frozen_reloaded["policies"]:
        root_seed = int(record["root_seed"])
        rho = float(record["rho"])
        split = make_market_splits(
            root_seed,
            cfg,
            rho,
            int(cfg_json["fit_markets"]),
            int(cfg_json["selection_markets"]),
            int(cfg_json["confirmation_markets"]),
        )
        if split.confirm_hash != record["confirmation_hash"]:
            raise RuntimeError("confirmation sample hash changed after policy freeze")
        additive = _deserialize_additive(record)
        additive_prepared = prepare_exposure_subtracted_markets(
            split.confirm, cfg, additive.eta, float(cfg_json["lambda"]), float(cfg_json["gamma"])
        )
        additive_out = evaluate_exposure_subtracted_policy(
            additive_prepared,
            additive,
            float(cfg_json["lambda"]),
            omega=float(cfg_json["omega"]),
            cfg=cfg,
        )

        per_cell: dict[str, dict] = {
            "exposure_subtracted": _stats(
                additive_out, float(cfg_json["lambda"]), float(cfg_json["omega"])
            )
        }
        for mechanism in ("RAAP", "rank_allowance"):
            source = _baseline_row(baseline, root_seed, rho, mechanism)
            if str(source["confirm_hash"]) != split.confirm_hash:
                raise RuntimeError("baseline and successor confirmation hashes differ")
            policy = _baseline_policy(source)
            prepared = prepare_markets(
                split.confirm, cfg, policy.kappa, float(cfg_json["gamma"])
            )
            outcomes = evaluate_policy_omega(
                prepared,
                policy,
                float(cfg_json["lambda"]),
                omega=float(cfg_json["omega"]),
                cfg=cfg,
            )
            stats = _stats(outcomes, float(cfg_json["lambda"]), float(cfg_json["omega"]))
            per_cell[mechanism] = stats
            for field, stored in (
                ("J", source["confirmation_J"]),
                ("R", source["confirmation_R"]),
                ("L", source["confirmation_L"]),
                ("O", source["confirmation_O"]),
            ):
                baseline_max_gap = max(baseline_max_gap, abs(stats[field] - float(stored)))

        row = {
            "root_seed": root_seed,
            "rho": rho,
            "eta": additive.eta,
            "theta": additive.theta,
            "reserve": additive.reserve,
            "reserve_quantile": additive.reserve_quantile,
            "k_eps": int(record["k_eps"]),
            "quota_levels": additive.quota_levels,
            "positive_upgrades": additive.positive_upgrades,
            "quota_vector": json.dumps(record["quota"]),
            "confirmation_hash": split.confirm_hash,
        }
        for mechanism, stats in per_cell.items():
            for field, value in stats.items():
                row[f"{mechanism}_{field}"] = value
        row["additive_minus_raap_J"] = (
            per_cell["exposure_subtracted"]["J"] - per_cell["RAAP"]["J"]
        )
        row["raap_minus_additive_J"] = -row["additive_minus_raap_J"]
        row["additive_minus_rank_J"] = (
            per_cell["exposure_subtracted"]["J"] - per_cell["rank_allowance"]["J"]
        )
        row["raap_minus_rank_J"] = (
            per_cell["RAAP"]["J"] - per_cell["rank_allowance"]["J"]
        )
        outcome_rows.append(row)
        print(f"confirmed root={root_seed} rho={rho:+.1f}", flush=True)

    frame = pd.DataFrame(outcome_rows).sort_values(["rho", "root_seed"])
    frame.to_csv(output / "formal_seed_level_results.csv", index=False, float_format="%.17g")
    summaries: list[dict] = []
    band_rows: list[dict] = []
    guard_fraction = float(
        cfg_json["reporting"]["recovery_denominator_guard_fraction_of_abs_rank"]
    )
    for rho, group in frame.groupby("rho", sort=True):
        d = group["additive_minus_raap_J"].to_numpy(dtype=float)
        d_mean, d_low, d_high = _interval(d)
        eta_mean, eta_low, eta_high = _interval(group["eta"].to_numpy(dtype=float))
        additive_gain = float(group["additive_minus_rank_J"].mean())
        raap_gain = float(group["raap_minus_rank_J"].mean())
        rank_scale = abs(float(group["rank_allowance_J"].mean()))
        guard_pass = abs(additive_gain) >= guard_fraction * rank_scale
        recovery = float(raap_gain / additive_gain) if guard_pass else float("nan")
        summaries.append({
            "rho": float(rho),
            "n_complete_runs": int(len(group)),
            "mean_additive_minus_raap_J": d_mean,
            "mc_t_interval_low": d_low,
            "mc_t_interval_high": d_high,
            "mean_additive_minus_rank_J": additive_gain,
            "mean_raap_minus_rank_J": raap_gain,
            "recovery_ratio": recovery,
            "recovery_denominator_guard_pass": bool(guard_pass),
            "mean_eta": eta_mean,
            "eta_mc_t_interval_low": eta_low,
            "eta_mc_t_interval_high": eta_high,
            "eta_upper_boundary_hit_fraction": float(np.mean(np.isclose(
                group["eta"], float(final_grid_spec["maximum"])
            ))),
        })
        raap_scale = abs(float(group["RAAP_J"].mean()))
        for fraction in cfg_json["reporting"]["post_hoc_practical_distance_bands_fraction_of_abs_RAAP"]:
            margin = float(fraction) * raap_scale
            band_rows.append({
                "rho": float(rho),
                "band_fraction_of_abs_RAAP": float(fraction),
                "absolute_margin": margin,
                "interval_entirely_inside_band": bool(
                    d_low >= -margin and d_high <= margin
                ),
                "status": "post_hoc_practical_distance_diagnostic",
            })

    pd.DataFrame(summaries).to_csv(
        output / "formal_summary_by_rho.csv", index=False, float_format="%.17g"
    )
    pd.DataFrame(band_rows).to_csv(
        output / "post_hoc_practical_distance_diagnostics.csv",
        index=False,
        float_format="%.17g",
    )
    max_identity = float(frame.filter(regex="objective_identity_max_residual$").max().max())
    audit = {
        "status": "PASS" if baseline_max_gap <= 1e-10 and max_identity <= 1e-10 else "FAIL",
        "config_sha256": _sha256(config_path),
        "baseline_policy_source_sha256": _sha256(baseline_path),
        "selected_policy_file_sha256": _sha256(frozen_path),
        "selected_policy_file_written_before_confirmation": True,
        "cells": int(len(frame)),
        "baseline_reproduction_max_gap": baseline_max_gap,
        "objective_identity_max_residual": max_identity,
        "final_eta_grid": final_grid_spec,
        "final_eta_upper_hit_fraction": final_hits,
        "practical_distance_status": "post_hoc_not_formal_equivalence",
    }
    with (output / "formal_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, sort_keys=True)
    receipt = {
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": _sha256(config_path),
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "status": audit["status"],
    }
    with (output / "run_receipt.json").open("w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
    print(json.dumps(audit, indent=2, sort_keys=True))
    if audit["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

