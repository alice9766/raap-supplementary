"""Gate 3: common-shock, quota-floor, and admission-tail diagnostics."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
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

from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import sample_markets_common_shock
from ecr_raap.intervals import deterministic_seed
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import (
    OmegaPolicy,
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY, SLAConfig
from ecr_raap.splits import FIT_TAG, HOLDOUT_TAG, market_sample_hash


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell_key(cell: dict) -> tuple:
    return (
        float(cell["rho"]), float(cell["tau"]), str(cell["sla_method"]),
        float(cell["quota_floor"]), float(cell["omega"]),
    )


def _expanded_cells(cfg_json: dict) -> list[dict]:
    merged: dict[tuple, dict] = {}
    for block in cfg_json["design_blocks"]:
        for rho in block["rho"]:
            for tau in block["tau"]:
                for method in block["sla_methods"]:
                    for floor in block["quota_floors"]:
                        for omega in block["omegas"]:
                            cell = {
                                "rho": float(rho), "tau": float(tau),
                                "sla_method": str(method),
                                "quota_floor": float(floor), "omega": float(omega),
                            }
                            key = _cell_key(cell)
                            if key not in merged:
                                merged[key] = {**cell, "blocks": []}
                            merged[key]["blocks"].append(str(block["name"]))
    return [
        {**merged[key], "blocks": sorted(set(merged[key]["blocks"]))}
        for key in sorted(merged)
    ]


def _sla(method: str) -> SLAConfig:
    if method == "point_alpha":
        return MARGIN_ONLY
    if method == "empirical":
        return SLAConfig(
            eps_report=0.05, eps_design=0.04,
            k_method="empirical", ucb_conf=None,
        )
    raise ValueError(f"unknown SLA method: {method}")


def _search(cfg_json: dict) -> SearchConfig:
    raw = cfg_json["search"]
    return SearchConfig(
        kappa_min=float(raw["kappa_min"]),
        kappa_max=float(raw["kappa_max"]),
        kappa_points=int(raw["kappa_points"]),
        reserve_points=int(raw["reserve_points"]),
        reserve_quantile_upper=float(raw["reserve_quantile_upper"]),
        top_reserves_per_kappa=int(raw["top_reserves_per_kappa"]),
        near_optimal_tolerance=float(raw["near_optimal_tolerance"]),
    )


def _sample_selection_pair(
    root_seed: int,
    rho: float,
    tau: float,
    cfg: ModelConfig,
    cfg_json: dict,
):
    fit_seed = deterministic_seed(root_seed, FIT_TAG)
    holdout_seed = deterministic_seed(root_seed, HOLDOUT_TAG)
    fit = sample_markets_common_shock(
        int(cfg_json["fit_markets"]), cfg, rho, tau, fit_seed
    )
    holdout = sample_markets_common_shock(
        int(cfg_json["selection_markets"]), cfg, rho, tau, holdout_seed
    )
    return fit, holdout, fit_seed, holdout_seed


def _confirmation_seed(root_seed: int, rho: float, cfg_json: dict) -> int:
    tag = f"{cfg_json['fresh_confirmation_tag']}|rho={float(rho):.17g}"
    return int(deterministic_seed(root_seed, tag))


def _outcome_stats(out: dict, lam: float, omega: float, capacity: float) -> dict:
    revenue = np.asarray(out["revenue"], dtype=float)
    exposure = np.asarray(out["exposure"], dtype=float)
    objective = np.asarray(out["objective"], dtype=float)
    excess = np.asarray(out["exceedance"], dtype=float)
    indicator = np.asarray(out["exceedance_indicator"], dtype=float)
    load = np.asarray(out["realized_quota"], dtype=float)
    admission = np.asarray(out["admission_count"], dtype=float)
    positive = excess[excess > 0.0]
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "lambda_L": float(lam * exposure.mean()),
        "O": float(excess.mean()),
        "omega_O": float(omega * excess.mean()),
        "exceedance_frequency": float(indicator.mean()),
        "conditional_excess": float(positive.mean()) if positive.size else 0.0,
        "normalized_excess": float(excess.mean() / capacity),
        "mean_load": float(load.mean()),
        "mean_admission": float(admission.mean()),
        "objective_identity_max_residual": float(np.max(np.abs(
            objective - (revenue - lam * exposure - omega * excess)
        ))),
    }


def _serialize_policy(policy: OmegaPolicy) -> dict:
    return {
        "policy_class": str(policy.policy_class),
        "kappa": float(policy.kappa),
        "reserve": float(policy.reserve),
        "reserve_quantile": float(policy.reserve_quantile),
        "quota": np.asarray(policy.quota, dtype=float).tolist(),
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
    }


def _deserialize_policy(record: dict) -> OmegaPolicy:
    return OmegaPolicy(
        policy_class=str(record["policy_class"]),
        kappa=float(record["kappa"]),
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


def _select_raap(
    tables: dict[float, object],
    fit_prepared: dict[float, object],
    holdout_prepared: dict[float, object],
    kappas: tuple[float, ...],
    cfg: ModelConfig,
    lam: float,
    omega: float,
    top_per_kappa: int,
) -> tuple[OmegaPolicy, dict, dict, int]:
    finalists: list[OmegaPolicy] = []
    candidate_count = 0
    max_candidate_levels = 0
    for kappa in kappas:
        candidates = candidates_for_table_omega(
            tables[kappa], kappa, lam, cfg, True, "RAAP", omega=omega
        )
        candidate_count += len(candidates)
        max_candidate_levels = max(
            max_candidate_levels,
            max(int(policy.quota_levels) for policy in candidates),
        )
        top = top_candidates_omega(candidates, top_per_kappa)
        selected, _ = select_on_holdout_omega(
            top, holdout_prepared, lam, omega=omega, cfg=cfg,
            tolerance_fraction=0.0,
        )
        finalists.append(selected)
    policy, holdout_out = select_on_holdout_omega(
        finalists, holdout_prepared, lam, omega=omega, cfg=cfg,
        tolerance_fraction=0.0,
    )
    fit_out = evaluate_policy_omega(
        fit_prepared[policy.kappa], policy, lam, omega=omega, cfg=cfg
    )
    return policy, fit_out, holdout_out, candidate_count


def _select_scenario(task: dict) -> list[dict]:
    cfg_json = task["config"]
    root_seed = int(task["root_seed"])
    rho, tau = float(task["rho"]), float(task["tau"])
    scenario_cells = task["cells"]
    lam, gamma = float(cfg_json["lambda"]), float(cfg_json["gamma"])
    cfg_base = ModelConfig(capacity=float(cfg_json["capacity"]))
    fit, holdout, fit_seed, holdout_seed = _sample_selection_pair(
        root_seed, rho, tau, cfg_base, cfg_json
    )
    search = _search(cfg_json)
    kappas = tuple(float(x) for x in np.linspace(
        search.kappa_min, search.kappa_max, search.kappa_points
    ))
    fit_prepared = {
        kappa: prepare_markets(fit, cfg_base, kappa, gamma) for kappa in kappas
    }
    holdout_prepared = {
        kappa: prepare_markets(holdout, cfg_base, kappa, gamma) for kappa in kappas
    }
    methods = sorted(set(str(cell["sla_method"]) for cell in scenario_cells))
    tables_by_method = {
        method: {
            kappa: estimate_coefficients_omega(
                fit_prepared[kappa], search, sla=_sla(method)
            )
            for kappa in kappas
        }
        for method in methods
    }
    records = []
    for cell in scenario_cells:
        floor, omega = float(cell["quota_floor"]), float(cell["omega"])
        cfg = ModelConfig(
            capacity=float(cfg_json["capacity"]), quota_floor=floor
        )
        policy, fit_out, holdout_out, candidate_count = _select_raap(
            tables_by_method[str(cell["sla_method"])],
            fit_prepared, holdout_prepared, kappas, cfg, lam, omega,
            int(search.top_reserves_per_kappa),
        )
        records.append({
            "root_seed": root_seed,
            "rho": rho,
            "tau": tau,
            "sla_method": str(cell["sla_method"]),
            "quota_floor": floor,
            "omega": omega,
            "blocks": list(cell["blocks"]),
            "fit_seed": int(fit_seed),
            "selection_seed": int(holdout_seed),
            "planned_confirmation_seed": _confirmation_seed(root_seed, rho, cfg_json),
            "fit_hash": market_sample_hash(fit),
            "selection_hash": market_sample_hash(holdout),
            "policy": _serialize_policy(policy),
            "fit_stats": _outcome_stats(fit_out, lam, omega, cfg.capacity),
            "selection_stats": _outcome_stats(
                holdout_out, lam, omega, cfg.capacity
            ),
            "fit_candidate_count": int(candidate_count),
        })
    return records


def _baseline_row(baseline: pd.DataFrame, record: dict) -> pd.Series:
    mask = (
        (baseline["root_seed"] == int(record["root_seed"]))
        & np.isclose(baseline["rho"], float(record["rho"]), atol=1e-12, rtol=0.0)
        & np.isclose(baseline["capacity"], 12.0)
        & np.isclose(baseline["lam"], 6.0)
        & np.isclose(baseline["gamma"], 2.0)
        & np.isclose(baseline["omega"], 1.0)
        & (baseline["mechanism"] == "RAAP")
    )
    rows = baseline.loc[mask]
    if len(rows) != 1:
        raise RuntimeError(f"expected one baseline row; found {len(rows)}")
    return rows.iloc[0]


def _baseline_parity(records: list[dict], baseline: pd.DataFrame) -> dict:
    audited = [
        record for record in records
        if np.isclose(record["tau"], 0.0)
        and record["sla_method"] == "point_alpha"
        and np.isclose(record["quota_floor"], 0.5)
        and np.isclose(record["omega"], 1.0)
    ]
    gaps = defaultdict(float)
    for record in audited:
        source = _baseline_row(baseline, record)
        policy = record["policy"]
        gaps["kappa"] = max(gaps["kappa"], abs(float(policy["kappa"]) - float(source["kappa"])))
        gaps["reserve"] = max(gaps["reserve"], abs(float(policy["reserve"]) - float(source["reserve"])))
        source_quota = np.asarray(json.loads(source["quota_vector"]), dtype=float)
        gaps["quota"] = max(gaps["quota"], float(np.max(np.abs(
            np.asarray(policy["quota"], dtype=float) - source_quota
        ))))
        gaps["fit_J"] = max(gaps["fit_J"], abs(
            float(record["fit_stats"]["J"]) - float(source["fit_J"])
        ))
        gaps["selection_J"] = max(gaps["selection_J"], abs(
            float(record["selection_stats"]["J"]) - float(source["holdout_J"])
        ))
        if record["fit_hash"] != str(source["fit_hash"]):
            gaps["fit_hash_mismatch"] += 1
        if record["selection_hash"] != str(source["holdout_hash"]):
            gaps["selection_hash_mismatch"] += 1
    return {"audited_cells": len(audited), **{k: float(v) for k, v in gaps.items()}}


def _tail_rows(record: dict, policy: OmegaPolicy, out: dict, capacity: float) -> tuple[list[dict], float, float]:
    counts = np.asarray(out["admission_count"], dtype=int)
    excess = np.asarray(out["exceedance"], dtype=float)
    realized = np.asarray(out["realized_quota"], dtype=float)
    prefix = np.concatenate(([0.0], np.cumsum(np.asarray(policy.quota, dtype=float))))
    prefix_excess = np.maximum(prefix - float(capacity), 0.0)
    load_residual = float(np.max(np.abs(realized - prefix[counts])))
    excess_residual = float(np.max(np.abs(excess - prefix_excess[counts])))
    total = float(excess.mean())
    rows = []
    for admitted in range(policy.quota.size + 1):
        mask = counts == admitted
        n = int(mask.sum())
        contribution = float(excess[mask].sum() / excess.size) if n else 0.0
        rows.append({
            "root_seed": int(record["root_seed"]),
            "rho": float(record["rho"]), "tau": float(record["tau"]),
            "sla_method": str(record["sla_method"]),
            "quota_floor": float(record["quota_floor"]),
            "omega": float(record["omega"]),
            "admitted_count": admitted,
            "market_count": n,
            "probability": float(n / excess.size),
            "prefix_quota": float(prefix[admitted]),
            "prefix_excess": float(prefix_excess[admitted]),
            "conditional_excess": float(excess[mask].mean()) if n else 0.0,
            "expected_excess_contribution": contribution,
            "contribution_share": float(contribution / total) if total > 0.0 else 0.0,
        })
    return rows, load_residual, excess_residual


def _interval(values: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    if x.size < 2:
        return mean, float("nan"), float("nan")
    sem = float(x.std(ddof=1) / np.sqrt(x.size))
    half = float(student_t.ppf(0.975, x.size - 1) * sem)
    return mean, mean - half, mean + half


def _aggregate(frame: pd.DataFrame, tail: pd.DataFrame, output: Path) -> None:
    keys = ["rho", "tau", "sla_method", "quota_floor", "omega"]
    metrics = [
        "J", "R", "lambda_L", "O", "omega_O", "exceedance_frequency",
        "conditional_excess", "normalized_excess", "mean_load", "mean_admission",
        "kappa", "quota_sum", "quota_levels", "positive_upgrades",
    ]
    summary_rows = []
    for key, group in frame.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row["n_complete_runs"] = int(len(group))
        for metric in metrics:
            mean, low, high = _interval(group[metric].to_numpy(dtype=float))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_mc_t_interval_low"] = low
            row[f"{metric}_mc_t_interval_high"] = high
        row["max_confirmation_violation_ucb"] = float(
            group["confirmation_violation_ucb"].max()
        )
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        output / "formal_summary_by_cell.csv", index=False, float_format="%.17g"
    )

    floor_rows = []
    floor_frame = frame[frame["blocks"].str.contains("floor_gradient", regex=False)]
    index = ["root_seed", "rho", "tau", "sla_method", "omega"]
    for metric in ("J", "O", "exceedance_frequency", "mean_load", "quota_sum"):
        pivot = floor_frame.pivot_table(index=index, columns="quota_floor", values=metric)
        if 0.5 not in pivot.columns:
            continue
        for floor in (0.0, 0.25):
            if floor not in pivot.columns:
                continue
            diff = (pivot[floor] - pivot[0.5]).rename("difference").reset_index()
            diff["metric"] = metric
            diff["quota_floor"] = floor
            floor_rows.append(diff)
    if floor_rows:
        floor_seed = pd.concat(floor_rows, ignore_index=True)
        floor_seed.to_csv(
            output / "floor_gradient_paired_seed_level.csv", index=False,
            float_format="%.17g",
        )
        rows = []
        for key, group in floor_seed.groupby(
            ["rho", "tau", "sla_method", "omega", "metric", "quota_floor"],
            sort=True,
        ):
            mean, low, high = _interval(group["difference"].to_numpy(dtype=float))
            rows.append({
                "rho": key[0], "tau": key[1], "sla_method": key[2],
                "omega": key[3], "metric": key[4], "quota_floor": key[5],
                "n_complete_runs": len(group), "mean_difference_vs_floor_0p5": mean,
                "mc_t_interval_low": low, "mc_t_interval_high": high,
            })
        pd.DataFrame(rows).to_csv(
            output / "floor_gradient_paired_summary.csv", index=False,
            float_format="%.17g",
        )

    common = frame[
        frame["blocks"].str.contains("omega_response", regex=False)
        & np.isclose(frame["quota_floor"], 0.5)
    ]
    response_rows = []
    response_index = ["root_seed", "rho", "sla_method", "omega"]
    for metric in ("J", "O", "exceedance_frequency", "mean_load", "quota_sum"):
        pivot = common.pivot_table(index=response_index, columns="tau", values=metric)
        if 0.0 not in pivot.columns:
            continue
        for tau in sorted(x for x in pivot.columns if x > 0.0):
            diff = (pivot[tau] - pivot[0.0]).rename("difference").reset_index()
            diff["metric"] = metric
            diff["tau"] = tau
            response_rows.append(diff)
    if response_rows:
        response_seed = pd.concat(response_rows, ignore_index=True)
        response_seed.to_csv(
            output / "common_shock_paired_seed_level.csv", index=False,
            float_format="%.17g",
        )
        rows = []
        for key, group in response_seed.groupby(
            ["rho", "sla_method", "omega", "metric", "tau"], sort=True
        ):
            mean, low, high = _interval(group["difference"].to_numpy(dtype=float))
            rows.append({
                "rho": key[0], "sla_method": key[1], "omega": key[2],
                "metric": key[3], "tau": key[4], "n_complete_runs": len(group),
                "mean_difference_vs_tau0": mean,
                "mc_t_interval_low": low, "mc_t_interval_high": high,
            })
        pd.DataFrame(rows).to_csv(
            output / "common_shock_paired_summary.csv", index=False,
            float_format="%.17g",
        )

    method_rows = []
    method_index = ["root_seed", "rho", "tau", "quota_floor", "omega"]
    for metric in ("J", "O", "exceedance_frequency", "mean_load", "quota_sum"):
        pivot = common.pivot_table(
            index=method_index, columns="sla_method", values=metric
        )
        if not {"point_alpha", "empirical"}.issubset(pivot.columns):
            continue
        diff = (
            pivot["empirical"] - pivot["point_alpha"]
        ).rename("difference").reset_index()
        diff["metric"] = metric
        method_rows.append(diff)
    if method_rows:
        method_seed = pd.concat(method_rows, ignore_index=True)
        method_seed.to_csv(
            output / "sla_method_paired_seed_level.csv", index=False,
            float_format="%.17g",
        )
        rows = []
        for key, group in method_seed.groupby(
            ["rho", "tau", "quota_floor", "omega", "metric"], sort=True
        ):
            mean, low, high = _interval(group["difference"].to_numpy(dtype=float))
            rows.append({
                "rho": key[0], "tau": key[1], "quota_floor": key[2],
                "omega": key[3], "metric": key[4],
                "n_complete_runs": len(group),
                "mean_empirical_minus_point_alpha": mean,
                "mc_t_interval_low": low, "mc_t_interval_high": high,
            })
        pd.DataFrame(rows).to_csv(
            output / "sla_method_paired_summary.csv", index=False,
            float_format="%.17g",
        )

    transitions = []
    for key, group in common.groupby(
        ["root_seed", "rho", "tau", "sla_method", "quota_floor"], sort=True
    ):
        ordered = group.sort_values("omega")
        rows = list(ordered.itertuples(index=False))
        for left, right in zip(rows, rows[1:]):
            same = (
                np.isclose(left.kappa, right.kappa, atol=1e-12, rtol=0.0)
                and np.isclose(left.reserve, right.reserve, atol=1e-12, rtol=0.0)
                and np.allclose(
                    np.asarray(json.loads(left.quota_vector), dtype=float),
                    np.asarray(json.loads(right.quota_vector), dtype=float),
                    atol=1e-12, rtol=0.0,
                )
            )
            transitions.append({
                "root_seed": key[0], "rho": key[1], "tau": key[2],
                "sla_method": key[3], "quota_floor": key[4],
                "omega_left": float(left.omega), "omega_right": float(right.omega),
                "policy_changed": not bool(same),
            })
    if transitions:
        transition_frame = pd.DataFrame(transitions)
        transition_frame.to_csv(
            output / "omega_transition_seed_level.csv", index=False
        )
        transition_frame.groupby(
            ["rho", "tau", "sla_method", "quota_floor", "omega_left", "omega_right"],
            as_index=False,
        ).agg(
            runs=("root_seed", "size"),
            changed_runs=("policy_changed", "sum"),
            changed_share=("policy_changed", "mean"),
        ).to_csv(
            output / "omega_transition_summary.csv", index=False,
            float_format="%.17g",
        )

    if not tail.empty:
        tail_keys = [
            "rho", "tau", "sla_method", "quota_floor", "omega", "admitted_count"
        ]
        tail_summary = tail.groupby(tail_keys, as_index=False).agg(
            runs=("root_seed", "size"),
            probability_mean=("probability", "mean"),
            prefix_quota_mean=("prefix_quota", "mean"),
            prefix_excess_mean=("prefix_excess", "mean"),
            conditional_excess_mean=("conditional_excess", "mean"),
            expected_excess_contribution_mean=("expected_excess_contribution", "mean"),
        )
        total = tail_summary.groupby(
            ["rho", "tau", "sla_method", "quota_floor", "omega"]
        )["expected_excess_contribution_mean"].transform("sum")
        tail_summary["aggregate_contribution_share"] = np.where(
            total > 0.0,
            tail_summary["expected_excess_contribution_mean"] / total,
            0.0,
        )
        tail_summary.to_csv(
            output / "tail_decomposition_summary.csv", index=False,
            float_format="%.17g",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs" / "successor" / "g3_capacity_robustness_formal.json",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg_json = _read_json(config_path)
    output = ROOT / cfg_json["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite nonempty formal directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    cells = _expanded_cells(cfg_json)
    scenario_cells: dict[tuple[float, float], list[dict]] = defaultdict(list)
    for cell in cells:
        scenario_cells[(cell["rho"], cell["tau"])].append(cell)
    tasks = [
        {
            "config": cfg_json, "root_seed": int(root_seed),
            "rho": rho, "tau": tau, "cells": group,
        }
        for root_seed in cfg_json["root_seeds"]
        for (rho, tau), group in sorted(scenario_cells.items())
    ]
    selected_records: list[dict] = []
    with ProcessPoolExecutor(max_workers=int(cfg_json["workers"])) as pool:
        futures = {pool.submit(_select_scenario, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            records = future.result()
            selected_records.extend(records)
            print(
                f"selected root={task['root_seed']} rho={task['rho']:+.1f} "
                f"tau={task['tau']:.1f} policies={len(records)}", flush=True,
            )
    selected_records.sort(key=lambda x: (
        x["rho"], x["tau"], x["root_seed"], x["sla_method"],
        x["quota_floor"], x["omega"],
    ))

    baseline_path = ROOT / cfg_json["baseline_policy_source"]
    enforce_parity = bool(cfg_json.get("enforce_baseline_tau0_parity", True))
    parity = (
        _baseline_parity(selected_records, pd.read_csv(baseline_path))
        if enforce_parity else {"skipped": True, "reason": "pilot sample/search differ"}
    )
    if enforce_parity:
        preconfirm_parity_max = max(
            float(parity.get(name, 0.0))
            for name in ("kappa", "reserve", "quota", "fit_J", "selection_J")
        )
        preconfirm_mismatch = int(
            parity.get("fit_hash_mismatch", 0.0)
            + parity.get("selection_hash_mismatch", 0.0)
        )
        if preconfirm_parity_max > 1e-9 or preconfirm_mismatch:
            with (output / "baseline_parity_failure_pre_confirmation.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(parity, handle, indent=2, sort_keys=True)
            raise SystemExit("tau=0 baseline parity failed before confirmation")
    frozen = {
        "schema": cfg_json["schema"],
        "config_sha256": _sha256(config_path),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "confirmation_evaluated": False,
        "fresh_confirmation_tag": cfg_json["fresh_confirmation_tag"],
        "expanded_cells": cells,
        "baseline_tau0_parity": parity,
        "policies": selected_records,
    }
    frozen_path = output / "selected_policies_pre_confirmation.json"
    with frozen_path.open("w", encoding="utf-8") as handle:
        json.dump(frozen, handle, indent=2, sort_keys=True)

    lam, gamma = float(cfg_json["lambda"]), float(cfg_json["gamma"])
    records_by_scenario: dict[tuple, list[dict]] = defaultdict(list)
    for record in _read_json(frozen_path)["policies"]:
        records_by_scenario[(
            int(record["root_seed"]), float(record["rho"]), float(record["tau"])
        )].append(record)

    result_rows: list[dict] = []
    tail_rows: list[dict] = []
    max_identity = 0.0
    max_tail_load_residual = 0.0
    max_tail_excess_residual = 0.0
    for (root_seed, rho, tau), records in sorted(records_by_scenario.items()):
        cfg_base = ModelConfig(capacity=float(cfg_json["capacity"]))
        confirmation_seed = _confirmation_seed(root_seed, rho, cfg_json)
        confirm = sample_markets_common_shock(
            int(cfg_json["confirmation_markets"]), cfg_base, rho, tau,
            confirmation_seed,
        )
        confirmation_hash = market_sample_hash(confirm)
        kappas = sorted(set(float(record["policy"]["kappa"]) for record in records))
        prepared = {
            kappa: prepare_markets(confirm, cfg_base, kappa, gamma) for kappa in kappas
        }
        for record in records:
            if int(record["planned_confirmation_seed"]) != confirmation_seed:
                raise RuntimeError("planned confirmation seed changed after freeze")
            policy = _deserialize_policy(record["policy"])
            cfg = ModelConfig(
                capacity=float(cfg_json["capacity"]),
                quota_floor=float(record["quota_floor"]),
            )
            out = evaluate_policy_omega(
                prepared[policy.kappa], policy, lam,
                omega=float(record["omega"]), cfg=cfg,
            )
            stats = _outcome_stats(out, lam, float(record["omega"]), cfg.capacity)
            max_identity = max(max_identity, stats["objective_identity_max_residual"])
            indicator = np.asarray(out["exceedance_indicator"], dtype=int)
            row = {
                "root_seed": root_seed, "rho": rho, "tau": tau,
                "sla_method": record["sla_method"],
                "quota_floor": float(record["quota_floor"]),
                "omega": float(record["omega"]),
                "blocks": "|".join(record["blocks"]),
                "confirmation_seed": confirmation_seed,
                "confirmation_hash": confirmation_hash,
                "policy_hash": hashlib.sha256(json.dumps(
                    record["policy"], sort_keys=True
                ).encode("utf-8")).hexdigest(),
                "kappa": float(policy.kappa), "reserve": float(policy.reserve),
                "reserve_quantile": float(policy.reserve_quantile),
                "quota_vector": json.dumps(np.asarray(policy.quota).tolist()),
                "quota_sum": float(np.asarray(policy.quota).sum()),
                "quota_levels": int(policy.quota_levels),
                "positive_upgrades": int(policy.positive_upgrades),
                "no_trade": bool(policy.no_trade),
                "fit_candidate_count": int(record["fit_candidate_count"]),
                "design_exceedance_frequency": float(
                    record["fit_stats"]["exceedance_frequency"]
                ),
                "selection_exceedance_frequency": float(
                    record["selection_stats"]["exceedance_frequency"]
                ),
                "confirmation_violation_ucb": clopper_pearson_upper(
                    int(indicator.sum()), int(indicator.size)
                ),
                **stats,
            }
            result_rows.append(row)
            if "omega_response" in record["blocks"]:
                tails, load_residual, excess_residual = _tail_rows(
                    record, policy, out, cfg.capacity
                )
                tail_rows.extend(tails)
                max_tail_load_residual = max(max_tail_load_residual, load_residual)
                max_tail_excess_residual = max(max_tail_excess_residual, excess_residual)
        print(
            f"confirmed root={root_seed} rho={rho:+.1f} tau={tau:.1f} "
            f"policies={len(records)}", flush=True,
        )

    frame = pd.DataFrame(result_rows).sort_values([
        "rho", "tau", "root_seed", "sla_method", "quota_floor", "omega"
    ])
    frame.to_csv(
        output / "formal_seed_level_results.csv", index=False, float_format="%.17g"
    )
    tail_frame = pd.DataFrame(tail_rows)
    tail_frame.to_csv(
        output / "tail_decomposition_seed_level.csv", index=False,
        float_format="%.17g",
    )
    _aggregate(frame, tail_frame, output)

    parity_max = max(
        float(parity.get(name, 0.0))
        for name in ("kappa", "reserve", "quota", "fit_J", "selection_J")
    ) if enforce_parity else 0.0
    mismatch = int(parity.get("fit_hash_mismatch", 0.0) + parity.get(
        "selection_hash_mismatch", 0.0
    )) if enforce_parity else 0
    expected_rows = len(cfg_json["root_seeds"]) * len(cells)
    audit = {
        "status": "PASS" if (
            len(frame) == expected_rows and max_identity <= 1e-10
            and max_tail_load_residual <= 1e-10
            and max_tail_excess_residual <= 1e-10
            and parity_max <= 1e-9 and mismatch == 0
        ) else "FAIL",
        "cells_per_root": len(cells),
        "root_seeds": len(cfg_json["root_seeds"]),
        "expected_policy_rows": expected_rows,
        "actual_policy_rows": len(frame),
        "selected_policy_file_written_before_confirmation": True,
        "fresh_confirmation_mode": True,
        "config_sha256": _sha256(config_path),
        "selected_policy_file_sha256": _sha256(frozen_path),
        "baseline_policy_source_sha256": _sha256(baseline_path),
        "tau0_baseline_parity": parity,
        "tau0_baseline_parity_enforced": enforce_parity,
        "objective_identity_max_residual": max_identity,
        "tail_load_identity_max_residual": max_tail_load_residual,
        "tail_excess_identity_max_residual": max_tail_excess_residual,
        "rho_interpretation": "latent Gaussian copula dependence",
        "common_shock_interpretation": "cross-buyer latent valuation correlation tau with invariant latent margins and within-buyer rho",
    }
    with (output / "formal_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, sort_keys=True)
    receipt = {
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
        "config_sha256": _sha256(config_path), "status": audit["status"],
    }
    with (output / "run_receipt.json").open("w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
    print(json.dumps(audit, indent=2, sort_keys=True))
    if audit["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
