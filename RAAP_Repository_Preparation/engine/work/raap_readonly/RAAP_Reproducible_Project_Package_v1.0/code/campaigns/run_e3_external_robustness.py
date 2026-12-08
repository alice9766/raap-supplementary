"""Run the locked S4-P1 E3 focused external-robustness experiment.

The runner selects 1,200 policies from fit and selection samples, freezes every
policy, closes a confirmation-readiness manifest, and only then evaluates the
economic-confirmation samples.  It also performs the separately frozen
capacity reanalysis and closes the deferred E1 chance-minus-hard comparison.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.baseline_fixed_plan import FixedPlanPolicy
from ecr_raap.baselines_omega import (
    evaluate_fixed_plan_omega,
    fit_fixed_plan_candidates_omega_grid,
    select_fixed_plan_on_holdout_omega,
)
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.e3_external import (
    posted_buyer_metrics,
    ranked_buyer_metrics,
    student_t_interval,
)
from ecr_raap.environment import MarketSamples, sample_markets
from ecr_raap.intervals import deterministic_seed, stable_object_hash
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import (
    OmegaPolicy,
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import market_sample_hash


DEFAULT_RUN_DIR = ROOT / "experiments" / "e3_external_robustness" / "run_20260909_01"
POLICY_CLASSES = ("RAAP", "rank_allowance", "reputation_uniform", "posted_price")
PRIMARY_COMPARISONS = (
    ("score_conditioning", "RAAP", "rank_allowance"),
    ("allowance_differentiation", "RAAP", "reputation_uniform"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _namespace(cell: dict) -> str:
    if bool(cell["reference_cell"]):
        return (
            "s4_reference_e1_e3|n=16|C=12|sigma=0.85|"
            f"rho={float(cell['rho']):+.1f}"
        )
    return (
        "s4_e3_external|"
        f"n={int(cell['n_buyers'])}|C={float(cell['capacity']):g}|"
        f"mu={float(cell['value_mu']):.15f}|"
        f"sigma={float(cell['value_sigma']):.2f}|"
        f"rho={float(cell['rho']):+.1f}"
    )


def _split_seed(root_seed: int, cell: dict, split: str) -> int:
    return int(deterministic_seed(root_seed, _namespace(cell), f"split={split}"))


def _model_config(config: dict, cell: dict) -> ModelConfig:
    model = dict(config["model_common"])
    model.update({
        "n_buyers": int(cell["n_buyers"]),
        "capacity": float(cell["capacity"]),
        "value_mu": float(cell["value_mu"]),
        "value_sigma": float(cell["value_sigma"]),
    })
    return ModelConfig(**model)


def _search_config(config: dict) -> SearchConfig:
    return SearchConfig(**config["search"])


def _validate_activation(run_dir: Path, output: Path) -> dict:
    if not output.exists():
        raise RuntimeError("pre-created E3 results directory is missing")
    if any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite nonempty directory: {output}")
    activation = _read_json(run_dir / "LOCK_ACTIVATION.json")
    if activation.get("status") != "LOCKED_FOR_EXECUTION":
        raise RuntimeError("E3 lock is not activated")
    for name, expected in activation["control_file_hashes"].items():
        if _sha256(run_dir / name) != expected:
            raise RuntimeError(f"control file changed after activation: {name}")
    sources = pd.read_csv(run_dir / "SOURCE_FILE_HASHES.csv")
    if not bool((sources["lock_state"] == "LOCKED").all()):
        raise RuntimeError("not all E3 source files are locked")
    for row in sources.itertuples(index=False):
        if _sha256(ROOT / str(row.path)) != str(row.sha256):
            raise RuntimeError(f"source file changed after activation: {row.path}")
    return activation


def _validate_seed_plan(config: dict, seed_plan: pd.DataFrame) -> list[dict]:
    if len(seed_plan) != 300:
        raise RuntimeError(f"expected 300 E3 seed rows; found {len(seed_plan)}")
    if seed_plan[["cell_id", "root_seed"]].duplicated().any():
        raise RuntimeError("duplicate E3 cell-root seed rows")
    cells = {str(cell["cell_id"]): cell for cell in config["cells"]}
    roots = {int(seed) for seed in config["root_seeds"]}
    rows: list[dict] = []
    for row in seed_plan.to_dict("records"):
        cell_id = str(row["cell_id"])
        root_seed = int(row["root_seed"])
        if cell_id not in cells or root_seed not in roots:
            raise RuntimeError("seed plan contains an undeclared E3 cell or root")
        cell = cells[cell_id]
        for field in ("n_buyers", "capacity", "rho", "value_mu", "value_sigma"):
            if not np.isclose(float(row[field]), float(cell[field]), atol=1e-14, rtol=0.0):
                raise RuntimeError(f"seed-plan cell mismatch: {cell_id}, {field}")
        if str(row["namespace"]) != _namespace(cell):
            raise RuntimeError("E3 seed namespace mismatch")
        expected = {
            "fit_seed": _split_seed(root_seed, cell, "fit"),
            "selection_seed": _split_seed(root_seed, cell, "selection"),
            "confirmation_seed": _split_seed(root_seed, cell, "economic_confirmation"),
        }
        for field, value in expected.items():
            if int(row[field]) != value:
                raise RuntimeError(f"E3 seed derivation mismatch: {cell_id}, {field}")
        row["cell"] = cell
        rows.append(row)
    if len(rows) != len(cells) * len(roots):
        raise RuntimeError("E3 seed plan does not cover the frozen design")
    return rows


def _rank_policy_record(policy: OmegaPolicy) -> dict:
    return {
        "policy_kind": "ranked",
        "policy_class": str(policy.policy_class),
        "kappa": float(policy.kappa),
        "reserve": float(policy.reserve),
        "reserve_quantile": float(policy.reserve_quantile),
        "quota": np.asarray(policy.quota, dtype=float).tolist(),
        "quota_sum": float(np.sum(policy.quota)),
        "quota_levels": int(policy.quota_levels),
        "positive_upgrades": int(policy.positive_upgrades),
        "no_trade": bool(policy.no_trade),
        "fit_objective": float(policy.fit_objective),
        "fit_revenue": float(policy.fit_revenue),
        "fit_exposure": float(policy.fit_exposure),
        "fit_capacity": float(policy.fit_capacity),
        "fit_exceedance": float(policy.fit_exceedance),
        "fit_exceedance_probability": float(policy.fit_exceedance_probability),
        "omega": float(policy.omega),
        "capacity_limit": float(policy.capacity_limit),
        "posted_price": None,
        "posted_price_quantile": None,
    }


def _posted_policy_record(policy: FixedPlanPolicy, omega: float, capacity: float) -> dict:
    return {
        "policy_kind": "posted",
        "policy_class": "posted_price",
        "kappa": None,
        "reserve": None,
        "reserve_quantile": None,
        "quota": [float(policy.quota)],
        "quota_sum": float(policy.quota),
        "quota_levels": 1,
        "positive_upgrades": int(policy.quota > 0.5 + 1e-9),
        "no_trade": bool(policy.no_trade),
        "fit_objective": float(policy.fit_objective),
        "fit_revenue": float(policy.fit_revenue),
        "fit_exposure": float(policy.fit_exposure),
        "fit_capacity": float("nan"),
        "fit_exceedance": float("nan"),
        "fit_exceedance_probability": float("nan"),
        "omega": float(omega),
        "capacity_limit": float(capacity),
        "posted_price": float(policy.price),
        "posted_price_quantile": float(policy.price_quantile),
        "posted_k_epsilon": int(policy.k_eps_fit),
    }


def _deserialize_ranked(record: dict) -> OmegaPolicy:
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


def _deserialize_posted(record: dict) -> FixedPlanPolicy:
    return FixedPlanPolicy(
        price=float(record["posted_price"]),
        quota=float(record["quota"][0]),
        k_eps_fit=int(record["posted_k_epsilon"]),
        fit_objective=float(record["fit_objective"]),
        fit_revenue=float(record["fit_revenue"]),
        fit_exposure=float(record["fit_exposure"]),
        price_quantile=float(record["posted_price_quantile"]),
        no_trade=bool(record["no_trade"]),
    )


def _basic_stats(outcomes: dict, liability_price: float, omega: float) -> dict[str, float]:
    revenue = np.asarray(outcomes["revenue"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    objective = np.asarray(outcomes["objective"], dtype=float)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    load = np.asarray(outcomes["realized_quota"], dtype=float)
    admission = np.asarray(outcomes["admission_count"], dtype=float)
    residual = objective - (revenue - liability_price * exposure - omega * excess)
    positive = excess[excess > 0.0]
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "O_C": float(excess.mean()),
        "exceedance_frequency": float(np.mean(excess > 0.0)),
        "conditional_excess": float(positive.mean()) if positive.size else 0.0,
        "mean_admission_count": float(admission.mean()),
        "mean_total_commitment": float(load.mean()),
        "mean_allowance_per_admitted_buyer": (
            float(load.sum() / admission.sum()) if float(admission.sum()) > 0.0 else 0.0
        ),
        "max_total_commitment": float(load.max(initial=0.0)),
        "max_excess": float(excess.max(initial=0.0)),
        "objective_identity_max_residual": float(np.max(np.abs(residual))),
    }


def _select_cell_root(task: dict) -> list[dict]:
    config = task["config"]
    plan = task["plan"]
    cell = plan["cell"]
    cfg = _model_config(config, cell)
    search = _search_config(config)
    liability_price = float(config["lambda"])
    omega = float(config["omega"])
    gamma = float(config["gamma"])
    rho = float(cell["rho"])
    fit = sample_markets(int(config["fit_markets"]), cfg, rho, int(plan["fit_seed"]))
    selection = sample_markets(
        int(config["selection_markets"]), cfg, rho, int(plan["selection_seed"])
    )
    fit_hash = market_sample_hash(fit)
    selection_hash = market_sample_hash(selection)
    if fit_hash == selection_hash:
        raise RuntimeError("fit and selection hashes collide")

    kappas = tuple(float(value) for value in np.linspace(
        search.kappa_min, search.kappa_max, search.kappa_points
    ))
    fit_prepared = {k: prepare_markets(fit, cfg, k, gamma) for k in kappas}
    selection_prepared = {
        k: prepare_markets(selection, cfg, k, gamma) for k in kappas
    }
    tables = {
        k: estimate_coefficients_omega(fit_prepared[k], search, sla=MARGIN_ONLY)
        for k in kappas
    }

    raap_finalists: list[OmegaPolicy] = []
    uniform_finalists: list[OmegaPolicy] = []
    counts = {"RAAP": 0, "rank_allowance": 0, "reputation_uniform": 0}
    rank_policy: OmegaPolicy | None = None
    rank_selection: dict | None = None
    for kappa in kappas:
        raap_candidates = candidates_for_table_omega(
            tables[kappa], kappa, liability_price, cfg, True, "RAAP", omega=omega
        )
        counts["RAAP"] += len(raap_candidates)
        raap_k, _ = select_on_holdout_omega(
            top_candidates_omega(raap_candidates, search.top_reserves_per_kappa),
            selection_prepared,
            liability_price,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=search.near_optimal_tolerance,
        )
        raap_finalists.append(raap_k)

        uniform_candidates = candidates_for_table_omega(
            tables[kappa], kappa, liability_price, cfg, False,
            "reputation_uniform", omega=omega
        )
        counts["reputation_uniform"] += len(uniform_candidates)
        uniform_k, _ = select_on_holdout_omega(
            top_candidates_omega(uniform_candidates, search.top_reserves_per_kappa),
            selection_prepared,
            liability_price,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=search.near_optimal_tolerance,
        )
        uniform_finalists.append(uniform_k)

        if kappa == 0.0:
            rank_candidates = candidates_for_table_omega(
                tables[kappa], kappa, liability_price, cfg, True,
                "rank_allowance", omega=omega
            )
            counts["rank_allowance"] = len(rank_candidates)
            rank_policy, rank_selection = select_on_holdout_omega(
                top_candidates_omega(rank_candidates, search.top_reserves_per_kappa),
                selection_prepared,
                liability_price,
                omega=omega,
                cfg=cfg,
                tolerance_fraction=search.near_optimal_tolerance,
            )

    raap, raap_selection = select_on_holdout_omega(
        raap_finalists, selection_prepared, liability_price, omega=omega, cfg=cfg,
        tolerance_fraction=search.near_optimal_tolerance
    )
    uniform, uniform_selection = select_on_holdout_omega(
        uniform_finalists, selection_prepared, liability_price, omega=omega, cfg=cfg,
        tolerance_fraction=search.near_optimal_tolerance
    )
    if rank_policy is None or rank_selection is None:
        raise RuntimeError("rank-allowance policy was not selected")

    posted_candidates, _, _ = fit_fixed_plan_candidates_omega_grid(
        fit, cfg, gamma, liability_price, MARGIN_ONLY, (omega,)
    )
    posted, posted_selection = select_fixed_plan_on_holdout_omega(
        posted_candidates[omega], selection, cfg, gamma, liability_price, omega
    )
    counts["posted_price"] = len(posted_candidates[omega])

    policies: list[tuple[object, dict, dict]] = [
        (raap, raap_selection, _rank_policy_record(raap)),
        (rank_policy, rank_selection, _rank_policy_record(rank_policy)),
        (uniform, uniform_selection, _rank_policy_record(uniform)),
        (posted, posted_selection, _posted_policy_record(posted, omega, cfg.capacity)),
    ]
    records: list[dict] = []
    for policy, selection_outcomes, policy_data in policies:
        if policy_data["policy_kind"] == "ranked":
            fit_outcomes = evaluate_policy_omega(
                fit_prepared[float(policy_data["kappa"])], policy,
                liability_price, omega=omega, cfg=cfg
            )
        else:
            fit_outcomes = evaluate_fixed_plan_omega(
                fit, cfg, gamma, policy, liability_price, omega
            )
        fit_stats = _basic_stats(fit_outcomes, liability_price, omega)
        selection_stats = _basic_stats(selection_outcomes, liability_price, omega)
        policy_hash = stable_object_hash(policy_data)
        records.append({
            "protocol_id": str(config["protocol_id"]),
            "cell_id": str(cell["cell_id"]),
            "root_seed": int(plan["root_seed"]),
            "n_buyers": int(cell["n_buyers"]),
            "capacity": float(cell["capacity"]),
            "rho": rho,
            "value_mu": float(cell["value_mu"]),
            "value_sigma": float(cell["value_sigma"]),
            "reference_cell": bool(cell["reference_cell"]),
            "scale_block": bool(cell["scale_block"]),
            "dispersion_block": bool(cell["dispersion_block"]),
            **policy_data,
            "policy_hash": policy_hash,
            "fit_seed": int(plan["fit_seed"]),
            "selection_seed": int(plan["selection_seed"]),
            "confirmation_seed": int(plan["confirmation_seed"]),
            "fit_hash": fit_hash,
            "selection_hash": selection_hash,
            "fit_J": float(fit_stats["J"]),
            "selection_J": float(selection_stats["J"]),
            "fit_objective_identity_max_residual": float(
                fit_stats["objective_identity_max_residual"]
            ),
            "selection_objective_identity_max_residual": float(
                selection_stats["objective_identity_max_residual"]
            ),
            "candidate_count": int(counts[policy_data["policy_class"]]),
        })
    return records


def _confirmation_cell_root(task: dict) -> list[dict]:
    config = task["config"]
    records = task["policies"]
    cell = task["cell"]
    cfg = _model_config(config, cell)
    liability_price = float(config["lambda"])
    omega = float(config["omega"])
    gamma = float(config["gamma"])
    sample = sample_markets(
        int(config["confirmation_markets"]), cfg, float(cell["rho"]),
        int(records[0]["confirmation_seed"])
    )
    actual_hash = market_sample_hash(sample)
    if actual_hash != str(task["confirmation_hash"]):
        raise RuntimeError("E3 confirmation hash changed after readiness freeze")
    rows: list[dict] = []
    for record in records:
        if record["policy_kind"] == "ranked":
            policy = _deserialize_ranked(record)
            outcomes = evaluate_policy_omega(
                prepare_markets(sample, cfg, policy.kappa, gamma), policy,
                liability_price, omega=omega, cfg=cfg
            )
            buyer = ranked_buyer_metrics(
                sample, cfg, gamma, policy, outcomes, liability_price, omega
            )
            kappa = float(policy.kappa)
            reserve = float(policy.reserve)
            reserve_quantile = float(policy.reserve_quantile)
            posted_price = float("nan")
            posted_price_quantile = float("nan")
        else:
            policy = _deserialize_posted(record)
            outcomes = evaluate_fixed_plan_omega(
                sample, cfg, gamma, policy, liability_price, omega
            )
            buyer = posted_buyer_metrics(
                sample, policy, outcomes, liability_price, omega
            )
            kappa = float("nan")
            reserve = float("nan")
            reserve_quantile = float("nan")
            posted_price = float(policy.price)
            posted_price_quantile = float(policy.price_quantile)
        stats = _basic_stats(outcomes, liability_price, omega)
        rows.append({
            "protocol_id": record["protocol_id"],
            "cell_id": record["cell_id"],
            "root_seed": int(record["root_seed"]),
            "n_buyers": int(record["n_buyers"]),
            "capacity": float(record["capacity"]),
            "capacity_per_buyer": float(record["capacity"]) / int(record["n_buyers"]),
            "rho": float(record["rho"]),
            "value_mu": float(record["value_mu"]),
            "value_sigma": float(record["value_sigma"]),
            "reference_cell": bool(record["reference_cell"]),
            "scale_block": bool(record["scale_block"]),
            "dispersion_block": bool(record["dispersion_block"]),
            "policy_class": str(record["policy_class"]),
            "policy_kind": str(record["policy_kind"]),
            "policy_hash": str(record["policy_hash"]),
            "fit_seed": int(record["fit_seed"]),
            "selection_seed": int(record["selection_seed"]),
            "confirmation_seed": int(record["confirmation_seed"]),
            "fit_hash": str(record["fit_hash"]),
            "selection_hash": str(record["selection_hash"]),
            "confirmation_hash": actual_hash,
            "kappa": kappa,
            "reserve": reserve,
            "reserve_quantile": reserve_quantile,
            "posted_price": posted_price,
            "posted_price_quantile": posted_price_quantile,
            "quota_vector": json.dumps(record["quota"], separators=(",", ":")),
            "quota_sum": float(record["quota_sum"]),
            "quota_levels": int(record["quota_levels"]),
            "positive_upgrades": int(record["positive_upgrades"]),
            "no_trade": bool(record["no_trade"]),
            "candidate_count": int(record["candidate_count"]),
            "fit_J": float(record["fit_J"]),
            "selection_J": float(record["selection_J"]),
            "confirmation_J": float(stats["J"]),
            "confirmation_R": float(stats["R"]),
            "confirmation_L": float(stats["L"]),
            "confirmation_lambda_L": float(liability_price * stats["L"]),
            "confirmation_O_C": float(stats["O_C"]),
            "confirmation_omega_O_C": float(omega * stats["O_C"]),
            "confirmation_U": float(buyer["U"]),
            "confirmation_G": float(buyer["G"]),
            "confirmation_T": float(buyer["T"]),
            "confirmation_exceedance_frequency": float(stats["exceedance_frequency"]),
            "confirmation_conditional_excess": float(stats["conditional_excess"]),
            "confirmation_mean_admission_count": float(stats["mean_admission_count"]),
            "confirmation_mean_total_commitment": float(stats["mean_total_commitment"]),
            "confirmation_mean_allowance_per_admitted_buyer": float(
                stats["mean_allowance_per_admitted_buyer"]
            ),
            "confirmation_max_total_commitment": float(stats["max_total_commitment"]),
            "confirmation_max_excess": float(stats["max_excess"]),
            "minimum_buyer_surplus": float(buyer["minimum_buyer_surplus"]),
            "payment_identity_max_residual": float(buyer["payment_identity_max_residual"]),
            "objective_identity_max_residual": float(stats["objective_identity_max_residual"]),
            "transfer_identity_max_residual": float(buyer["transfer_identity_max_residual"]),
        })
    return rows


def _policy_cell_summary(results: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "confirmation_J", "confirmation_R", "confirmation_L",
        "confirmation_lambda_L", "confirmation_O_C", "confirmation_omega_O_C",
        "confirmation_U", "confirmation_G", "confirmation_T",
        "confirmation_exceedance_frequency", "confirmation_mean_admission_count",
        "confirmation_mean_total_commitment",
        "confirmation_mean_allowance_per_admitted_buyer",
    ]
    keys = [
        "cell_id", "n_buyers", "capacity", "rho", "value_mu", "value_sigma",
        "reference_cell", "scale_block", "dispersion_block", "policy_class",
    ]
    rows: list[dict] = []
    for key, group in results.groupby(keys, sort=True, dropna=False):
        row = dict(zip(keys, key))
        row["runs"] = int(len(group))
        for metric in metrics:
            mean, se, low, high = student_t_interval(group[metric].to_numpy(float))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_se"] = se
            row[f"{metric}_pointwise_low"] = low
            row[f"{metric}_pointwise_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def _comparison_seed_rows(results: pd.DataFrame) -> pd.DataFrame:
    index = [
        "cell_id", "root_seed", "n_buyers", "capacity", "rho", "value_mu",
        "value_sigma", "reference_cell", "scale_block", "dispersion_block",
    ]
    pivot = results.pivot(index=index, columns="policy_class", values="confirmation_J").reset_index()
    rows: list[dict] = []
    for record in pivot.to_dict("records"):
        for name, left, right in PRIMARY_COMPARISONS:
            baseline = float(record[right])
            difference = float(record[left]) - baseline
            rows.append({
                **{field: record[field] for field in index},
                "comparison": name,
                "left_policy": left,
                "right_policy": right,
                "left_J": float(record[left]),
                "right_J": baseline,
                "delta_J": difference,
                "delta_percent": (
                    100.0 * difference / abs(baseline)
                    if abs(baseline) >= 1e-12 else float("nan")
                ),
            })
    return pd.DataFrame(rows)


def _primary_summary(seed_rows: pd.DataFrame, family_size: int) -> pd.DataFrame:
    keys = [
        "cell_id", "n_buyers", "capacity", "rho", "value_mu", "value_sigma",
        "reference_cell", "scale_block", "dispersion_block", "comparison",
        "left_policy", "right_policy",
    ]
    rows: list[dict] = []
    for key, group in seed_rows.groupby(keys, sort=True, dropna=False):
        delta = group["delta_J"].to_numpy(float)
        mean, se, low, high = student_t_interval(delta, family_size=family_size)
        percent = group["delta_percent"].to_numpy(float)
        pmean, pse, plow, phigh = student_t_interval(percent, family_size=family_size)
        row = dict(zip(keys, key))
        row.update({
            "runs": int(len(group)),
            "family_size": int(family_size),
            "familywise_confidence": 0.95,
            "left_J_mean": float(group["left_J"].mean()),
            "right_J_mean": float(group["right_J"].mean()),
            "delta_J_mean": mean,
            "delta_J_se": se,
            "delta_J_simultaneous_low": low,
            "delta_J_simultaneous_high": high,
            "delta_percent_mean_of_root_ratios": pmean,
            "delta_percent_se": pse,
            "delta_percent_simultaneous_low": plow,
            "delta_percent_simultaneous_high": phigh,
            "positive_roots": int(np.sum(delta > 0.0)),
            "negative_roots": int(np.sum(delta < 0.0)),
            "simultaneous_interval_excludes_zero": bool(low > 0.0 or high < 0.0),
            "direction": "positive" if mean > 0 else ("negative" if mean < 0 else "zero"),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def _secondary_posted_summary(results: pd.DataFrame) -> pd.DataFrame:
    index = ["cell_id", "root_seed", "n_buyers", "capacity", "rho", "value_mu", "value_sigma"]
    pivot = results.pivot(index=index, columns="policy_class", values="confirmation_J").reset_index()
    pivot["delta_J"] = pivot["RAAP"] - pivot["posted_price"]
    rows: list[dict] = []
    for key, group in pivot.groupby([field for field in index if field != "root_seed"], sort=True):
        key_fields = [field for field in index if field != "root_seed"]
        mean, se, low, high = student_t_interval(group["delta_J"].to_numpy(float))
        rows.append({
            **dict(zip(key_fields, key)),
            "comparison": "RAAP_minus_posted_price",
            "runs": int(len(group)),
            "RAAP_J_mean": float(group["RAAP"].mean()),
            "posted_price_J_mean": float(group["posted_price"].mean()),
            "delta_J_mean": mean,
            "delta_J_se": se,
            "delta_J_pointwise_low": low,
            "delta_J_pointwise_high": high,
            "inference_scope": "secondary_pointwise",
        })
    return pd.DataFrame(rows)


def _capacity_reanalysis(config: dict) -> pd.DataFrame:
    source = ROOT / str(config["capacity_reanalysis"]["source_file"])
    frame = pd.read_csv(source)
    capacities = {float(x) for x in config["capacity_reanalysis"]["capacities"]}
    rhos = {float(x) for x in config["capacity_reanalysis"]["rhos"]}
    subset = frame[
        np.isclose(frame["omega"], float(config["omega"]))
        & np.isclose(frame["lam"], float(config["lambda"]))
        & frame["capacity"].isin(capacities)
        & frame["rho"].isin(rhos)
    ].copy()
    expected = 4 * 3 * 10 * 4
    if len(subset) != expected:
        raise RuntimeError(f"capacity reanalysis expected {expected} source rows; found {len(subset)}")
    pivot = subset.pivot(
        index=["capacity", "rho", "root_seed"], columns="mechanism", values="J"
    ).reset_index()
    seed_rows: list[dict] = []
    for record in pivot.to_dict("records"):
        for name, left, right in PRIMARY_COMPARISONS:
            delta = float(record[left]) - float(record[right])
            seed_rows.append({
                "capacity": float(record["capacity"]),
                "rho": float(record["rho"]),
                "root_seed": int(record["root_seed"]),
                "comparison": name,
                "left_policy": left,
                "right_policy": right,
                "left_J": float(record[left]),
                "right_J": float(record[right]),
                "delta_J": delta,
                "delta_percent": (
                    100.0 * delta / abs(float(record[right]))
                    if abs(float(record[right])) >= 1e-12 else float("nan")
                ),
            })
    seed = pd.DataFrame(seed_rows)
    rows: list[dict] = []
    family_size = int(config["capacity_reanalysis"]["primary_family_size"])
    for key, group in seed.groupby(
        ["capacity", "rho", "comparison", "left_policy", "right_policy"], sort=True
    ):
        delta = group["delta_J"].to_numpy(float)
        mean, se, low, high = student_t_interval(delta, family_size=family_size)
        pct = group["delta_percent"].to_numpy(float)
        pmean, pse, plow, phigh = student_t_interval(pct, family_size=family_size)
        rows.append({
            **dict(zip(["capacity", "rho", "comparison", "left_policy", "right_policy"], key)),
            "runs": int(len(group)),
            "family_size": family_size,
            "delta_J_mean": mean,
            "delta_J_se": se,
            "delta_J_simultaneous_low": low,
            "delta_J_simultaneous_high": high,
            "delta_percent_mean_of_root_ratios": pmean,
            "delta_percent_se": pse,
            "delta_percent_simultaneous_low": plow,
            "delta_percent_simultaneous_high": phigh,
            "positive_roots": int(np.sum(delta > 0.0)),
            "negative_roots": int(np.sum(delta < 0.0)),
            "simultaneous_interval_excludes_zero": bool(low > 0.0 or high < 0.0),
            "source_file": str(config["capacity_reanalysis"]["source_file"]),
            "source_sha256": _sha256(source),
        })
    return pd.DataFrame(rows)


def _e1_comparison(config: dict, results: pd.DataFrame, samples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    e1_dir = ROOT / str(config["e1_reference"]["run_directory"])
    hard = pd.read_csv(e1_dir / "results" / "hard_cap_seed_results.csv")
    hard_samples = pd.read_csv(e1_dir / "results" / "sample_hashes.csv")
    with (e1_dir / "results" / "selected_policies_pre_confirmation.json").open("r", encoding="utf-8") as handle:
        hard_selected = pd.DataFrame(json.load(handle)["policies"])
    chance = results[(results["reference_cell"]) & (results["policy_class"] == "RAAP")].copy()
    if len(chance) != 60 or len(hard) != 60:
        raise RuntimeError("E1/E3 reference comparison does not contain 60 paired roots")

    split_map = {
        "fit": "fit_hash", "selection": "selection_hash",
        "economic_confirmation": "confirmation_hash"
    }
    e3_reference_samples = samples[samples["cell_id"].isin(chance["cell_id"].unique())]
    matched = 0
    for split, field in split_map.items():
        left = e3_reference_samples[e3_reference_samples["split"] == split][
            ["cell_id", "root_seed", "rho", "seed", "sample_hash"]
        ]
        right = hard_samples[hard_samples["split"] == split][
            ["cell_id", "root_seed", "rho", "seed", "sample_hash"]
        ]
        joined = left.merge(
            right, on=["cell_id", "root_seed", "rho"], suffixes=("_e3", "_e1"),
            validate="one_to_one"
        )
        if len(joined) != 60 or not bool(
            (joined["seed_e3"] == joined["seed_e1"]).all()
            and (joined["sample_hash_e3"] == joined["sample_hash_e1"]).all()
        ):
            raise RuntimeError(f"E1/E3 common-random-number mismatch for {split}")
        matched += len(joined)
    if matched != 180:
        raise RuntimeError("E1/E3 expected exactly 180 matched split samples")

    hard_selection = hard_selected[["cell_id", "root_seed", "rho", "selection_J"]].rename(
        columns={"selection_J": "hard_selection_J"}
    )
    pairs = chance.merge(
        hard,
        on=["cell_id", "root_seed", "rho"],
        suffixes=("_chance", "_hard"),
        validate="one_to_one",
    ).merge(
        hard_selection, on=["cell_id", "root_seed", "rho"], validate="one_to_one"
    )
    out = pd.DataFrame({
        "rho": pairs["rho"],
        "root_seed": pairs["root_seed"],
        "chance_policy_hash": pairs["policy_hash_chance"],
        "hard_policy_hash": pairs["policy_hash_hard"],
        "chance_J": pairs["confirmation_J_chance"],
        "hard_J": pairs["confirmation_J_hard"],
        "delta_J": pairs["confirmation_J_chance"] - pairs["confirmation_J_hard"],
        "chance_selection_J": pairs["selection_J"],
        "hard_selection_J": pairs["hard_selection_J"],
        "selection_delta_J": pairs["selection_J"] - pairs["hard_selection_J"],
        "chance_exceedance_frequency": pairs["confirmation_exceedance_frequency_chance"],
        "hard_exceedance_frequency": pairs["confirmation_exceedance_frequency_hard"],
        "chance_O_C": pairs["confirmation_O_C_chance"],
        "hard_O_C": pairs["confirmation_O_C_hard"],
        "fit_hash": pairs["fit_hash_chance"],
        "selection_hash": pairs["selection_hash_chance"],
        "confirmation_hash": pairs["confirmation_hash_chance"],
        "common_random_number_match": True,
    }).sort_values(["rho", "root_seed"])
    rows: list[dict] = []
    family_size = int(config["e1_reference"]["primary_family_size"])
    for rho, group in out.groupby("rho", sort=True):
        mean, se, low, high = student_t_interval(
            group["delta_J"].to_numpy(float), family_size=family_size
        )
        rows.append({
            "rho": float(rho),
            "runs": int(len(group)),
            "family_size": family_size,
            "chance_J_mean": float(group["chance_J"].mean()),
            "hard_J_mean": float(group["hard_J"].mean()),
            "delta_J_mean": mean,
            "delta_J_se": se,
            "delta_J_simultaneous_low": low,
            "delta_J_simultaneous_high": high,
            "chance_exceedance_frequency_mean": float(group["chance_exceedance_frequency"].mean()),
            "hard_exceedance_frequency_mean": float(group["hard_exceedance_frequency"].mean()),
            "chance_O_C_mean": float(group["chance_O_C"].mean()),
            "hard_O_C_mean": float(group["hard_O_C"].mean()),
            "selection_delta_J_mean": float(group["selection_delta_J"].mean()),
            "hard_selection_higher_roots": int(np.sum(group["selection_delta_J"] < -1e-10)),
            "common_random_number_matches": int(group["common_random_number_match"].sum()),
            "simultaneous_interval_excludes_zero": bool(low > 0.0 or high < 0.0),
        })
    return out, pd.DataFrame(rows)


def _artifact_hashes(output: Path) -> dict[str, str]:
    return {
        path.name: _sha256(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "run_manifest.json"
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if int(args.workers) != 1:
        raise SystemExit("the activated E3 execution schedule is workers=1")
    run_dir = args.run_dir.resolve()
    config_path = run_dir / "CONFIG.json"
    config = _read_json(config_path)
    output = ROOT / str(config["output_directory"])
    activation = _validate_activation(run_dir, output)
    plans = _validate_seed_plan(config, pd.read_csv(run_dir / "SEED_PLAN.csv"))
    started = time.monotonic()
    failure_ledger: dict[str, object] = {
        "protocol_id": config["protocol_id"],
        "append_only_for_this_unique_run": True,
        "failures": [],
    }
    _write_json(output / "failure_ledger.json", failure_ledger)
    try:
        selection_records: list[dict] = []
        for index, plan in enumerate(plans, start=1):
            selection_records.extend(_select_cell_root({"config": config, "plan": plan}))
            print(f"selection: completed {index}/{len(plans)}", flush=True)
        selection_records.sort(
            key=lambda row: (row["cell_id"], row["root_seed"], row["policy_class"])
        )
        if len(selection_records) != 1200:
            raise RuntimeError("E3 selection did not return 1,200 frozen policies")
        selected_frame = pd.DataFrame(selection_records)
        if not bool(
            (selected_frame.groupby(["cell_id", "root_seed"])["policy_class"].nunique() == 4).all()
        ):
            raise RuntimeError("E3 did not select four policy classes per cell-root")
        frozen = {
            "protocol_id": config["protocol_id"],
            "config_sha256": _sha256(config_path),
            "source_hashes_sha256": _sha256(run_dir / "SOURCE_FILE_HASHES.csv"),
            "seed_plan_sha256": _sha256(run_dir / "SEED_PLAN.csv"),
            "frozen_at_utc": _utc_now(),
            "confirmation_sample_generated": False,
            "confirmation_evaluated": False,
            "policies": selection_records,
        }
        frozen_path = output / "selected_policies_pre_confirmation.json"
        _write_json(frozen_path, frozen)
        frozen_sha = _sha256(frozen_path)

        by_cell_root: dict[tuple[str, int], list[dict]] = {}
        for record in selection_records:
            by_cell_root.setdefault(
                (str(record["cell_id"]), int(record["root_seed"])), []
            ).append(record)
        cells = {str(cell["cell_id"]): cell for cell in config["cells"]}
        sample_rows: list[dict] = []
        confirmation_records: list[dict] = []
        observed_hashes: set[str] = set()
        for key in sorted(by_cell_root):
            records = by_cell_root[key]
            first = records[0]
            if len({row["fit_hash"] for row in records}) != 1 or len(
                {row["selection_hash"] for row in records}
            ) != 1:
                raise RuntimeError("policy classes do not share fit/selection samples")
            for split, seed_field, hash_field in (
                ("fit", "fit_seed", "fit_hash"),
                ("selection", "selection_seed", "selection_hash"),
            ):
                sample_hash = str(first[hash_field])
                if sample_hash in observed_hashes:
                    raise RuntimeError("unapproved sample hash reuse within E3")
                observed_hashes.add(sample_hash)
                sample_rows.append({
                    "cell_id": first["cell_id"], "root_seed": first["root_seed"],
                    "n_buyers": first["n_buyers"], "capacity": first["capacity"],
                    "rho": first["rho"], "value_mu": first["value_mu"],
                    "value_sigma": first["value_sigma"], "split": split,
                    "seed": first[seed_field], "sample_hash": sample_hash,
                })
            cell = cells[key[0]]
            cfg = _model_config(config, cell)
            confirmation_sample = sample_markets(
                int(config["confirmation_markets"]), cfg, float(cell["rho"]),
                int(first["confirmation_seed"])
            )
            confirmation_hash = market_sample_hash(confirmation_sample)
            if confirmation_hash in observed_hashes:
                raise RuntimeError("unapproved confirmation hash reuse within E3")
            observed_hashes.add(confirmation_hash)
            confirmation_records.append({
                "cell_id": first["cell_id"], "root_seed": first["root_seed"],
                "n_buyers": first["n_buyers"], "capacity": first["capacity"],
                "rho": first["rho"], "value_mu": first["value_mu"],
                "value_sigma": first["value_sigma"],
                "confirmation_seed": first["confirmation_seed"],
                "confirmation_hash": confirmation_hash,
                "policy_hashes": {
                    row["policy_class"]: row["policy_hash"] for row in records
                },
            })
            sample_rows.append({
                "cell_id": first["cell_id"], "root_seed": first["root_seed"],
                "n_buyers": first["n_buyers"], "capacity": first["capacity"],
                "rho": first["rho"], "value_mu": first["value_mu"],
                "value_sigma": first["value_sigma"],
                "split": "economic_confirmation", "seed": first["confirmation_seed"],
                "sample_hash": confirmation_hash,
            })
        ready = {
            "protocol_id": config["protocol_id"],
            "selected_policy_file_sha256": frozen_sha,
            "ready_at_utc": _utc_now(),
            "confirmation_evaluated": False,
            "records": confirmation_records,
        }
        ready_path = output / "confirmation_ready_manifest.json"
        _write_json(ready_path, ready)
        sample_frame = pd.DataFrame(sample_rows).sort_values(
            ["cell_id", "root_seed", "split"]
        )
        sample_frame.to_csv(output / "sample_hashes.csv", index=False)

        ready_map = {
            (str(row["cell_id"]), int(row["root_seed"])): row
            for row in confirmation_records
        }
        result_rows: list[dict] = []
        for index, key in enumerate(sorted(by_cell_root), start=1):
            result_rows.extend(_confirmation_cell_root({
                "config": config,
                "cell": cells[key[0]],
                "policies": by_cell_root[key],
                "confirmation_hash": ready_map[key]["confirmation_hash"],
            }))
            print(f"confirmation: completed {index}/{len(by_cell_root)}", flush=True)
        results = pd.DataFrame(result_rows).sort_values(
            ["cell_id", "root_seed", "policy_class"]
        )
        if len(results) != 1200:
            raise RuntimeError("E3 confirmation did not return 1,200 policy evaluations")
        results.to_csv(output / "e3_seed_policy_results.csv", index=False)
        _policy_cell_summary(results).to_csv(
            output / "e3_policy_cell_summary.csv", index=False
        )
        primary_seed = _comparison_seed_rows(results)
        primary_seed.to_csv(output / "e3_primary_comparisons_seed_level.csv", index=False)
        primary = _primary_summary(
            primary_seed, int(config["primary_family"]["family_size"])
        )
        primary.to_csv(output / "e3_primary_comparisons_simultaneous.csv", index=False)
        _secondary_posted_summary(results).to_csv(
            output / "e3_secondary_posted_comparison_pointwise.csv", index=False
        )
        capacity = _capacity_reanalysis(config)
        capacity.to_csv(output / "existing_capacity_primary_simultaneous.csv", index=False)
        e1_pairs, e1_summary = _e1_comparison(config, results, sample_frame)
        e1_pairs.to_csv(output / "chance_minus_hard_seed_pairs.csv", index=False)
        e1_summary.to_csv(output / "chance_minus_hard_summary.csv", index=False)

        if int(e1_summary["hard_selection_higher_roots"].sum()) == 60:
            raise RuntimeError("hard-cap selection objective is systematically higher than chance RAAP")
        manifest = {
            "protocol_id": config["protocol_id"],
            "status": "E3_COMPLETE",
            "started_at_utc": activation["activated_at_utc"],
            "completed_at_utc": _utc_now(),
            "wall_time_seconds": float(time.monotonic() - started),
            "workers": int(args.workers),
            "unique_cells": int(results["cell_id"].nunique()),
            "cell_root_runs": int(results[["cell_id", "root_seed"]].drop_duplicates().shape[0]),
            "selected_policy_records": len(selection_records),
            "confirmation_policy_evaluations": len(results),
            "sample_hash_rows": len(sample_frame),
            "unique_e3_sample_hashes": int(sample_frame["sample_hash"].nunique()),
            "primary_comparison_seed_rows": len(primary_seed),
            "primary_simultaneous_comparisons": len(primary),
            "capacity_simultaneous_comparisons": len(capacity),
            "e1_paired_roots": len(e1_pairs),
            "e1_common_random_number_matches": int(e1_pairs["common_random_number_match"].sum()),
            "maximum_objective_identity_residual": float(results["objective_identity_max_residual"].max()),
            "maximum_payment_identity_residual": float(results["payment_identity_max_residual"].max()),
            "maximum_transfer_identity_residual": float(results["transfer_identity_max_residual"].max()),
            "minimum_buyer_surplus": float(results["minimum_buyer_surplus"].min()),
            "raap_maximum_positive_upgrades": int(
                results[results["policy_class"] == "RAAP"]["positive_upgrades"].max()
            ),
            "raap_maximum_service_levels": int(
                results[results["policy_class"] == "RAAP"]["quota_levels"].max()
            ),
            "selected_policy_file_sha256": frozen_sha,
            "confirmation_ready_manifest_sha256": _sha256(ready_path),
            "artifact_sha256": _artifact_hashes(output),
        }
        _write_json(output / "run_manifest.json", manifest)
    except BaseException as exc:
        failure_ledger["failures"].append({
            "failed_at_utc": _utc_now(),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })
        _write_json(output / "failure_ledger.json", failure_ledger)
        raise


if __name__ == "__main__":
    main()
