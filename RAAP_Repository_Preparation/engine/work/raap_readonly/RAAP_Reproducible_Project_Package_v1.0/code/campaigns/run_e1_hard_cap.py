"""Run the locked S4-P1 E1 hard commitment cap benchmark.

Execution has three irreversible scientific phases:

1. select every hard-cap policy from fit and selection samples;
2. freeze all selected policies, then generate and hash confirmation samples;
3. write a confirmation-ready manifest, then evaluate confirmation outcomes.

The runner refuses a nonempty output directory and validates the activated
protocol and source hashes before drawing any formal market sample.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.environment import MarketSamples, exposure_per_unit, sample_markets
from ecr_raap.hard_cap import (
    candidates_for_hard_cap_table,
    hard_cap_residual,
    solve_hard_cap,
    solve_hard_cap_generic,
    validate_selected_hard_cap_policy,
)
from ecr_raap.intervals import deterministic_seed, stable_object_hash
from ecr_raap.mechanism import per_market_payment_coefficients, prepare_markets
from ecr_raap.optimize import estimate_coefficients
from ecr_raap.optimize_omega import (
    OmegaPolicy,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.splits import market_sample_hash


DEFAULT_RUN_DIR = ROOT / "experiments" / "e1_hard_cap" / "run_20260909_01"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _namespace(rho: float) -> str:
    return f"s4_reference_e1_e3|n=16|C=12|sigma=0.85|rho={float(rho):+.1f}"


def _split_seed(root_seed: int, rho: float, split: str) -> int:
    return int(deterministic_seed(root_seed, _namespace(rho), f"split={split}"))


def _model_config(cfg_json: dict) -> ModelConfig:
    return ModelConfig(**cfg_json["model"])


def _search_config(cfg_json: dict) -> SearchConfig:
    return SearchConfig(**cfg_json["search"])


def _validate_activation(run_dir: Path, output: Path) -> dict:
    if not output.exists():
        raise RuntimeError("the pre-created results directory is missing")
    if any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite nonempty output directory: {output}")
    activation_path = run_dir / "LOCK_ACTIVATION.json"
    if not activation_path.exists():
        raise RuntimeError("LOCK_ACTIVATION.json is missing")
    activation = _read_json(activation_path)
    if activation.get("status") != "LOCKED_FOR_EXECUTION":
        raise RuntimeError("protocol lock is not activated for execution")
    for name, expected in activation["control_file_hashes"].items():
        actual = _sha256(run_dir / name)
        if actual != expected:
            raise RuntimeError(f"control-file hash changed after activation: {name}")
    source_table = pd.read_csv(run_dir / "SOURCE_FILE_HASHES.csv")
    if not (source_table["lock_state"] == "LOCKED").all():
        raise RuntimeError("not every source file is in LOCKED state")
    for row in source_table.itertuples(index=False):
        actual = _sha256(ROOT / row.path)
        if actual != row.sha256:
            raise RuntimeError(f"source hash changed after activation: {row.path}")
    return activation


def _validate_seed_plan(cfg_json: dict, seed_plan: pd.DataFrame) -> dict[tuple, dict]:
    if len(seed_plan) != 60:
        raise RuntimeError(f"expected 60 seed-plan rows; found {len(seed_plan)}")
    if seed_plan[["cell_id", "root_seed"]].duplicated().any():
        raise RuntimeError("duplicate cell-root rows in seed plan")
    records: dict[tuple, dict] = {}
    cells = {str(cell["cell_id"]): float(cell["rho"]) for cell in cfg_json["cells"]}
    roots = {int(value) for value in cfg_json["root_seeds"]}
    for row in seed_plan.to_dict("records"):
        cell_id = str(row["cell_id"])
        root_seed = int(row["root_seed"])
        rho = float(row["rho"])
        if cell_id not in cells or root_seed not in roots or rho != cells[cell_id]:
            raise RuntimeError("seed plan contains an undeclared cell or root")
        expected = {
            "fit_seed": _split_seed(root_seed, rho, "fit"),
            "selection_seed": _split_seed(root_seed, rho, "selection"),
            "confirmation_seed": _split_seed(root_seed, rho, "economic_confirmation"),
        }
        for field, value in expected.items():
            if int(row[field]) != value:
                raise RuntimeError(f"seed-plan derivation mismatch for {cell_id}, {root_seed}, {field}")
        if str(row["namespace"]) != _namespace(rho):
            raise RuntimeError("seed-plan namespace mismatch")
        records[(cell_id, root_seed)] = row
    if len(records) != len(cells) * len(roots):
        raise RuntimeError("seed plan does not cover the full frozen design")
    return records


def _basic_stats(outcomes: dict, lam: float, omega: float) -> dict[str, float]:
    revenue = np.asarray(outcomes["revenue"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    objective = np.asarray(outcomes["objective"], dtype=float)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    residual = objective - (revenue - lam * exposure - omega * excess)
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "O_C": float(excess.mean()),
        "mean_admission": float(np.asarray(outcomes["admission_count"]).mean()),
        "mean_commitment": float(np.asarray(outcomes["realized_quota"]).mean()),
        "objective_identity_max_residual": float(np.max(np.abs(residual))),
    }


def _serialize_policy(policy: OmegaPolicy) -> dict:
    return {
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


def _selection_task(task: dict) -> dict:
    cfg_json = task["config"]
    plan = task["seed_plan"]
    cfg = _model_config(cfg_json)
    search = _search_config(cfg_json)
    lam = float(cfg_json["lambda"])
    omega = float(cfg_json["omega"])
    gamma = float(cfg_json["gamma"])
    rho = float(plan["rho"])
    fit = sample_markets(int(cfg_json["fit_markets"]), cfg, rho, int(plan["fit_seed"]))
    selection = sample_markets(
        int(cfg_json["selection_markets"]), cfg, rho, int(plan["selection_seed"])
    )
    fit_hash = market_sample_hash(fit)
    selection_hash = market_sample_hash(selection)
    if fit_hash == selection_hash:
        raise RuntimeError("fit and selection sample hashes collide")

    kappas = tuple(float(value) for value in np.linspace(
        search.kappa_min, search.kappa_max, search.kappa_points
    ))
    fit_prepared = {
        kappa: prepare_markets(fit, cfg, kappa, gamma) for kappa in kappas
    }
    selection_prepared = {
        kappa: prepare_markets(selection, cfg, kappa, gamma) for kappa in kappas
    }
    tables = {
        kappa: estimate_coefficients(fit_prepared[kappa], search) for kappa in kappas
    }
    finalists: list[OmegaPolicy] = []
    candidate_count = 0
    max_candidate_residual = 0.0
    for kappa in kappas:
        candidates = candidates_for_hard_cap_table(
            tables[kappa], kappa, lam, cfg, omega=omega
        )
        candidate_count += len(candidates)
        for candidate in candidates:
            if not candidate.no_trade:
                max_candidate_residual = max(
                    max_candidate_residual,
                    hard_cap_residual(candidate.quota, cfg),
                )
        top = top_candidates_omega(candidates, search.top_reserves_per_kappa)
        selected, _ = select_on_holdout_omega(
            top,
            selection_prepared,
            lam,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=search.near_optimal_tolerance,
        )
        finalists.append(selected)
    policy, selection_out = select_on_holdout_omega(
        finalists,
        selection_prepared,
        lam,
        omega=omega,
        cfg=cfg,
        tolerance_fraction=search.near_optimal_tolerance,
    )
    fit_out = evaluate_policy_omega(
        fit_prepared[policy.kappa], policy, lam, omega=omega, cfg=cfg
    )
    oracle = validate_selected_hard_cap_policy(
        tables[policy.kappa], policy, lam, cfg
    )
    policy_data = _serialize_policy(policy)
    policy_hash = stable_object_hash(policy_data)
    fit_stats = _basic_stats(fit_out, lam, omega)
    selection_stats = _basic_stats(selection_out, lam, omega)
    return {
        "protocol_id": str(cfg_json["protocol_id"]),
        "cell_id": str(plan["cell_id"]),
        "root_seed": int(plan["root_seed"]),
        "rho": rho,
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
        "candidate_count": int(candidate_count),
        "max_candidate_hard_cap_residual": float(max_candidate_residual),
        "specialized_status": str(oracle["specialized_status"]),
        "generic_status": str(oracle["generic_status"]),
        "specialized_generic_objective_gap": float(oracle["objective_gap"]),
        "specialized_feasibility_residual": float(
            oracle["specialized_feasibility_residual"]
        ),
        "generic_feasibility_residual": float(
            oracle["generic_feasibility_residual"]
        ),
    }


def _buyer_metrics(
    samples: MarketSamples,
    cfg: ModelConfig,
    gamma: float,
    policy: OmegaPolicy,
    outcomes: dict,
    lam: float,
    omega: float,
) -> dict[str, float]:
    if policy.no_trade:
        zeros = np.zeros(samples.markets, dtype=float)
        gross_market = zeros
        surplus_market = zeros
    else:
        scale = np.asarray(samples.reliability, dtype=float) ** float(policy.kappa)
        scores = scale * np.asarray(samples.valuation, dtype=float)
        order = np.argsort(-scores, axis=1, kind="stable")
        sorted_scores = np.take_along_axis(scores, order, axis=1)
        sorted_value = np.take_along_axis(
            np.asarray(samples.valuation, dtype=float), order, axis=1
        )
        sorted_inverse_scale = np.take_along_axis(1.0 / scale, order, axis=1)
        quota = np.asarray(policy.quota, dtype=float)
        admitted = sorted_scores >= float(policy.reserve)
        allocation = admitted * quota[None, :]
        increments = quota[:-1] - quota[1:]
        layer_terms = increments[None, :] * np.maximum(
            float(policy.reserve), sorted_scores[:, 1:]
        )
        tail = np.cumsum(layer_terms[:, ::-1], axis=1)[:, ::-1]
        score_payment = np.full_like(
            sorted_scores, quota[-1] * float(policy.reserve)
        )
        score_payment[:, :-1] += tail
        payment = admitted * score_payment * sorted_inverse_scale
        gross = sorted_value * allocation
        surplus = gross - payment
        if float(np.min(surplus)) < -1e-8:
            raise AssertionError("hard-cap buyer utility violates ex-post IR")
        aggregate_payment = per_market_payment_coefficients(
            prepare_markets(samples, cfg, policy.kappa, gamma), policy.reserve
        ) @ quota
        if not np.allclose(
            payment.sum(axis=1), aggregate_payment, atol=1e-10, rtol=1e-10
        ):
            raise AssertionError("buyer payments do not reproduce provider revenue")
        gross_market = gross.sum(axis=1)
        surplus_market = surplus.sum(axis=1)

    revenue = np.asarray(outcomes["revenue"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    objective = np.asarray(outcomes["objective"], dtype=float)
    transfer_free = surplus_market + objective
    accounting_target = gross_market - lam * exposure - omega * excess
    transfer_residual = float(np.max(np.abs(transfer_free - accounting_target)))
    if transfer_residual > 1e-9:
        raise AssertionError("T=U+J transfer-free identity failed")
    if not np.allclose(
        revenue - lam * exposure - omega * excess,
        objective,
        atol=1e-10,
        rtol=1e-10,
    ):
        raise AssertionError("provider objective identity failed")
    return {
        "U": float(surplus_market.mean()),
        "G": float(gross_market.mean()),
        "T": float(transfer_free.mean()),
        "transfer_identity_max_residual": transfer_residual,
    }


def _confirmation_task(task: dict) -> dict:
    cfg_json = task["config"]
    record = task["policy"]
    expected_hash = str(task["confirmation_hash"])
    cfg = _model_config(cfg_json)
    lam = float(cfg_json["lambda"])
    omega = float(cfg_json["omega"])
    gamma = float(cfg_json["gamma"])
    sample = sample_markets(
        int(cfg_json["confirmation_markets"]),
        cfg,
        float(record["rho"]),
        int(record["confirmation_seed"]),
    )
    actual_hash = market_sample_hash(sample)
    if actual_hash != expected_hash:
        raise RuntimeError("confirmation sample hash changed after readiness freeze")
    policy = _deserialize_policy(record)
    prepared = prepare_markets(sample, cfg, policy.kappa, gamma)
    outcomes = evaluate_policy_omega(
        prepared, policy, lam, omega=omega, cfg=cfg
    )
    basic = _basic_stats(outcomes, lam, omega)
    buyer = _buyer_metrics(sample, cfg, gamma, policy, outcomes, lam, omega)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    indicator = np.asarray(outcomes["exceedance_indicator"], dtype=float)
    load = np.asarray(outcomes["realized_quota"], dtype=float)
    admission = np.asarray(outcomes["admission_count"], dtype=float)
    positive = excess[excess > 0.0]
    pooled_allowance = (
        float(load.sum() / admission.sum()) if float(admission.sum()) > 0.0 else 0.0
    )
    return {
        "protocol_id": str(record["protocol_id"]),
        "cell_id": str(record["cell_id"]),
        "root_seed": int(record["root_seed"]),
        "rho": float(record["rho"]),
        "policy_class": str(record["policy_class"]),
        "policy_hash": str(record["policy_hash"]),
        "fit_seed": int(record["fit_seed"]),
        "selection_seed": int(record["selection_seed"]),
        "confirmation_seed": int(record["confirmation_seed"]),
        "fit_hash": str(record["fit_hash"]),
        "selection_hash": str(record["selection_hash"]),
        "confirmation_hash": actual_hash,
        "kappa": float(record["kappa"]),
        "reserve": float(record["reserve"]),
        "reserve_quantile": float(record["reserve_quantile"]),
        "quota_vector": json.dumps(record["quota"], separators=(",", ":")),
        "quota_sum": float(record["quota_sum"]),
        "quota_levels": int(record["quota_levels"]),
        "positive_upgrades": int(record["positive_upgrades"]),
        "no_trade": bool(record["no_trade"]),
        "candidate_count": int(record["candidate_count"]),
        "confirmation_J": float(basic["J"]),
        "confirmation_R": float(basic["R"]),
        "confirmation_L": float(basic["L"]),
        "confirmation_lambda_L": float(lam * basic["L"]),
        "confirmation_O_C": float(basic["O_C"]),
        "confirmation_omega_O_C": float(omega * basic["O_C"]),
        "confirmation_exceedance_frequency": float(indicator.mean()),
        "confirmation_conditional_excess": (
            float(positive.mean()) if positive.size else 0.0
        ),
        "confirmation_U": float(buyer["U"]),
        "confirmation_G": float(buyer["G"]),
        "confirmation_T": float(buyer["T"]),
        "confirmation_mean_admission_count": float(admission.mean()),
        "confirmation_mean_total_commitment": float(load.mean()),
        "confirmation_mean_allowance_per_admitted_buyer": pooled_allowance,
        "positive_service_levels": int(record["quota_levels"]),
        "objective_identity_max_residual": float(
            basic["objective_identity_max_residual"]
        ),
        "transfer_identity_max_residual": float(
            buyer["transfer_identity_max_residual"]
        ),
        "hard_cap_policy_residual": float(
            hard_cap_residual(np.asarray(record["quota"], dtype=float), cfg)
        ),
        "confirmation_max_excess": float(np.max(excess)),
        "confirmation_max_total_commitment": float(np.max(load)),
        "specialized_generic_objective_gap": float(
            record["specialized_generic_objective_gap"]
        ),
        "specialized_feasibility_residual": float(
            record["specialized_feasibility_residual"]
        ),
        "generic_feasibility_residual": float(
            record["generic_feasibility_residual"]
        ),
    }


def _run_tasks(function, tasks: list[dict], workers: int, label: str) -> list[dict]:
    results: list[dict] = []
    if workers <= 1:
        for index, task in enumerate(tasks, start=1):
            results.append(function(task))
            print(f"{label}: completed {index}/{len(tasks)}", flush=True)
        return results
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(function, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            print(f"{label}: completed {index}/{len(tasks)}", flush=True)
    return results


def _solver_random_audit(cfg_json: dict) -> pd.DataFrame:
    audit = cfg_json["solver_audit"]
    rows: list[dict] = []
    for n_buyers in audit["n_buyers"]:
        n = int(n_buyers)
        cfg = ModelConfig(
            n_buyers=n,
            capacity=float(audit["capacity_per_buyer"]) * n,
            quota_floor=float(audit["quota_floor"]),
            quota_cap=float(audit["quota_cap"]),
        )
        for instance in range(int(audit["instances_per_n"])):
            seed = int(deterministic_seed(
                int(audit["master_seed"]), "E1", "solver_audit", n, instance
            ))
            coeff = np.random.default_rng(seed).standard_normal(n)
            specialized = solve_hard_cap(coeff, cfg)
            generic = solve_hard_cap_generic(coeff, cfg)
            s_status = str(specialized["status"])
            g_status = str(generic["status"])
            if s_status not in {"optimal", "floor_only"} or g_status != "optimal":
                objective_gap = float("inf")
                s_residual = float("inf")
                g_residual = float("inf")
                s_sum = float("nan")
                g_sum = float("nan")
            else:
                s_quota = np.asarray(specialized["quota"], dtype=float)
                g_quota = np.asarray(generic["quota"], dtype=float)
                objective_gap = float(abs(coeff @ s_quota - coeff @ g_quota))
                s_residual = hard_cap_residual(s_quota, cfg)
                g_residual = hard_cap_residual(g_quota, cfg)
                s_sum = float(s_quota.sum())
                g_sum = float(g_quota.sum())
            passed = bool(
                objective_gap <= float(cfg_json["solver_objective_tolerance"])
                and s_residual <= float(cfg_json["solver_feasibility_tolerance"])
                and g_residual <= float(cfg_json["solver_feasibility_tolerance"])
            )
            rows.append({
                "n_buyers": n,
                "instance": instance,
                "seed": seed,
                "specialized_status": s_status,
                "generic_status": g_status,
                "objective_gap": objective_gap,
                "specialized_feasibility_residual": s_residual,
                "generic_feasibility_residual": g_residual,
                "specialized_quota_sum": s_sum,
                "generic_quota_sum": g_sum,
                "passed": passed,
            })
    frame = pd.DataFrame(rows)
    if len(frame) != 300 or not bool(frame["passed"].all()):
        raise RuntimeError("the locked 300-instance solver audit failed")
    return frame


def _summary(seed_results: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "confirmation_J", "confirmation_R", "confirmation_L",
        "confirmation_lambda_L", "confirmation_O_C", "confirmation_omega_O_C",
        "confirmation_U", "confirmation_G", "confirmation_T",
        "confirmation_mean_admission_count",
        "confirmation_mean_total_commitment",
        "confirmation_mean_allowance_per_admitted_buyer",
    ]
    rows: list[dict] = []
    for rho, group in seed_results.groupby("rho", sort=True):
        row: dict[str, float | int] = {"rho": float(rho), "runs": int(len(group))}
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            mean = float(values.mean())
            sem = float(values.std(ddof=1) / math.sqrt(values.size))
            half = float(student_t.ppf(0.975, values.size - 1) * sem)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_pointwise_low"] = mean - half
            row[f"{metric}_pointwise_high"] = mean + half
        rows.append(row)
    return pd.DataFrame(rows)


def _artifact_hashes(output: Path) -> dict[str, str]:
    return {
        path.name: _sha256(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "run_manifest.json"
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    cfg_path = run_dir / "CONFIG.json"
    cfg_json = _read_json(cfg_path)
    output = ROOT / str(cfg_json["output_directory"])
    activation = _validate_activation(run_dir, output)
    seed_plan = pd.read_csv(run_dir / "SEED_PLAN.csv")
    seed_records = _validate_seed_plan(cfg_json, seed_plan)
    started = time.monotonic()
    failure_ledger: dict[str, object] = {
        "protocol_id": cfg_json["protocol_id"],
        "append_only_for_this_unique_run": True,
        "failures": [],
    }
    _write_json(output / "failure_ledger.json", failure_ledger)
    try:
        solver_audit = _solver_random_audit(cfg_json)
        solver_audit.to_csv(output / "solver_random_audit.csv", index=False)

        selection_tasks = [
            {"config": cfg_json, "seed_plan": seed_records[key]}
            for key in sorted(seed_records)
        ]
        selection_records = _run_tasks(
            _selection_task, selection_tasks, int(args.workers), "selection"
        )
        selection_records.sort(key=lambda row: (row["rho"], row["root_seed"]))
        if len(selection_records) != 60:
            raise RuntimeError("selection did not return 60 frozen policies")
        if max(row["max_candidate_hard_cap_residual"] for row in selection_records) > float(
            cfg_json["hard_cap_tolerance"]
        ):
            raise RuntimeError("an emitted candidate violates the hard cap")
        if max(row["specialized_generic_objective_gap"] for row in selection_records) > float(
            cfg_json["solver_objective_tolerance"]
        ):
            raise RuntimeError("a selected-policy solver objective gap exceeds tolerance")
        frozen = {
            "protocol_id": cfg_json["protocol_id"],
            "config_sha256": _sha256(cfg_path),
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

        confirmation_records: list[dict] = []
        sample_rows: list[dict] = []
        observed_hashes: set[str] = set()
        for record in selection_records:
            for split, seed_field, hash_field in (
                ("fit", "fit_seed", "fit_hash"),
                ("selection", "selection_seed", "selection_hash"),
            ):
                sample_hash = str(record[hash_field])
                if sample_hash in observed_hashes:
                    raise RuntimeError("sample hash collision or unapproved reuse")
                observed_hashes.add(sample_hash)
                sample_rows.append({
                    "cell_id": record["cell_id"], "root_seed": record["root_seed"],
                    "rho": record["rho"], "split": split,
                    "seed": record[seed_field], "sample_hash": sample_hash,
                })
        cfg = _model_config(cfg_json)
        for record in selection_records:
            sample = sample_markets(
                int(cfg_json["confirmation_markets"]), cfg, float(record["rho"]),
                int(record["confirmation_seed"]),
            )
            confirm_hash = market_sample_hash(sample)
            if confirm_hash in observed_hashes:
                raise RuntimeError("confirmation hash collision or unapproved reuse")
            observed_hashes.add(confirm_hash)
            confirmation_records.append({
                "cell_id": record["cell_id"],
                "root_seed": record["root_seed"],
                "rho": record["rho"],
                "policy_hash": record["policy_hash"],
                "confirmation_seed": record["confirmation_seed"],
                "confirmation_hash": confirm_hash,
            })
            sample_rows.append({
                "cell_id": record["cell_id"], "root_seed": record["root_seed"],
                "rho": record["rho"], "split": "economic_confirmation",
                "seed": record["confirmation_seed"], "sample_hash": confirm_hash,
            })
        confirmation_ready = {
            "protocol_id": cfg_json["protocol_id"],
            "selected_policy_file_sha256": frozen_sha,
            "ready_at_utc": _utc_now(),
            "confirmation_evaluated": False,
            "records": confirmation_records,
        }
        ready_path = output / "confirmation_ready_manifest.json"
        _write_json(ready_path, confirmation_ready)
        pd.DataFrame(sample_rows).sort_values(
            ["rho", "root_seed", "split"]
        ).to_csv(output / "sample_hashes.csv", index=False)

        ready_by_key = {
            (row["cell_id"], int(row["root_seed"])): row
            for row in confirmation_records
        }
        confirmation_tasks = [
            {
                "config": cfg_json,
                "policy": record,
                "confirmation_hash": ready_by_key[
                    (record["cell_id"], int(record["root_seed"]))
                ]["confirmation_hash"],
            }
            for record in selection_records
        ]
        seed_results = _run_tasks(
            _confirmation_task,
            confirmation_tasks,
            int(args.workers),
            "confirmation",
        )
        seed_frame = pd.DataFrame(seed_results).sort_values(["rho", "root_seed"])
        if len(seed_frame) != 60:
            raise RuntimeError("confirmation did not return 60 results")
        if float(seed_frame["confirmation_max_excess"].max()) != 0.0:
            raise RuntimeError("hard cap produced positive confirmation excess")
        seed_frame.to_csv(output / "hard_cap_seed_results.csv", index=False)
        _summary(seed_frame).to_csv(output / "hard_cap_summary.csv", index=False)

        manifest = {
            "protocol_id": cfg_json["protocol_id"],
            "status": "HARD_CAP_BRANCH_COMPLETE",
            "primary_comparison_status": "PENDING_E3_REFERENCE_CELLS",
            "started_at_utc": activation["activated_at_utc"],
            "completed_at_utc": _utc_now(),
            "wall_time_seconds": float(time.monotonic() - started),
            "workers": int(args.workers),
            "selection_policy_rows": len(selection_records),
            "confirmation_result_rows": len(seed_frame),
            "sample_hash_rows": len(sample_rows),
            "unique_sample_hashes": len(observed_hashes),
            "solver_audit_rows": len(solver_audit),
            "maximum_candidate_hard_cap_residual": float(max(
                row["max_candidate_hard_cap_residual"] for row in selection_records
            )),
            "maximum_selected_solver_objective_gap": float(seed_frame[
                "specialized_generic_objective_gap"
            ].max()),
            "maximum_confirmation_excess": float(seed_frame[
                "confirmation_max_excess"
            ].max()),
            "maximum_objective_identity_residual": float(seed_frame[
                "objective_identity_max_residual"
            ].max()),
            "maximum_transfer_identity_residual": float(seed_frame[
                "transfer_identity_max_residual"
            ].max()),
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
