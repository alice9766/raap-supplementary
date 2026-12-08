"""Run the locked S4-P1 E2 common-shock risk audit.

The runner enforces four scientific phases:

1. select all three policy paths using fit and selection samples;
2. freeze every selected policy and policy hash;
3. generate and hash economic-confirmation and risk-only samples, then close a
   readiness manifest;
4. evaluate economic outcomes and load-only risk evidence.

Risk-only samples never enter policy selection or economic calculations.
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

from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.config import ModelConfig, SearchConfig
from ecr_raap.e2_risk import (
    exact_risk_record,
    score_rank_load_behavior,
    streaming_market_hash,
)
from ecr_raap.environment import MarketSamples, sample_markets_common_shock
from ecr_raap.family_verification import realized_loads
from ecr_raap.hard_cap import (
    candidates_for_hard_cap_table,
    hard_cap_residual,
    validate_selected_hard_cap_policy,
)
from ecr_raap.intervals import deterministic_seed, stable_object_hash
from ecr_raap.mechanism import per_market_payment_coefficients, prepare_markets
from ecr_raap.optimize_omega import (
    OmegaPolicy,
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY, SLAConfig


DEFAULT_RUN_DIR = ROOT / "experiments" / "e2_common_shock" / "run_20260909_01"
PATHS = (
    "independence_calibrated_raap",
    "correlation_aware_raap",
    "hard_commitment_cap_raap",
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


def _namespace(tau: float) -> str:
    return (
        "s4_e2_common_shock|n=16|C=12|rho=-0.4|"
        f"tau={float(tau):.1f}"
    )


def _split_seed(root_seed: int, tau: float, split: str) -> int:
    return int(deterministic_seed(root_seed, _namespace(tau), f"split={split}"))


def _model_config(config: dict) -> ModelConfig:
    return ModelConfig(**config["model"])


def _search_config(config: dict) -> SearchConfig:
    return SearchConfig(**config["search"])


def _validate_activation(run_dir: Path, output: Path) -> dict:
    if not output.exists():
        raise RuntimeError("pre-created results directory is missing")
    if any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite nonempty directory: {output}")
    activation = _read_json(run_dir / "LOCK_ACTIVATION.json")
    if activation.get("status") != "LOCKED_FOR_EXECUTION":
        raise RuntimeError("E2 lock is not activated")
    for name, expected in activation["control_file_hashes"].items():
        if _sha256(run_dir / name) != expected:
            raise RuntimeError(f"control file changed after activation: {name}")
    source = pd.read_csv(run_dir / "SOURCE_FILE_HASHES.csv")
    if not bool((source["lock_state"] == "LOCKED").all()):
        raise RuntimeError("not all E2 source files are locked")
    for row in source.itertuples(index=False):
        if _sha256(ROOT / str(row.path)) != str(row.sha256):
            raise RuntimeError(f"source file changed after activation: {row.path}")
    return activation


def _validate_seed_plan(config: dict, seed_plan: pd.DataFrame) -> list[dict]:
    if len(seed_plan) != 40:
        raise RuntimeError(f"expected 40 seed rows; found {len(seed_plan)}")
    if seed_plan[["cell_id", "root_seed"]].duplicated().any():
        raise RuntimeError("duplicate E2 cell-root seed rows")
    cells = {
        str(cell["cell_id"]): (float(cell["rho"]), float(cell["tau"]))
        for cell in config["cells"]
    }
    roots = {int(value) for value in config["root_seeds"]}
    rows = []
    for row in seed_plan.to_dict("records"):
        cell_id = str(row["cell_id"])
        root_seed = int(row["root_seed"])
        rho = float(row["rho"])
        tau = float(row["tau"])
        if cell_id not in cells or root_seed not in roots:
            raise RuntimeError("seed plan contains an undeclared cell or root")
        if (rho, tau) != cells[cell_id]:
            raise RuntimeError("seed plan cell parameters do not match CONFIG")
        if str(row["namespace"]) != _namespace(tau):
            raise RuntimeError("seed namespace mismatch")
        expected = {
            "fit_seed": _split_seed(root_seed, tau, "fit"),
            "selection_seed": _split_seed(root_seed, tau, "selection"),
            "confirmation_seed": _split_seed(
                root_seed, tau, "economic_confirmation"
            ),
            "risk_seed": _split_seed(root_seed, tau, "risk_only_verification"),
        }
        for field, value in expected.items():
            if int(row[field]) != value:
                raise RuntimeError(
                    f"seed derivation mismatch for {cell_id}, {root_seed}, {field}"
                )
        rows.append(row)
    if len(rows) != len(cells) * len(roots):
        raise RuntimeError("seed plan does not cover the frozen E2 design")
    return rows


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


def _basic_stats(outcomes: dict, lam: float, omega: float) -> dict[str, float]:
    revenue = np.asarray(outcomes["revenue"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    objective = np.asarray(outcomes["objective"], dtype=float)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    load = np.asarray(outcomes["realized_quota"], dtype=float)
    admission = np.asarray(outcomes["admission_count"], dtype=float)
    residual = objective - (revenue - lam * exposure - omega * excess)
    positive = excess[excess > 0.0]
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "O_C": float(excess.mean()),
        "exceedance_frequency": float(np.mean(excess > 0.0)),
        "conditional_excess": float(positive.mean()) if positive.size else 0.0,
        "mean_admission": float(admission.mean()),
        "mean_commitment": float(load.mean()),
        "max_commitment": float(load.max(initial=0.0)),
        "max_excess": float(excess.max(initial=0.0)),
        "objective_identity_max_residual": float(np.max(np.abs(residual))),
    }


def _row_for_policy(table, policy: OmegaPolicy) -> int:
    exact = np.flatnonzero(np.asarray(table.reserve) == float(policy.reserve))
    if exact.size == 1:
        return int(exact[0])
    close = np.flatnonzero(np.isclose(
        np.asarray(table.reserve), float(policy.reserve), atol=0.0, rtol=1e-14
    ))
    if close.size != 1:
        raise RuntimeError("selected reserve does not map to one coefficient row")
    return int(close[0])


def _choose_scored(scored: list[dict], require_screen: bool) -> dict | None:
    eligible = [
        item for item in scored
        if (not require_screen or bool(item["selection_screen_pass"]))
    ]
    if not eligible:
        return None
    best = max(float(item["selection_J"]) for item in eligible)
    finalists = [item for item in eligible if float(item["selection_J"]) >= best]
    finalists.sort(key=lambda item: (
        float(item["policy"].kappa),
        -float(item["selection_admission_mean"]),
        int(item["policy"].quota_levels),
        float(item["policy"].reserve_quantile),
    ))
    return finalists[0]


def _selection_task(plan: dict, config: dict) -> dict:
    cfg = _model_config(config)
    search = _search_config(config)
    lam = float(config["lambda"])
    omega = float(config["omega"])
    gamma = float(config["gamma"])
    rho = float(plan["rho"])
    tau = float(plan["tau"])
    fit = sample_markets_common_shock(
        int(config["fit_markets"]), cfg, rho, tau, int(plan["fit_seed"])
    )
    selection = sample_markets_common_shock(
        int(config["selection_markets"]), cfg, rho, tau,
        int(plan["selection_seed"]),
    )
    fit_hash = streaming_market_hash(fit)
    selection_hash = streaming_market_hash(selection)
    if fit_hash == selection_hash:
        raise RuntimeError("fit and selection hashes collide")

    kappas = tuple(float(value) for value in np.linspace(
        search.kappa_min, search.kappa_max, search.kappa_points
    ))
    fit_prepared = {
        kappa: prepare_markets(fit, cfg, kappa, gamma) for kappa in kappas
    }
    selection_prepared = {
        kappa: prepare_markets(selection, cfg, kappa, gamma) for kappa in kappas
    }
    empirical_sla = SLAConfig(
        eps_report=float(config["eps_report"]),
        eps_design=float(config["eps_design"]),
        k_method="empirical",
        ucb_conf=None,
    )
    tables = {
        "independence_calibrated_raap": {
            kappa: estimate_coefficients_omega(
                fit_prepared[kappa], search, sla=MARGIN_ONLY
            ) for kappa in kappas
        },
        "correlation_aware_raap": {
            kappa: estimate_coefficients_omega(
                fit_prepared[kappa], search, sla=empirical_sla
            ) for kappa in kappas
        },
    }
    tables["hard_commitment_cap_raap"] = tables[
        "independence_calibrated_raap"
    ]

    path_records = []
    screen_rows = []
    for path in PATHS:
        scored = []
        raw_candidate_count = 0
        for kappa in kappas:
            table = tables[path][kappa]
            if path == "hard_commitment_cap_raap":
                candidates = candidates_for_hard_cap_table(
                    table, kappa, lam, cfg, policy_class=path, omega=omega
                )
            else:
                candidates = candidates_for_table_omega(
                    table, kappa, lam, cfg, True, path, omega=omega
                )
            raw_candidate_count += len(candidates)
            retained = top_candidates_omega(
                candidates, int(search.top_reserves_per_kappa)
            )
            for policy in retained:
                out = evaluate_policy_omega(
                    selection_prepared[policy.kappa], policy, lam,
                    omega=omega, cfg=cfg,
                )
                indicator = np.asarray(out["exceedance_indicator"], dtype=int)
                count = int(indicator.sum())
                upper = clopper_pearson_upper(
                    count, int(indicator.size),
                    conf=float(config["selection_confidence"]),
                )
                item = {
                    "policy": policy,
                    "selection_out": out,
                    "selection_J": float(np.asarray(out["objective"]).mean()),
                    "selection_violation_count": count,
                    "selection_violation_frequency": float(indicator.mean()),
                    "selection_pointwise_upper": float(upper),
                    "selection_screen_pass": bool(
                        upper <= float(config["eps_report"])
                    ),
                    "selection_admission_mean": float(
                        np.asarray(out["admission_count"]).mean()
                    ),
                }
                scored.append(item)

        require_screen = path == "correlation_aware_raap"
        selected = _choose_scored(scored, require_screen=require_screen)
        if require_screen:
            selected_hash = (
                stable_object_hash(_serialize_policy(selected["policy"]))
                if selected is not None else None
            )
            for item in scored:
                policy_data = _serialize_policy(item["policy"])
                candidate_hash = stable_object_hash(policy_data)
                screen_rows.append({
                    "protocol_id": config["protocol_id"],
                    "cell_id": plan["cell_id"],
                    "root_seed": int(plan["root_seed"]),
                    "rho": rho,
                    "tau": tau,
                    "candidate_hash": candidate_hash,
                    "kappa": float(item["policy"].kappa),
                    "reserve": float(item["policy"].reserve),
                    "reserve_quantile": float(item["policy"].reserve_quantile),
                    "selection_J": float(item["selection_J"]),
                    "selection_violation_count": int(
                        item["selection_violation_count"]
                    ),
                    "selection_violation_frequency": float(
                        item["selection_violation_frequency"]
                    ),
                    "selection_pointwise_upper": float(
                        item["selection_pointwise_upper"]
                    ),
                    "selection_screen_pass": bool(
                        item["selection_screen_pass"]
                    ),
                    "selected": bool(candidate_hash == selected_hash),
                })

        if selected is None:
            path_records.append({
                "protocol_id": config["protocol_id"],
                "cell_id": plan["cell_id"],
                "root_seed": int(plan["root_seed"]),
                "rho": rho,
                "tau": tau,
                "path": path,
                "selection_status": "NO_FEASIBLE_SELECTED_POLICY",
                "policy": None,
                "policy_hash": None,
                "fit_seed": int(plan["fit_seed"]),
                "selection_seed": int(plan["selection_seed"]),
                "confirmation_seed": int(plan["confirmation_seed"]),
                "risk_seed": int(plan["risk_seed"]),
                "fit_hash": fit_hash,
                "selection_hash": selection_hash,
                "raw_candidate_count": int(raw_candidate_count),
                "retained_candidate_count": int(len(scored)),
                "screen_pass_count": 0,
            })
            continue

        policy = selected["policy"]
        policy_data = _serialize_policy(policy)
        policy_hash = stable_object_hash(policy_data)
        fit_out = evaluate_policy_omega(
            fit_prepared[policy.kappa], policy, lam, omega=omega, cfg=cfg
        )
        fit_stats = _basic_stats(fit_out, lam, omega)
        selection_stats = _basic_stats(selected["selection_out"], lam, omega)
        if path == "hard_commitment_cap_raap":
            k_prefix = cfg.n_buyers
            prefix_sum = float(np.sum(policy.quota))
            oracle = validate_selected_hard_cap_policy(
                tables[path][policy.kappa], policy, lam, cfg
            )
        else:
            table = tables[path][policy.kappa]
            table_row = _row_for_policy(table, policy)
            k_prefix = int(table.k_eps[table_row])
            prefix_sum = float(np.sum(np.asarray(policy.quota)[:k_prefix]))
            oracle = None
        prefix_residual = max(0.0, prefix_sum - float(cfg.capacity))
        if prefix_residual > 1e-10:
            raise AssertionError(f"selected {path} policy violates its constraint")
        path_records.append({
            "protocol_id": config["protocol_id"],
            "cell_id": plan["cell_id"],
            "root_seed": int(plan["root_seed"]),
            "rho": rho,
            "tau": tau,
            "path": path,
            "selection_status": "SELECTED",
            "policy": policy_data,
            "policy_hash": policy_hash,
            "fit_seed": int(plan["fit_seed"]),
            "selection_seed": int(plan["selection_seed"]),
            "confirmation_seed": int(plan["confirmation_seed"]),
            "risk_seed": int(plan["risk_seed"]),
            "fit_hash": fit_hash,
            "selection_hash": selection_hash,
            "raw_candidate_count": int(raw_candidate_count),
            "retained_candidate_count": int(len(scored)),
            "screen_pass_count": int(sum(
                bool(item["selection_screen_pass"]) for item in scored
            )) if require_screen else int(len(scored)),
            "selected_k_prefix": int(k_prefix),
            "selected_prefix_sum": prefix_sum,
            "selected_constraint_residual": float(prefix_residual),
            "fit_stats": fit_stats,
            "selection_stats": selection_stats,
            "selection_violation_count": int(
                selected["selection_violation_count"]
            ),
            "selection_violation_frequency": float(
                selected["selection_violation_frequency"]
            ),
            "selection_pointwise_upper": float(
                selected["selection_pointwise_upper"]
            ),
            "selection_screen_pass": bool(selected["selection_screen_pass"]),
            "hard_cap_oracle": oracle,
        })

    return {
        "cell_id": plan["cell_id"],
        "root_seed": int(plan["root_seed"]),
        "rho": rho,
        "tau": tau,
        "fit_seed": int(plan["fit_seed"]),
        "selection_seed": int(plan["selection_seed"]),
        "confirmation_seed": int(plan["confirmation_seed"]),
        "risk_seed": int(plan["risk_seed"]),
        "fit_hash": fit_hash,
        "selection_hash": selection_hash,
        "policies": path_records,
        "screen_rows": screen_rows,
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
        gross_market = np.zeros(samples.markets, dtype=float)
        surplus_market = np.zeros(samples.markets, dtype=float)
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
            raise AssertionError("E2 buyer utility violates ex-post IR")
        aggregate_payment = per_market_payment_coefficients(
            prepare_markets(samples, cfg, policy.kappa, gamma), policy.reserve
        ) @ quota
        if not np.allclose(
            payment.sum(axis=1), aggregate_payment, atol=1e-10, rtol=1e-10
        ):
            raise AssertionError("E2 buyer payments do not reproduce revenue")
        gross_market = gross.sum(axis=1)
        surplus_market = surplus.sum(axis=1)

    objective = np.asarray(outcomes["objective"], dtype=float)
    exposure = np.asarray(outcomes["exposure"], dtype=float)
    excess = np.asarray(outcomes["exceedance"], dtype=float)
    transfer_free = surplus_market + objective
    target = gross_market - lam * exposure - omega * excess
    residual = float(np.max(np.abs(transfer_free - target)))
    if residual > 1e-9:
        raise AssertionError("E2 T=U+J identity failed")
    return {
        "U": float(surplus_market.mean()),
        "G": float(gross_market.mean()),
        "T": float(transfer_free.mean()),
        "transfer_identity_max_residual": residual,
    }


def _evaluate_scenario(
    scenario: dict,
    ready: dict,
    config: dict,
) -> tuple[list[dict], list[dict]]:
    cfg = _model_config(config)
    lam = float(config["lambda"])
    omega = float(config["omega"])
    gamma = float(config["gamma"])
    rho = float(scenario["rho"])
    tau = float(scenario["tau"])
    confirmation = sample_markets_common_shock(
        int(config["confirmation_markets"]), cfg, rho, tau,
        int(scenario["confirmation_seed"]),
    )
    risk_sample = sample_markets_common_shock(
        int(config["risk_markets"]), cfg, rho, tau,
        int(scenario["risk_seed"]),
    )
    confirmation_hash = streaming_market_hash(confirmation)
    risk_hash = streaming_market_hash(risk_sample)
    if confirmation_hash != str(ready["confirmation_hash"]):
        raise RuntimeError("economic confirmation hash changed after readiness")
    if risk_hash != str(ready["risk_hash"]):
        raise RuntimeError("risk-only hash changed after readiness")

    economic_rows = []
    risk_rows = []
    for record in scenario["policies"]:
        common = {
            "protocol_id": config["protocol_id"],
            "cell_id": scenario["cell_id"],
            "root_seed": int(scenario["root_seed"]),
            "rho": rho,
            "tau": tau,
            "path": record["path"],
            "selection_status": record["selection_status"],
            "policy_hash": record["policy_hash"],
            "confirmation_seed": int(scenario["confirmation_seed"]),
            "risk_seed": int(scenario["risk_seed"]),
            "confirmation_hash": confirmation_hash,
            "risk_hash": risk_hash,
        }
        if record["policy"] is None:
            economic_rows.append({**common, "evaluation_status": "UNAVAILABLE"})
            risk_rows.append({
                **common,
                "evaluation_status": "UNAVAILABLE",
                "family_member": record["path"] == "correlation_aware_raap",
            })
            continue

        policy = _deserialize_policy(record["policy"])
        prepared = prepare_markets(confirmation, cfg, policy.kappa, gamma)
        outcomes = evaluate_policy_omega(
            prepared, policy, lam, omega=omega, cfg=cfg
        )
        stats = _basic_stats(outcomes, lam, omega)
        buyer = _buyer_metrics(
            confirmation, cfg, gamma, policy, outcomes, lam, omega
        )
        admission = np.asarray(outcomes["admission_count"], dtype=float)
        loads = np.asarray(outcomes["realized_quota"], dtype=float)
        pooled_allowance = (
            float(loads.sum() / admission.sum())
            if float(admission.sum()) > 0.0 else 0.0
        )
        economic_rows.append({
            **common,
            "evaluation_status": "EVALUATED",
            "kappa": float(policy.kappa),
            "reserve": float(policy.reserve),
            "reserve_quantile": float(policy.reserve_quantile),
            "quota_vector": json.dumps(
                np.asarray(policy.quota).tolist(), separators=(",", ":")
            ),
            "quota_sum": float(np.sum(policy.quota)),
            "positive_service_levels": int(policy.quota_levels),
            "fit_J": float(record["fit_stats"]["J"]),
            "selection_J": float(record["selection_stats"]["J"]),
            "selection_violation_frequency": float(
                record["selection_violation_frequency"]
            ),
            "selection_pointwise_upper": float(
                record["selection_pointwise_upper"]
            ),
            "selection_screen_pass": bool(record["selection_screen_pass"]),
            "J": float(stats["J"]),
            "R": float(stats["R"]),
            "L": float(stats["L"]),
            "lambda_L": float(lam * stats["L"]),
            "O_C": float(stats["O_C"]),
            "omega_O_C": float(omega * stats["O_C"]),
            "U": float(buyer["U"]),
            "G": float(buyer["G"]),
            "T": float(buyer["T"]),
            "exceedance_frequency": float(stats["exceedance_frequency"]),
            "conditional_excess": float(stats["conditional_excess"]),
            "mean_admission_count": float(stats["mean_admission"]),
            "mean_total_commitment": float(stats["mean_commitment"]),
            "mean_allowance_per_admitted_buyer": pooled_allowance,
            "maximum_total_commitment": float(stats["max_commitment"]),
            "maximum_excess": float(stats["max_excess"]),
            "objective_identity_max_residual": float(
                stats["objective_identity_max_residual"]
            ),
            "transfer_identity_max_residual": float(
                buyer["transfer_identity_max_residual"]
            ),
        })

        behavior = score_rank_load_behavior(record["policy"])
        risk_load = realized_loads(
            risk_sample, cfg, behavior, gamma=gamma, liability_price=lam
        )
        risk_stats = exact_risk_record(
            risk_load,
            cfg.capacity,
            float(config["eps_report"]),
            pointwise_confidence=float(config["selection_confidence"]),
            familywise_alpha=float(config["familywise_alpha"]),
            family_size=int(config["family_size"]),
        )
        if record["path"] == "hard_commitment_cap_raap":
            if hard_cap_residual(np.asarray(policy.quota), cfg) > float(
                config["hard_cap_tolerance"]
            ):
                raise AssertionError("hard-cap policy residual is positive")
            if float(risk_stats["maximum_excess"]) != 0.0:
                raise AssertionError("hard cap produced risk-sample excess")
        risk_rows.append({
            **common,
            "evaluation_status": "EVALUATED",
            "family_member": record["path"] == "correlation_aware_raap",
            **risk_stats,
        })
    return economic_rows, risk_rows


def _summary(economic: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tau, path), group in risk.groupby(["tau", "path"], sort=True):
        evaluated = group[group["evaluation_status"] == "EVALUATED"]
        econ = economic[
            np.isclose(economic["tau"], float(tau))
            & (economic["path"] == path)
            & (economic["evaluation_status"] == "EVALUATED")
        ]
        rows.append({
            "tau": float(tau),
            "path": str(path),
            "targets": int(len(group)),
            "evaluated_targets": int(len(evaluated)),
            "pointwise_verified_targets": int(
                evaluated["pointwise_verified"].astype(bool).sum()
            ),
            "familywise_verified_targets": int(
                evaluated["familywise_verified"].astype(bool).sum()
            ),
            "mean_violation_frequency": float(
                evaluated["violation_frequency"].mean()
            ) if len(evaluated) else math.nan,
            "maximum_violation_frequency": float(
                evaluated["violation_frequency"].max()
            ) if len(evaluated) else math.nan,
            "maximum_pointwise_upper": float(
                evaluated["pointwise_upper"].max()
            ) if len(evaluated) else math.nan,
            "maximum_familywise_upper": float(
                evaluated["familywise_upper"].max()
            ) if len(evaluated) else math.nan,
            "mean_J": float(econ["J"].mean()) if len(econ) else math.nan,
            "mean_R": float(econ["R"].mean()) if len(econ) else math.nan,
            "mean_L": float(econ["L"].mean()) if len(econ) else math.nan,
            "mean_O_C": float(econ["O_C"].mean()) if len(econ) else math.nan,
        })
    return pd.DataFrame(rows).sort_values(["tau", "path"])


def _artifact_hashes(output: Path) -> dict[str, str]:
    names = [
        "failure_ledger.json",
        "selected_policies_pre_verification.json",
        "verification_ready_manifest.json",
        "sample_hashes.csv",
        "selection_screen.csv",
        "economic_results.csv",
        "risk_verification_results.csv",
        "correlation_aware_family_results.csv",
        "summary_by_path_tau.csv",
    ]
    return {name: _sha256(output / name) for name in names}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = _read_json(run_dir / "CONFIG.json")
    output = ROOT / str(config["output_directory"])
    activation = _validate_activation(run_dir, output)
    seed_plan = _validate_seed_plan(
        config, pd.read_csv(run_dir / "SEED_PLAN.csv")
    )
    started = time.monotonic()
    failure = {
        "protocol_id": config["protocol_id"],
        "created_at_utc": _utc_now(),
        "failures": [],
    }
    _write_json(output / "failure_ledger.json", failure)
    try:
        scenarios = []
        screen_rows = []
        sample_rows = []
        observed_hashes: set[str] = set()
        for index, plan in enumerate(seed_plan, start=1):
            scenario = _selection_task(plan, config)
            scenarios.append(scenario)
            screen_rows.extend(scenario["screen_rows"])
            for split, seed_field, hash_field in (
                ("fit", "fit_seed", "fit_hash"),
                ("selection", "selection_seed", "selection_hash"),
            ):
                value = str(scenario[hash_field])
                if value in observed_hashes:
                    raise RuntimeError("pre-freeze sample hash collision")
                observed_hashes.add(value)
                sample_rows.append({
                    "protocol_id": config["protocol_id"],
                    "cell_id": scenario["cell_id"],
                    "root_seed": scenario["root_seed"],
                    "rho": scenario["rho"],
                    "tau": scenario["tau"],
                    "split": split,
                    "seed": scenario[seed_field],
                    "sample_hash": value,
                })
            print(f"selection: completed {index}/40", flush=True)

        scenarios.sort(key=lambda item: (item["tau"], item["root_seed"]))
        all_policies = [
            record for scenario in scenarios for record in scenario["policies"]
        ]
        if len(all_policies) != 120:
            raise RuntimeError("E2 did not freeze 120 path records")
        selected_file = {
            "protocol_id": config["protocol_id"],
            "frozen_at_utc": _utc_now(),
            "post_freeze_samples_generated": False,
            "post_freeze_outcomes_evaluated": False,
            "scenarios": scenarios,
        }
        selected_path = output / "selected_policies_pre_verification.json"
        _write_json(selected_path, selected_file)
        selected_sha = _sha256(selected_path)
        pd.DataFrame(screen_rows).sort_values([
            "tau", "root_seed", "kappa", "reserve_quantile"
        ]).to_csv(output / "selection_screen.csv", index=False)

        ready_records = []
        cfg = _model_config(config)
        for scenario in scenarios:
            confirmation = sample_markets_common_shock(
                int(config["confirmation_markets"]), cfg,
                float(scenario["rho"]), float(scenario["tau"]),
                int(scenario["confirmation_seed"]),
            )
            risk_sample = sample_markets_common_shock(
                int(config["risk_markets"]), cfg,
                float(scenario["rho"]), float(scenario["tau"]),
                int(scenario["risk_seed"]),
            )
            confirmation_hash = streaming_market_hash(confirmation)
            risk_hash = streaming_market_hash(risk_sample)
            for value in (confirmation_hash, risk_hash):
                if value in observed_hashes:
                    raise RuntimeError("post-freeze sample hash collision")
                observed_hashes.add(value)
            ready_records.append({
                "cell_id": scenario["cell_id"],
                "root_seed": scenario["root_seed"],
                "rho": scenario["rho"],
                "tau": scenario["tau"],
                "confirmation_seed": scenario["confirmation_seed"],
                "confirmation_hash": confirmation_hash,
                "risk_seed": scenario["risk_seed"],
                "risk_hash": risk_hash,
            })
            sample_rows.extend([
                {
                    "protocol_id": config["protocol_id"],
                    "cell_id": scenario["cell_id"],
                    "root_seed": scenario["root_seed"],
                    "rho": scenario["rho"],
                    "tau": scenario["tau"],
                    "split": "economic_confirmation",
                    "seed": scenario["confirmation_seed"],
                    "sample_hash": confirmation_hash,
                },
                {
                    "protocol_id": config["protocol_id"],
                    "cell_id": scenario["cell_id"],
                    "root_seed": scenario["root_seed"],
                    "rho": scenario["rho"],
                    "tau": scenario["tau"],
                    "split": "risk_only_verification",
                    "seed": scenario["risk_seed"],
                    "sample_hash": risk_hash,
                },
            ])
        ready = {
            "protocol_id": config["protocol_id"],
            "selected_policy_file_sha256": selected_sha,
            "ready_at_utc": _utc_now(),
            "post_freeze_outcomes_evaluated": False,
            "records": ready_records,
        }
        ready_path = output / "verification_ready_manifest.json"
        _write_json(ready_path, ready)
        pd.DataFrame(sample_rows).sort_values([
            "tau", "root_seed", "split"
        ]).to_csv(output / "sample_hashes.csv", index=False)

        ready_by_key = {
            (record["cell_id"], int(record["root_seed"])): record
            for record in ready_records
        }
        economic_rows = []
        risk_rows = []
        for index, scenario in enumerate(scenarios, start=1):
            key = (scenario["cell_id"], int(scenario["root_seed"]))
            econ, risk = _evaluate_scenario(
                scenario, ready_by_key[key], config
            )
            economic_rows.extend(econ)
            risk_rows.extend(risk)
            print(f"post-freeze evaluation: completed {index}/40", flush=True)

        economic = pd.DataFrame(economic_rows).sort_values([
            "tau", "root_seed", "path"
        ])
        risk = pd.DataFrame(risk_rows).sort_values([
            "tau", "root_seed", "path"
        ])
        economic.to_csv(output / "economic_results.csv", index=False)
        risk.to_csv(output / "risk_verification_results.csv", index=False)
        family = risk[risk["path"] == "correlation_aware_raap"].copy()
        family.to_csv(
            output / "correlation_aware_family_results.csv", index=False
        )
        _summary(economic, risk).to_csv(
            output / "summary_by_path_tau.csv", index=False
        )

        evaluated_family = family[family["evaluation_status"] == "EVALUATED"]
        family_passed = int(
            evaluated_family["familywise_verified"].astype(bool).sum()
        )
        family_claim = (
            "FULL_FAMILY_VERIFIED"
            if len(evaluated_family) == 40 and family_passed == 40
            else "FAMILY_NOT_VERIFIED"
        )
        hard = risk[
            (risk["path"] == "hard_commitment_cap_raap")
            & (risk["evaluation_status"] == "EVALUATED")
        ]
        if len(hard) != 40 or float(hard["maximum_excess"].max()) != 0.0:
            raise AssertionError("hard-cap structural risk control failed")
        manifest = {
            "protocol_id": config["protocol_id"],
            "status": "E2_COMPLETE",
            "family_claim_status": family_claim,
            "started_at_utc": activation["activated_at_utc"],
            "completed_at_utc": _utc_now(),
            "wall_time_seconds": float(time.monotonic() - started),
            "workers": int(config["workers"]),
            "scenario_roots": len(scenarios),
            "selected_policy_records": len(all_policies),
            "selected_correlation_aware_policies": int(sum(
                record["path"] == "correlation_aware_raap"
                and record["selection_status"] == "SELECTED"
                for record in all_policies
            )),
            "sample_hash_rows": len(sample_rows),
            "unique_sample_hashes": len(observed_hashes),
            "economic_result_rows": len(economic),
            "risk_result_rows": len(risk),
            "correlation_aware_targets": len(family),
            "correlation_aware_evaluated_targets": len(evaluated_family),
            "correlation_aware_pointwise_passed": int(
                evaluated_family["pointwise_verified"].astype(bool).sum()
            ),
            "correlation_aware_familywise_passed": family_passed,
            "independence_familywise_passed": int(risk[
                (risk["path"] == "independence_calibrated_raap")
                & (risk["evaluation_status"] == "EVALUATED")
            ]["familywise_verified"].astype(bool).sum()),
            "hard_cap_maximum_risk_excess": float(
                hard["maximum_excess"].max()
            ),
            "maximum_provider_identity_residual": float(
                economic.loc[
                    economic["evaluation_status"] == "EVALUATED",
                    "objective_identity_max_residual",
                ].max()
            ),
            "maximum_transfer_identity_residual": float(
                economic.loc[
                    economic["evaluation_status"] == "EVALUATED",
                    "transfer_identity_max_residual",
                ].max()
            ),
            "selected_policy_file_sha256": selected_sha,
            "verification_ready_manifest_sha256": _sha256(ready_path),
            "artifact_sha256": _artifact_hashes(output),
        }
        _write_json(output / "run_manifest.json", manifest)
    except BaseException as exc:
        failure["failures"].append({
            "failed_at_utc": _utc_now(),
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })
        _write_json(output / "failure_ledger.json", failure)
        raise


if __name__ == "__main__":
    main()
