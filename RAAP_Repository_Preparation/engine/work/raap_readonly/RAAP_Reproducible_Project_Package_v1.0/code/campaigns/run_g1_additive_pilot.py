"""Low-cost integration pilot for the exposure-subtracted policy.

The pilot uses dedicated non-production root seeds and is never reused for
formal confirmation or family-wise verification. It checks code integration,
selection chronology, objective identities, and the predeclared eta-boundary
trigger without supplying manuscript evidence.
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
from ecr_raap.optimize_omega import (
    OmegaPolicy,
    candidates_for_table_omega,
    estimate_coefficients_omega,
    evaluate_policy_omega,
    select_on_holdout_omega,
    top_candidates_omega,
)
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import make_market_splits


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row_for_reserve(table, reserve: float) -> int | None:
    if not np.isfinite(reserve):
        return None
    exact = np.flatnonzero(table.reserve == float(reserve))
    if exact.size:
        return int(exact[0])
    close = np.flatnonzero(
        np.isclose(table.reserve, float(reserve), atol=0.0, rtol=1e-14)
    )
    if close.size != 1:
        raise RuntimeError(f"cannot map reserve {reserve} to coefficient row")
    return int(close[0])


def _policy_json(policy) -> dict:
    outer_name = "eta" if isinstance(policy, ExposureSubtractedPolicy) else "kappa"
    outer_value = policy.eta if outer_name == "eta" else policy.kappa
    return {
        "policy_class": policy.policy_class,
        outer_name: float(outer_value),
        "theta": float(policy.theta) if hasattr(policy, "theta") else None,
        "reserve": float(policy.reserve),
        "reserve_quantile": float(policy.reserve_quantile),
        "quota": [float(x) for x in np.asarray(policy.quota, dtype=float)],
        "quota_levels": int(policy.quota_levels),
        "positive_upgrades": int(policy.positive_upgrades),
        "no_trade": bool(policy.no_trade),
        "fit_objective": float(policy.fit_objective),
    }


def _stats(out: dict[str, np.ndarray], cfg: ModelConfig, lam: float, omega: float) -> dict:
    revenue = np.asarray(out["revenue"], dtype=float)
    exposure = np.asarray(out["exposure"], dtype=float)
    objective = np.asarray(out["objective"], dtype=float)
    realized = np.asarray(out["realized_quota"], dtype=float)
    excess = np.asarray(out["exceedance"], dtype=float)
    indicator = np.asarray(out["exceedance_indicator"], dtype=float)
    residual = objective - (revenue - lam * exposure - omega * excess)
    return {
        "J": float(objective.mean()),
        "R": float(revenue.mean()),
        "L": float(exposure.mean()),
        "lambda_L": float(lam * exposure.mean()),
        "O": float(excess.mean()),
        "omega_O": float(omega * excess.mean()),
        "admission_count": float(np.asarray(out["admission_count"]).mean()),
        "exceedance_frequency": float(indicator.mean()),
        "mean_realized_quota": float(realized.mean()),
        "objective_identity_max_residual": float(np.max(np.abs(residual))),
    }


def _select_raap(
    split,
    cfg: ModelConfig,
    search: SearchConfig,
    kappas: tuple[float, ...],
    gamma: float,
    lam: float,
    omega: float,
):
    fit_prepared = {
        kappa: prepare_markets(split.fit, cfg, kappa, gamma) for kappa in kappas
    }
    hold_prepared = {
        kappa: prepare_markets(split.holdout, cfg, kappa, gamma) for kappa in kappas
    }
    confirm_prepared = {
        kappa: prepare_markets(split.confirm, cfg, kappa, gamma) for kappa in kappas
    }
    tables = {
        kappa: estimate_coefficients_omega(
            fit_prepared[kappa], search, sla=MARGIN_ONLY
        ) for kappa in kappas
    }
    finalists: list[OmegaPolicy] = []
    for kappa in kappas:
        candidates = candidates_for_table_omega(
            tables[kappa], kappa, lam, cfg, True, "RAAP", omega=omega
        )
        selected, _ = select_on_holdout_omega(
            top_candidates_omega(candidates, search.top_reserves_per_kappa),
            hold_prepared,
            lam,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=0.0,
        )
        finalists.append(selected)
    selected, holdout = select_on_holdout_omega(
        finalists,
        hold_prepared,
        lam,
        omega=omega,
        cfg=cfg,
        tolerance_fraction=0.0,
    )
    return selected, holdout, fit_prepared, confirm_prepared, tables


def _select_additive(
    split,
    cfg: ModelConfig,
    search: SearchConfig,
    etas: tuple[float, ...],
    gamma: float,
    lam: float,
    omega: float,
):
    fit_prepared = {
        eta: prepare_exposure_subtracted_markets(
            split.fit, cfg, eta, lam, gamma
        ) for eta in etas
    }
    hold_prepared = {
        eta: prepare_exposure_subtracted_markets(
            split.holdout, cfg, eta, lam, gamma
        ) for eta in etas
    }
    confirm_prepared = {
        eta: prepare_exposure_subtracted_markets(
            split.confirm, cfg, eta, lam, gamma
        ) for eta in etas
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
            hold_prepared,
            lam,
            omega=omega,
            cfg=cfg,
            tolerance_fraction=0.0,
        )
        finalists.append(selected)
    selected, holdout = select_exposure_subtracted_on_holdout(
        finalists,
        hold_prepared,
        lam,
        omega=omega,
        cfg=cfg,
        tolerance_fraction=0.0,
    )
    return selected, holdout, fit_prepared, confirm_prepared, tables


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "successor" / "g1_additive_pilot.json",
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg_json = _read_json(config_path)
    output = ROOT / cfg_json["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite nonempty pilot directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    model = ModelConfig(capacity=float(cfg_json["capacity"]))
    reserve = cfg_json["reserve_grid"]
    search = SearchConfig(
        kappa_min=float(cfg_json["kappa_grid"]["minimum"]),
        kappa_max=float(cfg_json["kappa_grid"]["maximum"]),
        kappa_points=int(cfg_json["kappa_grid"]["points"]),
        reserve_points=int(reserve["points"]),
        reserve_quantile_upper=float(reserve["quantile_upper"]),
        top_reserves_per_kappa=int(reserve["top_per_outer_coordinate"]),
        near_optimal_tolerance=0.0,
    )
    kappas = tuple(float(x) for x in np.linspace(
        cfg_json["kappa_grid"]["minimum"],
        cfg_json["kappa_grid"]["maximum"],
        cfg_json["kappa_grid"]["points"],
    ))
    etas = tuple(float(x) for x in np.linspace(
        cfg_json["eta_grid"]["minimum"],
        cfg_json["eta_grid"]["maximum"],
        cfg_json["eta_grid"]["points"],
    ))
    gamma = float(cfg_json["gamma"])
    lam = float(cfg_json["lambda"])
    omega = float(cfg_json["omega"])
    rows: list[dict] = []
    policies: list[dict] = []

    for root_seed in cfg_json["root_seeds"]:
        for rho in cfg_json["rho"]:
            split = make_market_splits(
                int(root_seed),
                model,
                float(rho),
                int(cfg_json["fit_markets"]),
                int(cfg_json["selection_markets"]),
                int(cfg_json["confirmation_markets"]),
            )
            raap, raap_hold, raap_fit, raap_confirm, raap_tables = _select_raap(
                split, model, search, kappas, gamma, lam, omega
            )
            additive, additive_hold, additive_fit, additive_confirm, additive_tables = _select_additive(
                split, model, search, etas, gamma, lam, omega
            )

            cell = {
                "root_seed": int(root_seed),
                "rho": float(rho),
                "fit_hash": split.fit_hash,
                "selection_hash": split.holdout_hash,
                "confirmation_hash": split.confirm_hash,
            }
            policies.extend([
                {**cell, **_policy_json(raap)},
                {**cell, **_policy_json(additive)},
            ])
            # Freeze selected pilot policies on disk before confirmation evaluation.
            with (output / "selected_policies_pre_confirmation.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(policies, handle, indent=2, sort_keys=True)

            for policy, holdout, fit_prepared, confirm_prepared, tables in (
                (raap, raap_hold, raap_fit, raap_confirm, raap_tables),
                (additive, additive_hold, additive_fit, additive_confirm, additive_tables),
            ):
                if isinstance(policy, ExposureSubtractedPolicy):
                    fit_out = evaluate_exposure_subtracted_policy(
                        fit_prepared[policy.eta], policy, lam, omega=omega, cfg=model
                    )
                    confirm_out = evaluate_exposure_subtracted_policy(
                        confirm_prepared[policy.eta], policy, lam, omega=omega, cfg=model
                    )
                    table = tables[policy.eta]
                    outer = {"eta": policy.eta, "theta": policy.theta, "kappa": np.nan}
                else:
                    fit_out = evaluate_policy_omega(
                        fit_prepared[policy.kappa], policy, lam, omega=omega, cfg=model
                    )
                    confirm_out = evaluate_policy_omega(
                        confirm_prepared[policy.kappa], policy, lam, omega=omega, cfg=model
                    )
                    table = tables[policy.kappa]
                    outer = {"eta": np.nan, "theta": np.nan, "kappa": policy.kappa}
                table_row = _row_for_reserve(table, policy.reserve)
                base = {
                    **cell,
                    "mechanism": policy.policy_class,
                    **outer,
                    "reserve": float(policy.reserve),
                    "reserve_quantile": float(policy.reserve_quantile),
                    "k_eps": 0 if table_row is None else int(table.k_eps[table_row]),
                    "quota_levels": int(policy.quota_levels),
                    "positive_upgrades": int(policy.positive_upgrades),
                    "quota_vector": json.dumps([
                        float(x) for x in np.asarray(policy.quota, dtype=float)
                    ]),
                }
                for prefix, outcomes in (
                    ("fit", fit_out),
                    ("selection", holdout),
                    ("confirmation", confirm_out),
                ):
                    for key, value in _stats(outcomes, model, lam, omega).items():
                        base[f"{prefix}_{key}"] = value
                rows.append(base)

    frame = pd.DataFrame(rows).sort_values(["rho", "root_seed", "mechanism"])
    frame.to_csv(output / "pilot_seed_policy_results.csv", index=False, float_format="%.17g")
    eta_rows = frame[frame["mechanism"] == "exposure_subtracted"]
    eta_upper = float(cfg_json["eta_grid"]["maximum"])
    hit_fraction = float(np.mean(np.isclose(eta_rows["eta"], eta_upper)))
    max_residual = float(frame.filter(regex="objective_identity_max_residual$").max().max())
    summary = {
        "status": "PASS" if max_residual <= 1e-10 else "FAIL",
        "stage": cfg_json["stage"],
        "cells": int(len(eta_rows)),
        "eta_upper": eta_upper,
        "eta_upper_boundary_hit_fraction": hit_fraction,
        "eta_expansion_trigger": float(
            cfg_json["eta_grid"]["upper_boundary_hit_fraction_trigger"]
        ),
        "eta_expansion_required_before_formal_run": bool(
            hit_fraction
            > float(cfg_json["eta_grid"]["upper_boundary_hit_fraction_trigger"])
        ),
        "objective_identity_max_residual": max_residual,
        "config_sha256": _sha256(config_path),
        "selected_policy_file_written_before_confirmation": True,
        "manuscript_reporting_allowed": False,
    }
    with (output / "pilot_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    receipt = {
        "started_utc": started.isoformat(),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path.relative_to(ROOT)),
        "config_sha256": _sha256(config_path),
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "status": summary["status"],
    }
    with (output / "run_receipt.json").open("w", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
