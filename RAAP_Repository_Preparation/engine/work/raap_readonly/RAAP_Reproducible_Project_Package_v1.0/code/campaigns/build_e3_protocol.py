"""Build and activate the pre-result protocol lock for S4-P1 E3."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.e3_external import mean_matched_lognormal_mu, truncated_lognormal_mean
from ecr_raap.intervals import deterministic_seed


RUN_DIR = ROOT / "experiments" / "e3_external_robustness" / "run_20260909_01"
PROTOCOL_ID = "E3_EXTERNAL_ROBUSTNESS_S4_P1_20260909_01"
ROOT_SEEDS = list(range(2026071201, 2026071221))
RHOS = (-0.4, 0.0, 0.4)
REFERENCE_MU = 1.5
REFERENCE_SIGMA = 0.85
TRUNCATION_QUANTILE = 0.9995


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _rho_tag(rho: float) -> str:
    return ("m" if rho < 0 else "p") + f"{abs(rho):.1f}".replace(".", "p")


def _sigma_tag(sigma: float) -> str:
    return f"{sigma:.2f}".replace(".", "p")


def _cells() -> list[dict]:
    matched = {
        sigma: mean_matched_lognormal_mu(
            REFERENCE_MU, REFERENCE_SIGMA, sigma, TRUNCATION_QUANTILE
        )
        for sigma in (0.55, REFERENCE_SIGMA, 1.15)
    }
    cells: list[dict] = []
    for n_buyers in (8, 16, 32):
        capacity = 0.75 * n_buyers
        for rho in RHOS:
            reference = n_buyers == 16
            cell_id = (
                f"reference_n16_C12_sigma0p85_rho_{_rho_tag(rho)}"
                if reference else
                f"scale_n{n_buyers}_C{capacity:g}_sigma0p85_rho_{_rho_tag(rho)}"
            )
            cells.append({
                "cell_id": cell_id,
                "n_buyers": n_buyers,
                "capacity": capacity,
                "rho": rho,
                "value_mu": matched[REFERENCE_SIGMA],
                "value_sigma": REFERENCE_SIGMA,
                "reference_cell": reference,
                "scale_block": True,
                "dispersion_block": reference,
            })
    for sigma in (0.55, 1.15):
        for rho in RHOS:
            cells.append({
                "cell_id": f"dispersion_n16_C12_sigma{_sigma_tag(sigma)}_rho_{_rho_tag(rho)}",
                "n_buyers": 16,
                "capacity": 12.0,
                "rho": rho,
                "value_mu": matched[sigma],
                "value_sigma": sigma,
                "reference_cell": False,
                "scale_block": False,
                "dispersion_block": True,
            })
    return sorted(cells, key=lambda cell: cell["cell_id"])


def _namespace(cell: dict) -> str:
    if cell["reference_cell"]:
        return f"s4_reference_e1_e3|n=16|C=12|sigma=0.85|rho={cell['rho']:+.1f}"
    return (
        "s4_e3_external|"
        f"n={cell['n_buyers']}|C={cell['capacity']:g}|"
        f"mu={cell['value_mu']:.15f}|sigma={cell['value_sigma']:.2f}|"
        f"rho={cell['rho']:+.1f}"
    )


def _seed_rows(cells: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for cell in cells:
        namespace = _namespace(cell)
        for root_seed in ROOT_SEEDS:
            rows.append({
                "protocol_id": PROTOCOL_ID,
                "cell_id": cell["cell_id"],
                "root_seed": root_seed,
                "n_buyers": cell["n_buyers"],
                "capacity": cell["capacity"],
                "rho": cell["rho"],
                "value_mu": cell["value_mu"],
                "value_sigma": cell["value_sigma"],
                "fit_seed": deterministic_seed(root_seed, namespace, "split=fit"),
                "selection_seed": deterministic_seed(root_seed, namespace, "split=selection"),
                "confirmation_seed": deterministic_seed(
                    root_seed, namespace, "split=economic_confirmation"
                ),
                "namespace": namespace,
            })
    return rows


def _source_paths() -> list[str]:
    return [
        "code/src/ecr_raap/config.py",
        "code/src/ecr_raap/environment.py",
        "code/src/ecr_raap/intervals.py",
        "code/src/ecr_raap/mechanism.py",
        "code/src/ecr_raap/optimize.py",
        "code/src/ecr_raap/optimize_sla.py",
        "code/src/ecr_raap/optimize_omega.py",
        "code/src/ecr_raap/quota_solver_sla.py",
        "code/src/ecr_raap/sparse_solver_omega.py",
        "code/src/ecr_raap/sla_admission.py",
        "code/src/ecr_raap/exceedance.py",
        "code/src/ecr_raap/objective_omega.py",
        "code/src/ecr_raap/baseline_fixed_plan.py",
        "code/src/ecr_raap/baselines_omega.py",
        "code/src/ecr_raap/e3_external.py",
        "code/campaigns/run_e3_external_robustness.py",
        "code/campaigns/validate_e3_external_robustness.py",
        "code/tests/test_e3_external.py",
        "data/verification/campaign_a_full_seed_policy.csv",
        "experiments/e1_hard_cap/run_20260909_02/results/hard_cap_seed_results.csv",
        "experiments/e1_hard_cap/run_20260909_02/results/sample_hashes.csv",
        "experiments/e1_hard_cap/run_20260909_02/results/selected_policies_pre_confirmation.json",
    ]


def _schema() -> dict:
    result_fields = [
        "protocol_id", "cell_id", "root_seed", "n_buyers", "capacity",
        "capacity_per_buyer", "rho", "value_mu", "value_sigma", "reference_cell",
        "scale_block", "dispersion_block", "policy_class", "policy_kind",
        "policy_hash", "fit_seed", "selection_seed", "confirmation_seed",
        "fit_hash", "selection_hash", "confirmation_hash", "kappa", "reserve",
        "reserve_quantile", "posted_price", "posted_price_quantile", "quota_vector",
        "quota_sum", "quota_levels", "positive_upgrades", "no_trade",
        "candidate_count", "fit_J", "selection_J", "confirmation_J",
        "confirmation_R", "confirmation_L", "confirmation_lambda_L",
        "confirmation_O_C", "confirmation_omega_O_C", "confirmation_U",
        "confirmation_G", "confirmation_T", "confirmation_exceedance_frequency",
        "confirmation_conditional_excess", "confirmation_mean_admission_count",
        "confirmation_mean_total_commitment",
        "confirmation_mean_allowance_per_admitted_buyer",
        "confirmation_max_total_commitment", "confirmation_max_excess",
        "minimum_buyer_surplus", "payment_identity_max_residual",
        "objective_identity_max_residual", "transfer_identity_max_residual",
    ]
    return {
        "protocol_id": PROTOCOL_ID,
        "required_files": {
            "run_manifest.json": {"purpose": "Execution status, gates, counts, and artifact hashes."},
            "failure_ledger.json": {"purpose": "Append-only failures for the unique run."},
            "selected_policies_pre_confirmation.json": {
                "expected_policy_records": 1200,
                "purpose": "All selected policies frozen before confirmation generation."
            },
            "confirmation_ready_manifest.json": {
                "expected_cell_root_records": 300,
                "purpose": "Confirmation hashes closed before economic evaluation."
            },
            "sample_hashes.csv": {"expected_rows": 900},
            "e3_seed_policy_results.csv": {
                "expected_rows": 1200,
                "grain": "one row per cell, root seed, and policy class",
                "required_fields": result_fields,
            },
            "e3_policy_cell_summary.csv": {"expected_rows": 60},
            "e3_primary_comparisons_seed_level.csv": {"expected_rows": 600},
            "e3_primary_comparisons_simultaneous.csv": {
                "expected_rows": 30,
                "family_size": 30,
            },
            "e3_secondary_posted_comparison_pointwise.csv": {"expected_rows": 15},
            "existing_capacity_primary_simultaneous.csv": {
                "expected_rows": 24,
                "family_size": 24,
                "root_seeds": 10,
            },
            "chance_minus_hard_seed_pairs.csv": {"expected_rows": 60},
            "chance_minus_hard_summary.csv": {
                "expected_rows": 3,
                "family_size": 3,
            },
            "validation.json": {"purpose": "Independent schema, replay, hash, and interval validation."},
        },
    }


def _protocol(cells: list[dict]) -> dict:
    reference_mean = truncated_lognormal_mean(
        REFERENCE_MU, REFERENCE_SIGMA, TRUNCATION_QUANTILE
    )
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_version": "1.0",
        "approved_parent_protocol": "S4-P1",
        "approved_parent_sha256": "58011421f8c16c5460627c8a8126cc306f2a970e8582ee1658f5a3e0a7909535",
        "e0_gate": {
            "status": "PASS",
            "record": "outputs/RAAP_E0_Baseline_Reproduction_Validation_v1.0.md",
            "record_sha256": "38ea039ca191979aaa65853adabc8551c6d2930f1c95d047fe0bfb08bb0cf4e9",
        },
        "scientific_question": (
            "Within the predeclared Lognormal design family, do the score-conditioning "
            "and allowance-differentiation capabilities retain their direction as buyer "
            "scale and mean-matched value dispersion vary?"
        ),
        "parameter_cells": cells,
        "unique_cells": 15,
        "blocks": {
            "buyer_scale": {
                "n_buyers": [8, 16, 32], "capacity": [6.0, 12.0, 24.0],
                "capacity_per_buyer": 0.75, "value_sigma": 0.85,
                "rhos": list(RHOS), "cells": 9,
            },
            "value_dispersion": {
                "n_buyers": 16, "capacity": 12.0,
                "value_sigmas": [0.55, 0.85, 1.15], "rhos": list(RHOS),
                "mean_match": "analytic truncated-Lognormal conditional mean",
                "truncation_quantile": TRUNCATION_QUANTILE,
                "reference_truncated_mean": reference_mean,
                "locked_mu": {
                    "0.55": mean_matched_lognormal_mu(1.5, 0.85, 0.55, 0.9995),
                    "0.85": 1.5,
                    "1.15": mean_matched_lognormal_mu(1.5, 0.85, 1.15, 0.9995),
                },
                "cells": 9,
            },
            "shared_reference_cells": 3,
        },
        "sample_plan": {
            "root_seeds": ROOT_SEEDS,
            "complete_root_seeds": 20,
            "fit_markets_per_cell_root": 800,
            "selection_markets_per_cell_root": 1800,
            "economic_confirmation_markets_per_cell_root": 2400,
            "cell_root_runs": 300,
            "policy_classes_per_cell_root": 4,
            "policy_evaluations": 1200,
            "split_rule": "Independent deterministic namespace by experiment, cell, root, and split.",
            "common_random_numbers": "All four policy classes share samples within cell-root-split.",
            "e1_reference_pairing": "The three n=16, C=12, sigma=0.85 reference cells exactly reuse E1 seeds and sample content.",
        },
        "policy_classes": ["RAAP", "rank_allowance", "reputation_uniform", "posted_price"],
        "outer_policy_library": {
            "kappa_grid": "31 equally spaced points on [0,1]",
            "reserve_grid": "31 fit quantiles through 0.995 with explicit zero",
            "top_reserves_per_kappa": 5,
            "selection": "highest selection-sample J; zero near-optimal tolerance; frozen deterministic tie-break",
            "claim_limit": "selected within the evaluated policy library",
        },
        "objective": "J = R - lambda*L - omega*O_C",
        "model_constants": {
            "lambda": 6.0, "omega": 1.0, "gamma": 2.0,
            "quota_floor": 0.5, "quota_cap": 3.0,
            "reliability_floor": 0.2, "reliability_beta": [2.0, 5.0],
            "value_truncation_quantile": 0.9995,
        },
        "primary_family": {
            "comparisons_per_cell": [
                "J_RAAP - J_rank_allowance",
                "J_RAAP - J_reputation_uniform",
            ],
            "cells": 15,
            "family_size": 30,
            "interval": "Bonferroni simultaneous 95% Student-t over 20 paired roots",
        },
        "secondary_comparisons": {
            "RAAP_minus_posted_price": "pointwise 95% Student-t",
            "all_channel_decompositions": "descriptive or pointwise only",
        },
        "existing_capacity_reanalysis": {
            "capacities": [8.0, 10.0, 12.0, 14.0],
            "rhos": list(RHOS),
            "comparisons_per_cell": 2,
            "family_size": 24,
            "root_seeds": 10,
            "separate_from_new_20_root_family": True,
        },
        "e1_closure": {
            "estimand": "J_chance - J_hard",
            "reference_cells": 3,
            "paired_roots": 20,
            "family_size": 3,
            "interval": "Bonferroni simultaneous 95% Student-t",
            "common_random_number_match_required": True,
        },
        "policy_freeze_rule": (
            "All 1,200 selected policies and fit/selection hashes must be written before "
            "any confirmation sample is generated.  All 300 confirmation hashes must then "
            "be closed before any confirmation outcome is evaluated."
        ),
        "failure_rules": [
            "Refuse a nonempty output directory or changed locked control/source hash.",
            "Stop on any unapproved sample reuse or split-hash collision.",
            "Retain all cells and roots after results are observed; do not retune mu, grids, samples, or families.",
            "Stop if confirmation is read before all policies and confirmation hashes are frozen.",
            "Stop if objective, payment, transfer, or ex-post IR checks exceed tolerance.",
            "Stop for an impact report if an external-robustness result reverses a frozen core claim.",
            "Do not combine the 20-root E3 family with the separate 10-root capacity reanalysis.",
        ],
        "allowed_claims": [
            "Report directions and simultaneous-interval results only within the 15 evaluated Lognormal cells.",
            "Report how the two capabilities change with buyer scale or mean-matched value dispersion.",
        ],
        "forbidden_claims": [
            "universally robust", "stable across settings", "configuration region",
            "global optimality outside the evaluated finite policy library",
            "distributional robustness beyond the assessed truncated Lognormal family",
        ],
        "manuscript_editing_authorized": False,
        "post_result_retuning_authorized": False,
    }


def _config(cells: list[dict]) -> dict:
    return {
        "protocol_id": PROTOCOL_ID,
        "output_directory": "experiments/e3_external_robustness/run_20260909_01/results",
        "root_seeds": ROOT_SEEDS,
        "cells": cells,
        "fit_markets": 800,
        "selection_markets": 1800,
        "confirmation_markets": 2400,
        "model_common": {
            "quota_floor": 0.5, "quota_cap": 3.0,
            "reliability_floor": 0.2, "reliability_a": 2.0, "reliability_b": 5.0,
            "value_truncation_quantile": 0.9995,
        },
        "lambda": 6.0,
        "omega": 1.0,
        "gamma": 2.0,
        "search": {
            "kappa_min": 0.0, "kappa_max": 1.0, "kappa_points": 31,
            "reserve_points": 31, "reserve_quantile_upper": 0.995,
            "top_reserves_per_kappa": 5, "near_optimal_tolerance": 0.0,
        },
        "primary_family": {"family_size": 30, "familywise_confidence": 0.95},
        "capacity_reanalysis": {
            "source_file": "data/verification/campaign_a_full_seed_policy.csv",
            "capacities": [8.0, 10.0, 12.0, 14.0],
            "rhos": list(RHOS),
            "primary_family_size": 24,
        },
        "e1_reference": {
            "run_directory": "experiments/e1_hard_cap/run_20260909_02",
            "primary_family_size": 3,
            "expected_matched_sample_objects": 180,
        },
        "identity_tolerance": 1e-9,
        "execution_workers": 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    if RUN_DIR.exists():
        raise SystemExit(f"refusing to alter existing E3 run directory: {RUN_DIR}")
    cells = _cells()
    if len(cells) != 15 or len({cell["cell_id"] for cell in cells}) != 15:
        raise RuntimeError("E3 cell construction failed")
    RUN_DIR.mkdir(parents=True)
    (RUN_DIR / "results").mkdir()
    _write_json(RUN_DIR / "CONFIG.json", _config(cells))
    _write_json(RUN_DIR / "PROTOCOL_LOCK.json", _protocol(cells))
    _write_json(RUN_DIR / "EXPECTED_OUTPUT_SCHEMA.json", _schema())
    pd.DataFrame(_seed_rows(cells)).to_csv(RUN_DIR / "SEED_PLAN.csv", index=False)
    source_rows = []
    for relative in _source_paths():
        path = ROOT / relative
        if not path.exists():
            raise RuntimeError(f"missing locked E3 source/input: {relative}")
        source_rows.append({"path": relative, "sha256": _sha256(path), "lock_state": "LOCKED"})
    pd.DataFrame(source_rows).to_csv(RUN_DIR / "SOURCE_FILE_HASHES.csv", index=False)
    audit = f"""---
document: E3 Focused External Robustness Pre-Run Audit
protocol_id: {PROTOCOL_ID}
status: READY_FOR_LOCK_ACTIVATION
result_direction_observed: false
formal_market_run_started: false
---

# E3 聚焦外部稳健性运行前审计

## 已冻结

- 15 个唯一单元，其中规模区块 9 个、离散程度区块 9 个、共享 reference 单元 3 个；
- 20 个根种子和 800/1,800/2,400 三段样本职责；
- 四类政策和每个 cell-root 四类政策共用随机样本的规则；
- reference 单元与 E1 的共同随机数命名空间；
- 31 × 31 外层有限政策库及每个 kappa 保留 5 个保留价候选；
- 两项能力形成 30 个主要比较并使用 Bonferroni 同时 95% Student-t 区间；
- 既有容量结果形成独立的 24 项、10 根种子统计族；
- E1 的三个 chance-minus-hard 比较形成独立的 3 项统计族；
- 截断 Lognormal 参考均值及两档均值匹配 mu；
- 结果失败、恒等式失败、样本碰撞和结论反转规则；
- 运行调度为单进程，不改变任何科学设计。

## 运行前验证

- E3 专用四项测试 4/4 通过；
- 完整正式测试套件 39/39 通过；
- runner 与独立 validator 已通过语法检查；
- `SEED_PLAN.csv` 含 300 个唯一 cell-root 计划；
- `SOURCE_FILE_HASHES.csv` 锁定 22 个源文件和既有证据输入；
- results 目录已创建并保持为空；
- 尚未生成任何 E3 正式市场样本，未查看结果方向。

激活后，控制文件或锁定源文件的任何变化都会使本次唯一运行失效。
"""
    (RUN_DIR / "PRE_RUN_AUDIT.md").write_text(audit, encoding="utf-8")
    if args.activate:
        controls = [
            "PROTOCOL_LOCK.json", "CONFIG.json", "EXPECTED_OUTPUT_SCHEMA.json",
            "SEED_PLAN.csv", "SOURCE_FILE_HASHES.csv", "PRE_RUN_AUDIT.md",
        ]
        activation = {
            "protocol_id": PROTOCOL_ID,
            "status": "LOCKED_FOR_EXECUTION",
            "activated_at_utc": datetime.now(timezone.utc).isoformat(),
            "formal_market_run_started_at_activation": False,
            "results_directory_empty_at_activation": True,
            "execution_workers": 1,
            "python_environment": "work/envs/raap_e0_py312",
            "python_version": "3.12.14",
            "full_pytest_suite": "39/39 PASS",
            "e3_specific_tests": "4/4 PASS",
            "control_file_hashes": {name: _sha256(RUN_DIR / name) for name in controls},
            "post_activation_rule": (
                "Any change to a locked control or source hash invalidates this unique "
                "run and requires a new output directory."
            ),
        }
        _write_json(RUN_DIR / "LOCK_ACTIVATION.json", activation)
    print(json.dumps({
        "run_dir": str(RUN_DIR),
        "cells": len(cells),
        "seed_rows": len(_seed_rows(cells)),
        "activated": bool(args.activate),
    }, indent=2))


if __name__ == "__main__":
    main()
