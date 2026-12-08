"""Independent output validator for the locked S4-P1 E1 run."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.intervals import stable_object_hash


DEFAULT_RUN_DIR = ROOT / "experiments" / "e1_hard_cap" / "run_20260909_01"


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition: bool, message: str, checks: list[dict]) -> None:
    checks.append({"check": message, "passed": bool(condition)})
    if not condition:
        raise AssertionError(message)


def _policy_hash(record: dict) -> str:
    fields = [
        "policy_class", "kappa", "reserve", "reserve_quantile", "quota",
        "quota_sum", "quota_levels", "positive_upgrades", "no_trade",
        "fit_objective", "fit_revenue", "fit_exposure", "fit_capacity",
        "fit_exceedance", "fit_exceedance_probability", "omega", "capacity_limit",
    ]
    return stable_object_hash({field: record[field] for field in fields})


def _check_source_lock(run_dir: Path, checks: list[dict]) -> None:
    activation = _read_json(run_dir / "LOCK_ACTIVATION.json")
    _require(
        activation.get("status") == "LOCKED_FOR_EXECUTION",
        "lock activation status",
        checks,
    )
    for name, expected in activation["control_file_hashes"].items():
        _require(
            _sha256(run_dir / name) == expected,
            f"control file hash: {name}",
            checks,
        )
    source = pd.read_csv(run_dir / "SOURCE_FILE_HASHES.csv")
    _require(bool((source["lock_state"] == "LOCKED").all()), "all sources locked", checks)
    for row in source.itertuples(index=False):
        _require(
            _sha256(ROOT / row.path) == row.sha256,
            f"source file hash: {row.path}",
            checks,
        )


def _check_summary(seed: pd.DataFrame, summary: pd.DataFrame, checks: list[dict]) -> None:
    metrics = [
        "confirmation_J", "confirmation_R", "confirmation_L",
        "confirmation_lambda_L", "confirmation_O_C", "confirmation_omega_O_C",
        "confirmation_U", "confirmation_G", "confirmation_T",
        "confirmation_mean_admission_count",
        "confirmation_mean_total_commitment",
        "confirmation_mean_allowance_per_admitted_buyer",
    ]
    _require(len(summary) == 3, "three hard-cap summary rows", checks)
    for rho, group in seed.groupby("rho", sort=True):
        target = summary[np.isclose(summary["rho"], float(rho), atol=1e-12, rtol=0.0)]
        _require(len(target) == 1, f"one summary row for rho={rho}", checks)
        row = target.iloc[0]
        _require(int(row["runs"]) == 20, f"20 summary runs for rho={rho}", checks)
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            mean = float(values.mean())
            half = float(
                student_t.ppf(0.975, values.size - 1)
                * values.std(ddof=1)
                / math.sqrt(values.size)
            )
            _require(
                abs(float(row[f"{metric}_mean"]) - mean) <= 1e-11,
                f"summary mean {metric}, rho={rho}",
                checks,
            )
            _require(
                abs(float(row[f"{metric}_pointwise_low"]) - (mean - half)) <= 1e-11,
                f"summary lower interval {metric}, rho={rho}",
                checks,
            )
            _require(
                abs(float(row[f"{metric}_pointwise_high"]) - (mean + half)) <= 1e-11,
                f"summary upper interval {metric}, rho={rho}",
                checks,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = _read_json(run_dir / "CONFIG.json")
    schema = _read_json(run_dir / "EXPECTED_OUTPUT_SCHEMA.json")
    output = ROOT / str(config["output_directory"])
    validation_path = output / "validation.json"
    if validation_path.exists():
        raise SystemExit("refusing to overwrite existing validation.json")
    checks: list[dict] = []
    try:
        _check_source_lock(run_dir, checks)
        required = schema["required_files"]
        for name in required:
            if name == "validation.json":
                continue
            _require((output / name).exists(), f"required output exists: {name}", checks)

        manifest = _read_json(output / "run_manifest.json")
        failure = _read_json(output / "failure_ledger.json")
        selected = _read_json(output / "selected_policies_pre_confirmation.json")
        ready = _read_json(output / "confirmation_ready_manifest.json")
        seed = pd.read_csv(output / "hard_cap_seed_results.csv")
        summary = pd.read_csv(output / "hard_cap_summary.csv")
        samples = pd.read_csv(output / "sample_hashes.csv")
        solver = pd.read_csv(output / "solver_random_audit.csv")
        seed_plan = pd.read_csv(run_dir / "SEED_PLAN.csv")

        _require(manifest["status"] == "HARD_CAP_BRANCH_COMPLETE", "run status", checks)
        _require(
            manifest["primary_comparison_status"] == "PENDING_E3_REFERENCE_CELLS",
            "primary comparison correctly deferred",
            checks,
        )
        _require(len(failure["failures"]) == 0, "empty failure ledger", checks)
        _require(len(selected["policies"]) == 60, "60 pre-confirmation policies", checks)
        _require(not selected["confirmation_sample_generated"], "policy freeze precedes confirmation generation", checks)
        _require(not selected["confirmation_evaluated"], "policy freeze precedes confirmation evaluation", checks)
        _require(len(ready["records"]) == 60, "60 confirmation-ready records", checks)
        _require(not ready["confirmation_evaluated"], "ready manifest precedes confirmation evaluation", checks)
        _require(
            ready["selected_policy_file_sha256"]
            == _sha256(output / "selected_policies_pre_confirmation.json"),
            "ready manifest binds selected-policy file",
            checks,
        )
        _require(
            datetime.fromisoformat(selected["frozen_at_utc"])
            <= datetime.fromisoformat(ready["ready_at_utc"])
            <= datetime.fromisoformat(manifest["completed_at_utc"]),
            "phase timestamps are ordered",
            checks,
        )

        expected_seed_fields = [
            "cell_id", "root_seed", "rho", "fit_seed", "selection_seed", "confirmation_seed"
        ]
        policy_frame = pd.DataFrame(selected["policies"])
        _require(
            not policy_frame[["cell_id", "root_seed"]].duplicated().any(),
            "selected policy keys unique",
            checks,
        )
        merged_seed = seed_plan[expected_seed_fields].merge(
            policy_frame[expected_seed_fields],
            on=["cell_id", "root_seed", "rho"],
            suffixes=("_plan", "_actual"),
            validate="one_to_one",
        )
        _require(len(merged_seed) == 60, "seed plan covers selected policies", checks)
        for field in ("fit_seed", "selection_seed", "confirmation_seed"):
            _require(
                bool((merged_seed[f"{field}_plan"] == merged_seed[f"{field}_actual"]).all()),
                f"selected policies use locked {field}",
                checks,
            )
        for record in selected["policies"]:
            _require(
                _policy_hash(record) == record["policy_hash"],
                f"policy hash root={record['root_seed']} rho={record['rho']}",
                checks,
            )

        _require(len(samples) == 180, "180 sample-hash rows", checks)
        _require(samples["sample_hash"].nunique() == 180, "all E1 sample hashes unique", checks)
        _require(
            set(samples["split"]) == {"fit", "selection", "economic_confirmation"},
            "three sample splits present",
            checks,
        )
        _require(
            bool((samples.groupby(["cell_id", "root_seed"]).size() == 3).all()),
            "three hashes per cell-root",
            checks,
        )
        ready_frame = pd.DataFrame(ready["records"])
        ready_merge = ready_frame.merge(
            samples[samples["split"] == "economic_confirmation"],
            on=["cell_id", "root_seed", "rho", "confirmation_seed"],
            validate="one_to_one",
        )
        _require(len(ready_merge) == 60, "confirmation-ready hashes match sample ledger", checks)
        _require(
            bool((ready_merge["confirmation_hash"] == ready_merge["sample_hash"]).all()),
            "confirmation hashes agree",
            checks,
        )

        _require(len(solver) == 300, "300 random solver audits", checks)
        _require(
            solver.groupby("n_buyers").size().to_dict() == {8: 100, 16: 100, 32: 100},
            "100 solver audits for each n",
            checks,
        )
        _require(bool(solver["passed"].all()), "all random solver audits pass", checks)
        _require(
            float(solver["objective_gap"].max()) <= float(config["solver_objective_tolerance"]),
            "random solver objective gaps within tolerance",
            checks,
        )
        _require(
            float(solver[["specialized_feasibility_residual", "generic_feasibility_residual"]].max().max())
            <= float(config["solver_feasibility_tolerance"]),
            "random solver feasibility residuals within tolerance",
            checks,
        )

        _require(len(seed) == 60, "60 hard-cap seed results", checks)
        _require(
            seed.groupby("rho").size().to_dict() == {-0.4: 20, 0.0: 20, 0.4: 20},
            "20 roots per rho",
            checks,
        )
        required_fields = schema["required_files"]["hard_cap_seed_results.csv"]["required_fields"]
        _require(set(required_fields).issubset(seed.columns), "all required result fields present", checks)
        _require(
            bool((seed["policy_class"] == "hard_commitment_cap_raap").all()),
            "only hard-cap policy class appears",
            checks,
        )
        _require(
            float(seed["quota_sum"].max()) <= float(config["model"]["capacity"]) + float(config["hard_cap_tolerance"]),
            "all selected policies satisfy hard cap",
            checks,
        )
        _require(
            float(seed["confirmation_max_total_commitment"].max())
            <= float(config["model"]["capacity"]) + float(config["hard_cap_tolerance"]),
            "all confirmation markets satisfy hard cap",
            checks,
        )
        for field in (
            "confirmation_O_C", "confirmation_omega_O_C",
            "confirmation_exceedance_frequency", "confirmation_conditional_excess",
            "confirmation_max_excess", "hard_cap_policy_residual",
            "specialized_feasibility_residual", "generic_feasibility_residual",
        ):
            _require(float(seed[field].abs().max()) <= 1e-10, f"zero/tolerant field: {field}", checks)
        _require(
            float(seed["specialized_generic_objective_gap"].max())
            <= float(config["solver_objective_tolerance"]),
            "selected-policy solver gaps within tolerance",
            checks,
        )
        _require(
            float(seed["objective_identity_max_residual"].max()) <= 1e-10,
            "market-level provider identities",
            checks,
        )
        _require(
            float(seed["transfer_identity_max_residual"].max()) <= 1e-9,
            "market-level transfer-free identities",
            checks,
        )
        _require(
            float(np.max(np.abs(
                seed["confirmation_J"]
                - (
                    seed["confirmation_R"]
                    - float(config["lambda"]) * seed["confirmation_L"]
                    - float(config["omega"]) * seed["confirmation_O_C"]
                )
            ))) <= 1e-10,
            "seed-level J identity",
            checks,
        )
        _require(
            float(np.max(np.abs(
                seed["confirmation_T"]
                - (seed["confirmation_U"] + seed["confirmation_J"])
            ))) <= 1e-10,
            "seed-level T=U+J identity",
            checks,
        )
        _require(
            float(np.max(np.abs(
                seed["confirmation_T"]
                - (
                    seed["confirmation_G"]
                    - float(config["lambda"]) * seed["confirmation_L"]
                    - float(config["omega"]) * seed["confirmation_O_C"]
                )
            ))) <= 1e-10,
            "seed-level transfer-free accounting identity",
            checks,
        )
        _check_summary(seed, summary, checks)

        for name, expected_hash in manifest["artifact_sha256"].items():
            _require(_sha256(output / name) == expected_hash, f"artifact hash: {name}", checks)

        result = {
            "protocol_id": config["protocol_id"],
            "status": "PASS",
            "confidence_assessment": "Ready to pair with E3 reference cells",
            "primary_comparison_status": "PENDING_E3_REFERENCE_CELLS",
            "checks_passed": len(checks),
            "checks_total": len(checks),
            "maximum_random_solver_objective_gap": float(solver["objective_gap"].max()),
            "maximum_selected_solver_objective_gap": float(
                seed["specialized_generic_objective_gap"].max()
            ),
            "maximum_confirmation_excess": float(seed["confirmation_max_excess"].max()),
            "maximum_provider_identity_residual": float(
                seed["objective_identity_max_residual"].max()
            ),
            "maximum_transfer_identity_residual": float(
                seed["transfer_identity_max_residual"].max()
            ),
            "checks": checks,
        }
    except BaseException as exc:
        result = {
            "protocol_id": config.get("protocol_id"),
            "status": "FAIL",
            "confidence_assessment": "Needs revision",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "checks_passed": sum(bool(item["passed"]) for item in checks),
            "checks_total": len(checks),
            "checks": checks,
        }
        with validation_path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
        raise
    with validation_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
