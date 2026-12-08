"""Independent validator for the locked S4-P1 E2 common-shock run."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.capacity_sla import clopper_pearson_upper
from ecr_raap.e2_risk import family_confidence
from ecr_raap.intervals import stable_object_hash


DEFAULT_RUN_DIR = ROOT / "experiments" / "e2_common_shock" / "run_20260909_01"


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _require(condition: bool, label: str, checks: list[dict]) -> None:
    passed = bool(condition)
    checks.append({"check": label, "passed": passed})
    if not passed:
        raise AssertionError(label)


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
            _sha256(ROOT / str(row.path)) == str(row.sha256),
            f"source file hash: {row.path}",
            checks,
        )


def _check_summary(
    economic: pd.DataFrame,
    risk: pd.DataFrame,
    summary: pd.DataFrame,
    checks: list[dict],
) -> None:
    _require(len(summary) == 6, "six path-tau summary rows", checks)
    for (tau, path), group in risk.groupby(["tau", "path"], sort=True):
        target = summary[
            np.isclose(summary["tau"], float(tau), atol=1e-12, rtol=0.0)
            & (summary["path"] == path)
        ]
        _require(len(target) == 1, f"one summary row tau={tau} path={path}", checks)
        row = target.iloc[0]
        evaluated = group[group["evaluation_status"] == "EVALUATED"]
        econ = economic[
            np.isclose(economic["tau"], float(tau), atol=1e-12, rtol=0.0)
            & (economic["path"] == path)
            & (economic["evaluation_status"] == "EVALUATED")
        ]
        _require(int(row["targets"]) == len(group), f"summary targets tau={tau} path={path}", checks)
        _require(int(row["evaluated_targets"]) == len(evaluated), f"summary evaluated tau={tau} path={path}", checks)
        _require(
            int(row["pointwise_verified_targets"])
            == int(evaluated["pointwise_verified"].astype(bool).sum()),
            f"summary pointwise count tau={tau} path={path}",
            checks,
        )
        _require(
            int(row["familywise_verified_targets"])
            == int(evaluated["familywise_verified"].astype(bool).sum()),
            f"summary family count tau={tau} path={path}",
            checks,
        )
        for source, column in (
            (evaluated["violation_frequency"], "mean_violation_frequency"),
            (evaluated["violation_frequency"], "maximum_violation_frequency"),
            (evaluated["pointwise_upper"], "maximum_pointwise_upper"),
            (evaluated["familywise_upper"], "maximum_familywise_upper"),
            (econ["J"], "mean_J"),
            (econ["R"], "mean_R"),
            (econ["L"], "mean_L"),
            (econ["O_C"], "mean_O_C"),
        ):
            expected = (
                float(source.mean())
                if column.startswith("mean_") else float(source.max())
            )
            _require(
                abs(float(row[column]) - expected) <= 1e-11,
                f"summary {column} tau={tau} path={path}",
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
        raise SystemExit("refusing to overwrite existing E2 validation.json")
    checks: list[dict] = []
    try:
        _check_source_lock(run_dir, checks)
        for name in schema["required_files"]:
            if name == "validation.json":
                continue
            _require((output / name).exists(), f"required output: {name}", checks)

        manifest = _read_json(output / "run_manifest.json")
        failure = _read_json(output / "failure_ledger.json")
        selected = _read_json(output / "selected_policies_pre_verification.json")
        ready = _read_json(output / "verification_ready_manifest.json")
        samples = pd.read_csv(output / "sample_hashes.csv")
        screen = pd.read_csv(output / "selection_screen.csv")
        economic = pd.read_csv(output / "economic_results.csv")
        risk = pd.read_csv(output / "risk_verification_results.csv")
        family = pd.read_csv(output / "correlation_aware_family_results.csv")
        summary = pd.read_csv(output / "summary_by_path_tau.csv")
        seed_plan = pd.read_csv(run_dir / "SEED_PLAN.csv")

        _require(manifest["status"] == "E2_COMPLETE", "run status", checks)
        _require(len(failure["failures"]) == 0, "empty failure ledger", checks)
        _require(len(selected["scenarios"]) == 40, "40 frozen scenarios", checks)
        _require(
            not selected["post_freeze_samples_generated"],
            "policy freeze precedes post-freeze samples",
            checks,
        )
        _require(
            not selected["post_freeze_outcomes_evaluated"],
            "policy freeze precedes post-freeze outcomes",
            checks,
        )
        _require(len(ready["records"]) == 40, "40 readiness records", checks)
        _require(
            not ready["post_freeze_outcomes_evaluated"],
            "readiness precedes post-freeze outcomes",
            checks,
        )
        _require(
            ready["selected_policy_file_sha256"]
            == _sha256(output / "selected_policies_pre_verification.json"),
            "readiness binds frozen policy file",
            checks,
        )
        _require(
            datetime.fromisoformat(selected["frozen_at_utc"])
            <= datetime.fromisoformat(ready["ready_at_utc"])
            <= datetime.fromisoformat(manifest["completed_at_utc"]),
            "scientific phase timestamps ordered",
            checks,
        )

        policies = [
            item
            for scenario in selected["scenarios"]
            for item in scenario["policies"]
        ]
        policy_frame = pd.DataFrame([{k: v for k, v in item.items() if k != "policy"} for item in policies])
        _require(len(policies) == 120, "120 frozen path records", checks)
        _require(
            not policy_frame[["cell_id", "root_seed", "path"]].duplicated().any(),
            "frozen policy key uniqueness",
            checks,
        )
        _require(
            set(policy_frame["path"]) == set(schema["required_path_values"]),
            "all three paths frozen",
            checks,
        )
        for item in policies:
            if item["policy"] is not None:
                _require(
                    stable_object_hash(item["policy"]) == item["policy_hash"],
                    f"policy hash {item['cell_id']} {item['root_seed']} {item['path']}",
                    checks,
                )
                _require(
                    float(item["selected_constraint_residual"]) <= 1e-10,
                    f"selected constraint {item['cell_id']} {item['root_seed']} {item['path']}",
                    checks,
                )

        corr_policy = policy_frame[policy_frame["path"] == "correlation_aware_raap"]
        _require(len(corr_policy) == 40, "40 correlation-aware path records", checks)
        selected_corr = corr_policy[corr_policy["selection_status"] == "SELECTED"]
        _require(
            bool(selected_corr["selection_screen_pass"].astype(bool).all()),
            "every selected correlation-aware policy passes selection screen",
            checks,
        )
        _require(
            bool((selected_corr["selection_pointwise_upper"] <= float(config["eps_report"]) + 1e-15).all()),
            "selected correlation-aware upper bounds at or below 0.05",
            checks,
        )
        screen_selected = screen[screen["selected"].astype(bool)]
        _require(
            len(screen_selected) == len(selected_corr),
            "selection-screen selected-row count",
            checks,
        )
        _require(
            bool(screen_selected["selection_screen_pass"].astype(bool).all()),
            "screen-selected candidates are eligible",
            checks,
        )

        _require(len(samples) == 160, "160 sample-hash rows", checks)
        _require(samples["sample_hash"].nunique() == 160, "all sample hashes unique", checks)
        _require(samples["seed"].nunique() == 160, "all split seeds unique", checks)
        _require(
            set(samples["split"]) == {
                "fit", "selection", "economic_confirmation", "risk_only_verification"
            },
            "four sample splits present",
            checks,
        )
        _require(
            bool((samples.groupby(["cell_id", "root_seed"]).size() == 4).all()),
            "four sample hashes per scenario-root",
            checks,
        )
        _require(len(seed_plan) == 40, "40 seed-plan rows", checks)
        _require(
            not seed_plan[["cell_id", "root_seed"]].duplicated().any(),
            "seed-plan keys unique",
            checks,
        )

        ready_frame = pd.DataFrame(ready["records"])
        confirm_samples = samples[samples["split"] == "economic_confirmation"].rename(
            columns={"seed": "confirmation_seed", "sample_hash": "confirmation_hash"}
        )
        risk_samples = samples[samples["split"] == "risk_only_verification"].rename(
            columns={"seed": "risk_seed", "sample_hash": "risk_hash"}
        )
        key = ["cell_id", "root_seed", "rho", "tau"]
        confirm_merge = ready_frame.merge(
            confirm_samples[key + ["confirmation_seed", "confirmation_hash"]],
            on=key + ["confirmation_seed", "confirmation_hash"],
            validate="one_to_one",
        )
        risk_merge = ready_frame.merge(
            risk_samples[key + ["risk_seed", "risk_hash"]],
            on=key + ["risk_seed", "risk_hash"],
            validate="one_to_one",
        )
        _require(len(confirm_merge) == 40, "confirmation readiness hashes match", checks)
        _require(len(risk_merge) == 40, "risk readiness hashes match", checks)

        primary_key = schema["primary_key"]
        _require(len(economic) == 120, "120 economic rows", checks)
        _require(len(risk) == 120, "120 risk rows", checks)
        _require(not economic[primary_key].duplicated().any(), "economic keys unique", checks)
        _require(not risk[primary_key].duplicated().any(), "risk keys unique", checks)
        _require(
            bool((economic.groupby(["cell_id", "root_seed"])["confirmation_hash"].nunique() == 1).all()),
            "three paths share economic confirmation samples",
            checks,
        )
        _require(
            bool((risk.groupby(["cell_id", "root_seed"])["risk_hash"].nunique() == 1).all()),
            "three paths share risk-only samples",
            checks,
        )

        evaluated_economic = economic[economic["evaluation_status"] == "EVALUATED"]
        _require(
            float(evaluated_economic["objective_identity_max_residual"].max()) <= 1e-10,
            "market-level provider identities",
            checks,
        )
        _require(
            float(evaluated_economic["transfer_identity_max_residual"].max()) <= 1e-9,
            "market-level transfer identities",
            checks,
        )
        _require(
            float(np.max(np.abs(
                evaluated_economic["J"]
                - (
                    evaluated_economic["R"]
                    - float(config["lambda"]) * evaluated_economic["L"]
                    - float(config["omega"]) * evaluated_economic["O_C"]
                )
            ))) <= 1e-10,
            "seed-level J identity",
            checks,
        )
        _require(
            float(np.max(np.abs(
                evaluated_economic["T"]
                - (evaluated_economic["U"] + evaluated_economic["J"])
            ))) <= 1e-10,
            "seed-level T=U+J identity",
            checks,
        )

        evaluated_risk = risk[risk["evaluation_status"] == "EVALUATED"]
        expected_conf = family_confidence(
            float(config["familywise_alpha"]), int(config["family_size"])
        )
        for row in evaluated_risk.itertuples(index=False):
            point = clopper_pearson_upper(
                int(row.violation_count), int(row.trials),
                conf=float(config["selection_confidence"]),
            )
            family_upper = clopper_pearson_upper(
                int(row.violation_count), int(row.trials), conf=expected_conf
            )
            _require(
                abs(float(row.violation_frequency) - int(row.violation_count) / int(row.trials)) <= 1e-15,
                f"risk frequency {row.cell_id} {row.root_seed} {row.path}",
                checks,
            )
            _require(
                abs(float(row.pointwise_upper) - point) <= 1e-14,
                f"pointwise bound {row.cell_id} {row.root_seed} {row.path}",
                checks,
            )
            _require(
                abs(float(row.familywise_upper) - family_upper) <= 1e-14,
                f"familywise bound {row.cell_id} {row.root_seed} {row.path}",
                checks,
            )
            _require(
                bool(row.pointwise_verified) == bool(point <= float(config["eps_report"])),
                f"pointwise decision {row.cell_id} {row.root_seed} {row.path}",
                checks,
            )
            _require(
                bool(row.familywise_verified) == bool(family_upper <= float(config["eps_report"])),
                f"familywise decision {row.cell_id} {row.root_seed} {row.path}",
                checks,
            )

        _require(len(family) == 40, "40 correlation-aware family rows", checks)
        family_merge = family.merge(
            risk[risk["path"] == "correlation_aware_raap"],
            on=primary_key,
            suffixes=("_family", "_risk"),
            validate="one_to_one",
        )
        _require(len(family_merge) == 40, "family file matches risk file", checks)
        hard = evaluated_risk[evaluated_risk["path"] == "hard_commitment_cap_raap"]
        _require(len(hard) == 40, "40 evaluated hard-cap controls", checks)
        _require(float(hard["maximum_excess"].max()) == 0.0, "hard-cap maximum risk excess zero", checks)
        _require(int(hard["violation_count"].sum()) == 0, "hard-cap risk violations zero", checks)

        corr = evaluated_risk[evaluated_risk["path"] == "correlation_aware_raap"]
        family_passed = int(corr["familywise_verified"].astype(bool).sum())
        expected_claim = (
            "FULL_FAMILY_VERIFIED"
            if len(corr) == 40 and family_passed == 40
            else "FAMILY_NOT_VERIFIED"
        )
        _require(
            manifest["family_claim_status"] == expected_claim,
            "family claim follows 40-of-40 rule",
            checks,
        )
        _check_summary(economic, risk, summary, checks)

        for name, expected in manifest["artifact_sha256"].items():
            _require(_sha256(output / name) == expected, f"artifact hash: {name}", checks)

        result = {
            "protocol_id": config["protocol_id"],
            "status": "PASS",
            "confidence_assessment": "Ready to report with the frozen family rule",
            "family_claim_status": expected_claim,
            "checks_passed": len(checks),
            "checks_total": len(checks),
            "correlation_aware_targets": len(corr),
            "correlation_aware_familywise_passed": family_passed,
            "maximum_familywise_upper": float(corr["familywise_upper"].max()),
            "maximum_provider_identity_residual": float(
                evaluated_economic["objective_identity_max_residual"].max()
            ),
            "maximum_transfer_identity_residual": float(
                evaluated_economic["transfer_identity_max_residual"].max()
            ),
            "hard_cap_maximum_risk_excess": float(hard["maximum_excess"].max()),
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
        _write_json(validation_path, result)
        raise
    _write_json(validation_path, result)


if __name__ == "__main__":
    main()

