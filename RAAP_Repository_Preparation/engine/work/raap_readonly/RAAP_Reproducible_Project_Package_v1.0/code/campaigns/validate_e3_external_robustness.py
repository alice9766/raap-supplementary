"""Independent post-run validator for the locked S4-P1 E3 experiment."""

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
from scipy.stats import norm, t as student_t


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from ecr_raap.baseline_fixed_plan import FixedPlanPolicy
from ecr_raap.baselines_omega import evaluate_fixed_plan_omega
from ecr_raap.config import ModelConfig
from ecr_raap.e3_external import posted_buyer_metrics, ranked_buyer_metrics
from ecr_raap.environment import sample_markets
from ecr_raap.intervals import stable_object_hash
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import OmegaPolicy, evaluate_policy_omega
from ecr_raap.splits import market_sample_hash


DEFAULT_RUN_DIR = ROOT / "experiments" / "e3_external_robustness" / "run_20260909_01"


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition: bool, message: str, checks: list[dict]) -> None:
    checks.append({"check": message, "passed": bool(condition)})
    if not condition:
        raise AssertionError(message)


def _mean(mu: float, sigma: float, quantile: float) -> float:
    z = float(norm.ppf(quantile))
    return float(math.exp(mu + sigma * sigma / 2.0) * norm.cdf(z - sigma) / quantile)


def _interval(values: np.ndarray, family_size: int) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    se = float(array.std(ddof=1) / math.sqrt(array.size))
    alpha = 0.05 / int(family_size)
    critical = float(student_t.ppf(1.0 - alpha / 2.0, array.size - 1))
    return mean, se, mean - critical * se, mean + critical * se


def _model_config(config: dict, cell: dict) -> ModelConfig:
    model = dict(config["model_common"])
    model.update({
        "n_buyers": int(cell["n_buyers"]),
        "capacity": float(cell["capacity"]),
        "value_mu": float(cell["value_mu"]),
        "value_sigma": float(cell["value_sigma"]),
    })
    return ModelConfig(**model)


def _policy_data(record: dict) -> dict:
    common = {
        field: record[field]
        for field in (
            "policy_kind", "policy_class", "kappa", "reserve", "reserve_quantile",
            "quota", "quota_sum", "quota_levels", "positive_upgrades", "no_trade",
            "fit_objective", "fit_revenue", "fit_exposure", "fit_capacity",
            "fit_exceedance", "fit_exceedance_probability", "omega", "capacity_limit",
            "posted_price", "posted_price_quantile",
        )
    }
    if record["policy_kind"] == "posted":
        common["posted_k_epsilon"] = record["posted_k_epsilon"]
    return common


def _ranked(record: dict) -> OmegaPolicy:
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


def _posted(record: dict) -> FixedPlanPolicy:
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


def _source_lock(run_dir: Path, checks: list[dict]) -> None:
    activation = _read_json(run_dir / "LOCK_ACTIVATION.json")
    _require(activation.get("status") == "LOCKED_FOR_EXECUTION", "lock activated", checks)
    for name, expected in activation["control_file_hashes"].items():
        _require(_sha256(run_dir / name) == expected, f"control hash: {name}", checks)
    source = pd.read_csv(run_dir / "SOURCE_FILE_HASHES.csv")
    _require(bool((source["lock_state"] == "LOCKED").all()), "all source rows locked", checks)
    for row in source.itertuples(index=False):
        _require(_sha256(ROOT / str(row.path)) == str(row.sha256), f"source hash: {row.path}", checks)


def _replay_confirmation(
    config: dict,
    selected: list[dict],
    results: pd.DataFrame,
    checks: list[dict],
) -> dict[str, float]:
    cells = {str(cell["cell_id"]): cell for cell in config["cells"]}
    selected_by_key: dict[tuple[str, int], list[dict]] = {}
    for record in selected:
        selected_by_key.setdefault((record["cell_id"], int(record["root_seed"])), []).append(record)
    result_index = results.set_index(["cell_id", "root_seed", "policy_class"])
    maxima = {"J": 0.0, "R": 0.0, "L": 0.0, "O_C": 0.0, "U": 0.0, "G": 0.0, "T": 0.0}
    for cell_id, root_seed in sorted(selected_by_key):
        cell = cells[cell_id]
        cfg = _model_config(config, cell)
        records = selected_by_key[(cell_id, root_seed)]
        sample = sample_markets(
            int(config["confirmation_markets"]), cfg, float(cell["rho"]),
            int(records[0]["confirmation_seed"])
        )
        for record in records:
            target = result_index.loc[(cell_id, root_seed, record["policy_class"])]
            _require(
                market_sample_hash(sample) == target["confirmation_hash"],
                f"replay confirmation hash: {cell_id}/{root_seed}/{record['policy_class']}",
                checks,
            )
            if record["policy_kind"] == "ranked":
                policy = _ranked(record)
                outcomes = evaluate_policy_omega(
                    prepare_markets(sample, cfg, policy.kappa, float(config["gamma"])),
                    policy, float(config["lambda"]), omega=float(config["omega"]), cfg=cfg
                )
                buyer = ranked_buyer_metrics(
                    sample, cfg, float(config["gamma"]), policy, outcomes,
                    float(config["lambda"]), float(config["omega"])
                )
            else:
                policy = _posted(record)
                outcomes = evaluate_fixed_plan_omega(
                    sample, cfg, float(config["gamma"]), policy,
                    float(config["lambda"]), float(config["omega"])
                )
                buyer = posted_buyer_metrics(
                    sample, policy, outcomes, float(config["lambda"]), float(config["omega"])
                )
            replay = {
                "J": float(np.mean(outcomes["objective"])),
                "R": float(np.mean(outcomes["revenue"])),
                "L": float(np.mean(outcomes["exposure"])),
                "O_C": float(np.mean(outcomes["exceedance"])),
                "U": float(buyer["U"]),
                "G": float(buyer["G"]),
                "T": float(buyer["T"]),
            }
            for metric, value in replay.items():
                gap = abs(value - float(target[f"confirmation_{metric}"]))
                maxima[metric] = max(maxima[metric], gap)
                if gap > 1e-10:
                    raise AssertionError(
                        f"confirmation replay mismatch: {cell_id}/{root_seed}/"
                        f"{record['policy_class']}/{metric}: {gap}"
                    )
    return maxima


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
        raise SystemExit("refusing to overwrite existing E3 validation.json")
    checks: list[dict] = []
    validation: dict[str, object] = {
        "protocol_id": config["protocol_id"],
        "status": "FAIL",
        "checks": checks,
    }
    try:
        _source_lock(run_dir, checks)
        for name in schema["required_files"]:
            if name != "validation.json":
                _require((output / name).exists(), f"required output exists: {name}", checks)
        manifest = _read_json(output / "run_manifest.json")
        failure = _read_json(output / "failure_ledger.json")
        frozen = _read_json(output / "selected_policies_pre_confirmation.json")
        ready = _read_json(output / "confirmation_ready_manifest.json")
        results = pd.read_csv(output / "e3_seed_policy_results.csv")
        policy_summary = pd.read_csv(output / "e3_policy_cell_summary.csv")
        primary_seed = pd.read_csv(output / "e3_primary_comparisons_seed_level.csv")
        primary = pd.read_csv(output / "e3_primary_comparisons_simultaneous.csv")
        secondary = pd.read_csv(output / "e3_secondary_posted_comparison_pointwise.csv")
        capacity = pd.read_csv(output / "existing_capacity_primary_simultaneous.csv")
        e1_pairs = pd.read_csv(output / "chance_minus_hard_seed_pairs.csv")
        e1_summary = pd.read_csv(output / "chance_minus_hard_summary.csv")
        samples = pd.read_csv(output / "sample_hashes.csv")
        seed_plan = pd.read_csv(run_dir / "SEED_PLAN.csv")

        _require(manifest["status"] == "E3_COMPLETE", "run status E3_COMPLETE", checks)
        _require(len(failure["failures"]) == 0, "failure ledger empty", checks)
        _require(len(config["cells"]) == 15, "15 frozen unique cells", checks)
        _require(len(seed_plan) == 300, "300 locked cell-root rows", checks)
        _require(seed_plan[["cell_id", "root_seed"]].drop_duplicates().shape[0] == 300, "seed-plan keys unique", checks)

        reference_mean = _mean(1.5, 0.85, 0.9995)
        for cell in config["cells"]:
            _require(
                abs(_mean(float(cell["value_mu"]), float(cell["value_sigma"]), 0.9995) - reference_mean) <= 1e-12,
                f"mean match: {cell['cell_id']}", checks
            )
            _require(
                abs(float(cell["capacity"]) / int(cell["n_buyers"]) - 0.75) <= 1e-12,
                f"capacity-per-buyer: {cell['cell_id']}", checks
            )
        _require(sum(bool(cell["reference_cell"]) for cell in config["cells"]) == 3, "three reference cells", checks)
        _require(sum(bool(cell["scale_block"]) for cell in config["cells"]) == 9, "nine scale-block cells", checks)
        _require(sum(bool(cell["dispersion_block"]) for cell in config["cells"]) == 9, "nine dispersion-block cells", checks)

        _require(len(frozen["policies"]) == 1200, "1,200 pre-confirmation policies", checks)
        _require(not frozen["confirmation_sample_generated"], "policy freeze predates confirmation generation", checks)
        _require(not frozen["confirmation_evaluated"], "policy freeze predates confirmation evaluation", checks)
        frozen_frame = pd.DataFrame(frozen["policies"])
        _require(
            not frozen_frame[["cell_id", "root_seed", "policy_class"]].duplicated().any(),
            "frozen policy keys unique", checks
        )
        _require(
            bool((frozen_frame.groupby(["cell_id", "root_seed"])["policy_class"].nunique() == 4).all()),
            "four frozen policy classes per cell-root", checks
        )
        for record in frozen["policies"]:
            _require(
                stable_object_hash(_policy_data(record)) == record["policy_hash"],
                f"policy hash: {record['cell_id']}/{record['root_seed']}/{record['policy_class']}", checks
            )
        _require(len(ready["records"]) == 300, "300 confirmation-ready records", checks)
        _require(not ready["confirmation_evaluated"], "readiness manifest predates evaluation", checks)
        _require(ready["selected_policy_file_sha256"] == _sha256(output / "selected_policies_pre_confirmation.json"), "readiness binds selected-policy file", checks)
        _require(
            datetime.fromisoformat(frozen["frozen_at_utc"])
            <= datetime.fromisoformat(ready["ready_at_utc"])
            <= datetime.fromisoformat(manifest["completed_at_utc"]),
            "phase timestamps ordered", checks
        )

        _require(len(samples) == 900, "900 E3 sample hashes", checks)
        _require(samples["sample_hash"].nunique() == 900, "all E3 sample hashes unique", checks)
        _require(set(samples["split"]) == {"fit", "selection", "economic_confirmation"}, "three E3 splits", checks)
        _require(bool((samples.groupby(["cell_id", "root_seed"]).size() == 3).all()), "three samples per E3 cell-root", checks)
        ready_frame = pd.DataFrame(ready["records"])
        confirmation_samples = samples[samples["split"] == "economic_confirmation"]
        joined_ready = ready_frame.merge(
            confirmation_samples,
            on=["cell_id", "root_seed", "n_buyers", "capacity", "rho", "value_mu", "value_sigma", "confirmation_seed"],
            validate="one_to_one"
        )
        _require(len(joined_ready) == 300, "readiness records join sample ledger", checks)
        _require(bool((joined_ready["confirmation_hash"] == joined_ready["sample_hash"]).all()), "readiness confirmation hashes match", checks)

        _require(len(results) == 1200, "1,200 confirmation policy evaluations", checks)
        _require(results["cell_id"].nunique() == 15, "15 result cells", checks)
        _require(
            bool((results.groupby(["cell_id", "root_seed"])["policy_class"].nunique() == 4).all()),
            "four result policy classes per cell-root", checks
        )
        required_fields = schema["required_files"]["e3_seed_policy_results.csv"]["required_fields"]
        _require(set(required_fields).issubset(results.columns), "all required result fields present", checks)
        for field in (
            "objective_identity_max_residual", "payment_identity_max_residual",
            "transfer_identity_max_residual"
        ):
            _require(float(results[field].abs().max()) <= 1e-9, f"identity tolerance: {field}", checks)
        _require(float(results["minimum_buyer_surplus"].min()) >= -1e-8, "ex-post IR audit", checks)
        raap = results[results["policy_class"] == "RAAP"]
        _require(int(raap["positive_upgrades"].max()) <= 2, "RAAP at most two positive upgrades", checks)
        _require(int(raap["quota_levels"].max()) <= 3, "RAAP at most three service levels", checks)

        replay_maxima = _replay_confirmation(config, frozen["policies"], results, checks)
        _require(max(replay_maxima.values()) <= 1e-10, "all replayed confirmation metrics match", checks)

        _require(len(policy_summary) == 60, "60 policy-cell summaries", checks)
        _require(len(primary_seed) == 600, "600 primary paired seed comparisons", checks)
        _require(len(primary) == 30, "30 primary simultaneous comparisons", checks)
        _require(bool((primary["runs"] == 20).all()), "20 roots in every E3 primary comparison", checks)
        _require(bool((primary["family_size"] == 30).all()), "E3 family size 30", checks)
        for row in primary.itertuples(index=False):
            group = primary_seed[
                (primary_seed["cell_id"] == row.cell_id)
                & (primary_seed["comparison"] == row.comparison)
            ]
            mean, se, low, high = _interval(group["delta_J"].to_numpy(float), 30)
            for actual, expected, label in (
                (row.delta_J_mean, mean, "mean"),
                (row.delta_J_se, se, "se"),
                (row.delta_J_simultaneous_low, low, "low"),
                (row.delta_J_simultaneous_high, high, "high"),
            ):
                _require(abs(float(actual) - expected) <= 1e-10, f"E3 primary {label}: {row.cell_id}/{row.comparison}", checks)
        _require(len(secondary) == 15, "15 secondary posted-price comparisons", checks)

        _require(len(capacity) == 24, "24 existing-capacity simultaneous comparisons", checks)
        _require(bool((capacity["runs"] == 10).all()), "10 roots in existing-capacity comparisons", checks)
        _require(bool((capacity["family_size"] == 24).all()), "capacity family size 24", checks)
        source = ROOT / str(config["capacity_reanalysis"]["source_file"])
        _require(bool((capacity["source_sha256"] == _sha256(source)).all()), "capacity source hash bound", checks)

        _require(len(e1_pairs) == 60, "60 E1 paired roots", checks)
        _require(bool(e1_pairs["common_random_number_match"].all()), "all E1/E3 pairs use common random numbers", checks)
        _require(len(e1_summary) == 3, "three E1 simultaneous comparisons", checks)
        _require(bool((e1_summary["runs"] == 20).all()), "20 roots per E1 comparison", checks)
        _require(bool((e1_summary["family_size"] == 3).all()), "E1 family size 3", checks)
        for row in e1_summary.itertuples(index=False):
            group = e1_pairs[np.isclose(e1_pairs["rho"], float(row.rho), atol=1e-12, rtol=0.0)]
            mean, se, low, high = _interval(group["delta_J"].to_numpy(float), 3)
            for actual, expected, label in (
                (row.delta_J_mean, mean, "mean"),
                (row.delta_J_se, se, "se"),
                (row.delta_J_simultaneous_low, low, "low"),
                (row.delta_J_simultaneous_high, high, "high"),
            ):
                _require(abs(float(actual) - expected) <= 1e-10, f"E1 comparison {label}: rho={row.rho}", checks)

        for name, expected in manifest["artifact_sha256"].items():
            _require(_sha256(output / name) == expected, f"manifest artifact hash: {name}", checks)
        validation.update({
            "status": "PASS",
            "validated_policy_evaluations": 1200,
            "replayed_policy_evaluations": 1200,
            "validated_primary_comparisons": 30,
            "validated_capacity_comparisons": 24,
            "validated_e1_pairs": 60,
            "replay_max_absolute_gaps": replay_maxima,
            "maximum_identity_residual": float(results[[
                "objective_identity_max_residual", "payment_identity_max_residual",
                "transfer_identity_max_residual"
            ]].abs().max().max()),
            "check_count": len(checks),
            "passed_check_count": sum(bool(check["passed"]) for check in checks),
        })
    except BaseException as exc:
        validation.update({
            "status": "FAIL",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "check_count": len(checks),
            "passed_check_count": sum(bool(check["passed"]) for check in checks),
        })
        _write_json(validation_path, validation)
        raise
    _write_json(validation_path, validation)
    print(json.dumps({key: value for key, value in validation.items() if key != "checks"}, indent=2))


if __name__ == "__main__":
    main()
