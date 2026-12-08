#!/usr/bin/env python3
"""Frozen 121-grid RAAP/RU policies versus the prespecified kappa domain [0,2].

Regenerates fit/holdout samples from original seeds, adds a 1/120 grid above one, and uses
the unchanged 121-point/switch reserve search. Confirmation and risk samples
are loaded only after selection, from the formal headline seed plans.
No original code, frozen policy or result file is modified.
"""
from __future__ import annotations

import os
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

WORKSPACE = Path(__file__).resolve().parents[3]
ENGINE = Path(os.environ.get("RAAP_ENGINE_ROOT", str(WORKSPACE / "work/raap_inventory/recovered/RAAP_Reproduction_Code_Package/RAAP_Reproduction_Code_Package/engine/work"))).resolve()
PACKAGE = ENGINE / "raap_readonly/RAAP_Reproducible_Project_Package_v1.0"
REVISION = ENGINE / "raap_ecra_revision_v1"
sys.path.insert(0, str(PACKAGE / "code/src"))
sys.path.insert(0, str(REVISION / "code"))

import numpy as np
import pandas as pd

from ecr_raap.config import ModelConfig
from ecr_raap.e2_risk import exact_risk_record, streaming_market_hash
from ecr_raap.environment import sample_markets
from ecr_raap.family_verification import realized_loads
from ecr_raap.mechanism import prepare_markets
from ecr_raap.optimize_omega import candidates_for_table_omega, evaluate_policy_omega, select_on_holdout_omega, top_candidates_omega
from ecr_raap.sla_admission import MARGIN_ONLY
from ecr_raap.splits import market_sample_hash
from final_evaluation_common import evaluate_economic
from run_c1_refined121 import _load_rank_policy
from run_c1_search_refinement import _outcome_stats
from search_grid_refinement import build_refined_threshold_grid, estimate_coefficients_on_grid

CLASSES = ("RAAP", "reputation_uniform")
FROZEN_CLASSES = ("RAAP", "reputation_uniform", "rank_allowance")
RHOS = (-0.4, 0.0, 0.4)
ROOT_SEEDS = tuple(range(2026071201, 2026071211))
FIT_BOUNDARY_POLICY_HASHES = {
    "aeef3fa4824ebc55167993a6da41e1df83b22432503286e3829de73e48abaaf7",
    "08b11e9dd8437633922908f9b1de63591caa8d75f6f5d13ceb0d4188b83c2692",
    "61e4a14b235d55f3d95a4487f9424d76e25eb1120180705a7cecdd4bd0251d32",
    "c32c81b242572fc5420c4ef47aa82efb2f7db96ea16e6a0cb96e5e49238168df",
    "d91510d4203a305f8d369967240134190f0ef71b1d334cc1140657829787e6c0",
}
RESULTS = REVISION / "results/final_shared_evaluation_v1"
SOURCES = {
    "frozen_policies": REVISION / "results/c1/c1_refined121_seed_policy_results.csv",
    "base_config": REVISION / "configs/c1_search_refinement_v1.json",
    "search_config": REVISION / "configs/c1_adaptive_refinement_v1.json",
    "economic_plan": REVISION / "protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv",
    "risk_plan": REVISION / "protocol/FINAL_EVALUATION_RISK_SEED_PLAN.csv",
    "economic_manifest": RESULTS / "economic/sample_manifest.csv",
    "risk_manifest": RESULTS / "risk/sample_manifest.csv",
    "economic_results": RESULTS / "economic/economic_results.csv",
    "risk_results": RESULTS / "risk/risk_results.csv",
    "weight_evaluator": PACKAGE / "code/src/ecr_raap/optimize_omega.py",
    "grid_code": REVISION / "code/search_grid_refinement.py",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    # Preserve the binary values serialized in the original decimal CSV.
    return pd.read_csv(path, float_precision="round_trip")


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def stable_hash(value):
    return hashlib.sha256(json.dumps(plain(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(plain(obj), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def one(frame, **conditions):
    mask = np.ones(len(frame), dtype=bool)
    for key, val in conditions.items():
        mask &= np.isclose(frame[key].astype(float), float(val), atol=1e-12, rtol=0) if isinstance(val, float) else (frame[key] == val)
    found = frame.loc[mask]
    if len(found) != 1:
        raise AssertionError(f"Expected one row for {conditions}, found {len(found)}")
    return next(found.itertuples(index=False))


def policy_record(policy):
    return plain(asdict(policy))


def behavior(policy):
    return {"mechanism": "score_rank_allowance", "kappa": float(policy.kappa), "reserve": float(policy.reserve), "quota": policy.quota.tolist()}


def metrics(out):
    return {
        "J": float(np.mean(out["objective"])), "R": float(np.mean(out["revenue"])),
        "L": float(np.mean(out["exposure"])), "O_C": float(np.mean(out["exceedance"])),
        "mean_admission": float(np.mean(out["admission_count"])),
        "mean_commitment": float(np.mean(out["realized_quota"])),
    }


def close(actual, expected, label, tol=1e-8):
    error = abs(float(actual) - float(expected))
    if not np.isfinite(error) or error > tol:
        raise AssertionError(f"Baseline replay mismatch {label}: {actual} vs {expected}, error {error}")
    return error


def audit_fit(prepared, policy, old, cfg):
    """Record actual fit residuals; diagnose only five identified threshold edges.

    nextafter is used solely in a diagnostic copy, never in an evaluated,
    selected, or archived policy. Selection/confirmation/risk keep strict gates.
    """
    out = evaluate_policy_omega(prepared, policy, 6.0, omega=1.0, cfg=cfg)
    stats = _outcome_stats(out, 12.0, 6.0, 1.0)
    errors = {m: abs(float(v) - float(getattr(old, "fit_" + m))) for m, v in stats.items()}
    diagnostic = None
    status = "within_tolerance"
    if max(errors.values()) > 1e-8:
        if old.policy_hash not in FIT_BOUNDARY_POLICY_HASHES:
            raise AssertionError(f"Unexplained fit discrepancy: {old.policy_hash}, {errors}")
        audit_reserve = float(policy.reserve)
        for steps in (1, 2):
            audit_reserve = float(np.nextafter(audit_reserve, np.inf))
            crossed = np.argwhere((prepared.sorted_scores >= policy.reserve) & (prepared.sorted_scores < audit_reserve))
            if len(crossed) != 1:
                continue
            audit_policy = replace(policy, reserve=audit_reserve)
            adjusted = _outcome_stats(evaluate_policy_omega(prepared, audit_policy, 6.0, omega=1.0, cfg=cfg), 12.0, 6.0, 1.0)
            adjusted_errors = {m: abs(float(v) - float(getattr(old, "fit_" + m))) for m, v in adjusted.items()}
            if max(adjusted_errors.values()) <= 1e-8:
                market, rank = map(int, crossed[0])
                diagnostic = {"policy_hash": old.policy_hash, "original_reserve": policy.reserve,
                    "original_reserve_hex": float(policy.reserve).hex(), "diagnostic_reserve": audit_reserve,
                    "diagnostic_reserve_hex": audit_reserve.hex(), "nextafter_steps": steps,
                    "crossed_market_zero_based": market, "crossed_rank_one_based": rank + 1,
                    "score": float(prepared.sorted_scores[market, rank]),
                    "score_hex": float(prepared.sorted_scores[market, rank]).hex(),
                    "original_statistics": {m: float(getattr(old, "fit_" + m)) for m in stats},
                    "actual_statistics": stats, "actual_absolute_errors": errors,
                    "diagnostic_statistics": adjusted, "diagnostic_absolute_errors": adjusted_errors,
                    "policy_used_for_selection_unchanged": True}
                status = "documented_fit_boundary_difference"
                break
        if diagnostic is None:
            raise AssertionError(f"Fit discrepancy not explained by the recorded 1-2 ULP edge: {old.policy_hash}")
    checks = [{"stage": "fit", "class": old.mechanism, "metric": m,
               "abs_error": error, "replay_status": status} for m, error in errors.items()]
    return checks, diagnostic


def make_protocol():
    p = {
        "schema": "raap-kappa-domain-extension-20261207-v2",
        "model": {**asdict(ModelConfig()), "lambda": 6.0, "omega": 1.0, "gamma": 2.0},
        "rho_values": RHOS, "root_seeds": ROOT_SEEDS,
        "baseline_domain": [0.0, 1.0], "extended_domain": [0.0, 2.0],
        "new_weights": [round(1.0 + j / 120, 12) for j in range(1, 121)],
        "new_weight_spacing": "1/120", "classes": CLASSES,
        "reserve_search": {"refined_points": 121, "legacy_points": 61, "upper_quantile": 0.995, "include_binomial_switches": True, "top_per_class_per_weight": 5},
        "fit_markets": 800, "selection_markets": 1800, "confirmation_markets": 2400,
        "sample_replay": "Regenerate with original algorithm and registered seeds. Record original and actual content hashes without asserting byte identity. Read decimal CSV with round_trip precision. Selection/confirmation metrics must agree within 1e-8 and baseline risk counts exactly. For fit, retain actual residuals; the five independently diagnosed switch-right threshold policies may be marked as documented edge differences only when exactly one observation crosses within 1-2 ULP and an audit-only threshold copy reproduces all eight original metrics. Never change the frozen/evaluated policy. Do not infer a general cause of hash differences without original arrays.",
        "fit_boundary_policy_hashes": sorted(FIT_BOUNDARY_POLICY_HASHES),
        "eps_design": 0.04, "eps_report": 0.05,
        "retained_candidates": "Original 121-grid winners. RAAP additionally retains original RU and rank-allowance winners and all new-weight RU finalists.",
        "selection_rule": "Original select_on_holdout_omega with tolerance_fraction=0, original tie ordering; confirmation and risk outcomes never enter selection.",
        "economic_inference": {"primary_comparisons": 6, "familywise_alpha": 0.05, "pairing_unit": "root seed within environment", "relative_gain": "100*(J_extended/J_baseline-1) computed per repetition"},
        "risk": {"family": "kappa_domain_2_comparison", "family_size": 120, "familywise_alpha": 0.05, "per_target_alpha": 0.05 / 120, "markets_per_policy": 50000, "sample_source": "Original risk_headline seed plan and sample manifest; separate comparison family, no claim of statistical independence between families", "capacity_tolerance": 1e-12},
        "expansion_rule": "If any selected expanded-domain policy reaches 2, report boundary reached. Domain 3 is an additional, separately disclosed sensitivity and cannot replace domain 2 or reuse its family sizes.",
        "source_files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in SOURCES.items()},
        "runner_sha256": sha256(__file__),
    }
    p["protocol_sha256"] = stable_hash(p)
    return p


def run_group(task):
    seed, rho, out_dir, protocol = task
    out_dir = Path(out_dir)
    tag = f"root_{seed}_rho_{rho:+.1f}"
    checkpoint = out_dir / "groups" / f"{tag}.json"
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        if saved.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise AssertionError(f"Checkpoint protocol differs: {checkpoint}")
        return {"group": tag, "reused": True, "checkpoint": str(checkpoint)}
    start = time.monotonic()
    cfg = ModelConfig()
    frozen_frame = read_csv(SOURCES["frozen_policies"])
    frozen_rows = {name: one(frozen_frame, root_seed=seed, rho=rho, mechanism=name) for name in FROZEN_CLASSES}
    base = {name: _load_rank_policy(row, cfg) for name, row in frozen_rows.items()}
    fit_seed, selection_seed = int(frozen_rows["RAAP"].fit_seed), int(frozen_rows["RAAP"].selection_seed)
    fit = sample_markets(800, cfg, rho, fit_seed)
    selection = sample_markets(1800, cfg, rho, selection_seed)
    fit_hash, selection_hash = market_sample_hash(fit), market_sample_hash(selection)
    checks = []
    sample_identity = {
        "fit": {"seed": fit_seed, "original_hash": frozen_rows["RAAP"].fit_hash, "actual_hash": fit_hash, "byte_identical": str(frozen_rows["RAAP"].fit_hash) == fit_hash},
        "selection": {"seed": selection_seed, "original_hash": frozen_rows["RAAP"].selection_hash, "actual_hash": selection_hash, "byte_identical": str(frozen_rows["RAAP"].selection_hash) == selection_hash},
    }
    selection_prepared = {p.kappa: prepare_markets(selection, cfg, p.kappa, 2.0) for p in base.values()}
    selection_base = {}
    fit_boundary_diagnostics = []
    for name, p in base.items():
        fit_checks, fit_diagnostic = audit_fit(prepare_markets(fit, cfg, p.kappa, 2.0), p, frozen_rows[name], cfg)
        checks.extend(fit_checks)
        if fit_diagnostic is not None:
            fit_boundary_diagnostics.append(fit_diagnostic)
        out = evaluate_policy_omega(selection_prepared[p.kappa], p, 6.0, omega=1.0, cfg=cfg)
        selection_base[name] = metrics(out)
        for metric, value in _outcome_stats(out, 12.0, 6.0, 1.0).items():
            checks.append({"stage": "selection", "class": name, "metric": metric, "abs_error": close(value, getattr(frozen_rows[name], "selection_" + metric), f"{name}.selection_{metric}")})
    finalists = {"RAAP": [base[x] for x in FROZEN_CLASSES], "reputation_uniform": [base["reputation_uniform"]]}
    profiles, candidate_records = [], []
    for index, kappa in enumerate(protocol["new_weights"], start=1):
        prepared_fit = prepare_markets(fit, cfg, kappa, 2.0)
        prepared_selection = prepare_markets(selection, cfg, kappa, 2.0)
        selection_prepared[kappa] = prepared_selection
        grid = build_refined_threshold_grid(prepared_fit.sorted_scores, n_buyers=16, eps_design=0.04, refined_points=121, legacy_points=61, upper_quantile=0.995, include_switches=True)
        coeffs = estimate_coefficients_on_grid(prepared_fit, grid, sla=MARGIN_ONLY)
        tiered = top_candidates_omega(candidates_for_table_omega(coeffs, kappa, 6.0, cfg, True, "RAAP", omega=1.0), 5)
        uniform = top_candidates_omega(candidates_for_table_omega(coeffs, kappa, 6.0, cfg, False, "reputation_uniform", omega=1.0), 5)
        for origin, pool in (("tiered", tiered), ("uniform", uniform)):
            for p in pool:
                selected_out = evaluate_policy_omega(prepared_selection, p, 6.0, omega=1.0, cfg=cfg)
                candidate_records.append({"root_seed": seed, "rho": rho, "origin": origin, "weight": kappa, "policy": policy_record(p), "selection_metrics": metrics(selected_out)})
        for name, pool in (("RAAP", tiered + uniform), ("reputation_uniform", uniform)):
            p, selected_out = select_on_holdout_omega(pool, selection_prepared, 6.0, omega=1.0, cfg=cfg, tolerance_fraction=0.0)
            finalists[name].append(p)
            profiles.append({"root_seed": seed, "rho": rho, "class": name, "kappa": kappa, "threshold_grid_count": len(grid.values), "candidate_count": len(pool), "policy": policy_record(p), "selection_metrics": metrics(selected_out)})
        if index % 20 == 0:
            print(f"{tag}: searched {index}/120 added weights ({time.monotonic()-start:.1f}s)", flush=True)
    selected, selection_extended = {}, {}
    for name in CLASSES:
        p, out = select_on_holdout_omega(finalists[name], selection_prepared, 6.0, omega=1.0, cfg=cfg, tolerance_fraction=0.0)
        selected[name], selection_extended[name] = p, metrics(out)
        if selection_extended[name]["J"] + 1e-10 < selection_base[name]["J"]:
            raise AssertionError("Expanded candidate set lowered the selection objective")
    # Selection is now irrevocably frozen. No confirmation/risk sample was used above.
    freeze = {"schema": "raap-kappa-selection-freeze-v1", "protocol_sha256": protocol["protocol_sha256"], "root_seed": seed, "rho": rho, "fit_seed": fit_seed, "selection_seed": selection_seed, "fit_hash": fit_hash, "selection_hash": selection_hash, "baseline_policies": {n: policy_record(base[n]) for n in CLASSES}, "expanded_policies": {n: policy_record(selected[n]) for n in CLASSES}, "selection_baseline": {n: selection_base[n] for n in CLASSES}, "selection_expanded": selection_extended, "checks": checks, "boundary_reached": any(np.isclose(p.kappa, 2.0, atol=1e-12, rtol=0) for p in selected.values())}
    freeze["sample_identity"] = sample_identity.copy()
    freeze["fit_boundary_diagnostics"] = fit_boundary_diagnostics
    freeze["selection_freeze_sha256"] = stable_hash(freeze)
    write_json(out_dir / "selection_freezes" / f"{tag}.json", freeze)
    write_json(out_dir / "candidates" / f"{tag}.json", {"protocol_sha256": protocol["protocol_sha256"], "profiles": profiles, "candidates": candidate_records})
    del selection_prepared, fit, selection
    economic_plan = one(read_csv(SOURCES["economic_plan"]), task="headline", root_seed=seed, rho=rho)
    economic_manifest = one(read_csv(SOURCES["economic_manifest"]), group_id=economic_plan.group_id)
    economic_sample = sample_markets(int(economic_plan.markets), cfg, rho, int(economic_plan.seed))
    economic_hash = streaming_market_hash(economic_sample)
    sample_identity["confirmation"] = {"seed": int(economic_plan.seed), "original_hash": economic_manifest.sample_hash, "actual_hash": economic_hash, "byte_identical": economic_hash == economic_manifest.sample_hash}
    expected_economic = read_csv(SOURCES["economic_results"])
    economic_records = []
    for domain, policies in (("baseline_1", base), ("expanded_2", selected)):
        for name in CLASSES:
            p = policies[name]
            measured = evaluate_economic(economic_sample, cfg, behavior(p), lam=6.0, gamma=2.0, omega=1.0)
            measured.pop("loads")
            if domain == "baseline_1":
                old = one(expected_economic, task="headline", root_seed=seed, rho=rho, policy_class=name)
                if old.source_policy_hash != frozen_rows[name].policy_hash:
                    raise AssertionError("Baseline policy hash is not the formal headline policy")
                for metric in ("J", "R", "L", "O_C", "mean_admission", "mean_commitment", "buyer_surplus", "gross_value", "social_welfare"):
                    checks.append({"stage": "confirmation", "class": name, "metric": metric, "abs_error": close(measured[metric], getattr(old, metric), f"{name}.{metric}")})
            economic_records.append({"root_seed": seed, "rho": rho, "domain": domain, "policy_class": name, "kappa": p.kappa, "reserve": p.reserve, "reserve_quantile": p.reserve_quantile, "quota_vector": p.quota.tolist(), "policy_behavior_hash": stable_hash(behavior(p)), "source_policy_hash": frozen_rows[name].policy_hash if domain == "baseline_1" else None, "selection_J": selection_base[name]["J"] if domain == "baseline_1" else selection_extended[name]["J"], "sample_group_id": economic_plan.group_id, "sample_seed": int(economic_plan.seed), "sample_hash": economic_hash, "markets": int(economic_plan.markets), **measured})
    del economic_sample
    risk_plan = one(read_csv(SOURCES["risk_plan"]), task="risk_headline", root_seed=seed, rho=rho)
    risk_manifest = one(read_csv(SOURCES["risk_manifest"]), group_id=risk_plan.group_id)
    risk_sample = sample_markets(int(risk_plan.markets), cfg, rho, int(risk_plan.seed))
    risk_hash = streaming_market_hash(risk_sample)
    sample_identity["risk"] = {"seed": int(risk_plan.seed), "original_hash": risk_manifest.sample_hash, "actual_hash": risk_hash, "byte_identical": risk_hash == risk_manifest.sample_hash}
    old_risk_frame = read_csv(SOURCES["risk_results"])
    risk_records = []
    for domain, policies in (("baseline_1", base), ("expanded_2", selected)):
        for name in CLASSES:
            p = policies[name]
            loads = realized_loads(risk_sample, cfg, behavior(p), gamma=2.0, liability_price=6.0)
            stats = exact_risk_record(loads, 12.0, 0.05, pointwise_confidence=0.95, familywise_alpha=0.05, family_size=120)
            if domain == "baseline_1":
                old = one(old_risk_frame, risk_family="headline", root_seed=seed, rho=rho, policy_class=name)
                for key in ("violation_count", "trials", "violation_frequency"):
                    checks.append({"stage": "risk_count", "class": name, "metric": key, "abs_error": close(stats[key], getattr(old, key), f"risk.{name}.{key}", tol=1e-12)})
            risk_records.append({"risk_family": "kappa_domain_2_comparison", "family_size": 120, "familywise_alpha": 0.05, "alpha_per_target": 0.05 / 120, "root_seed": seed, "rho": rho, "domain": domain, "policy_class": name, "kappa": p.kappa, "reserve": p.reserve, "quota_vector": p.quota.tolist(), "policy_behavior_hash": stable_hash(behavior(p)), "sample_group_id": risk_plan.group_id, "sample_seed": int(risk_plan.seed), "sample_hash": risk_hash, "epsilon_report": 0.05, **stats})
    result = {"schema": "raap-kappa-domain-group-v1", "status": "COMPLETE", "protocol_sha256": protocol["protocol_sha256"], "root_seed": seed, "rho": rho, "selection_freeze_sha256": freeze["selection_freeze_sha256"], "boundary_reached": freeze["boundary_reached"], "elapsed_seconds": time.monotonic() - start, "checks": checks, "economic_records": economic_records, "risk_records": risk_records}
    result["sample_identity"] = sample_identity
    result["fit_boundary_diagnostics"] = fit_boundary_diagnostics
    write_json(checkpoint, result)
    return {"group": tag, "reused": False, "elapsed_seconds": result["elapsed_seconds"], "boundary_reached": freeze["boundary_reached"], "checkpoint": str(checkpoint)}


def aggregate(out_dir, protocol):
    documents = [json.loads(p.read_text()) for p in sorted((out_dir / "groups").glob("*.json"))]
    if any(d["protocol_sha256"] != protocol["protocol_sha256"] for d in documents):
        raise AssertionError("Mixed protocol checkpoints")
    for name in ("economic_records", "risk_records"):
        rows = []
        for d in documents:
            for row in d[name]:
                rows.append({k: json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v for k, v in row.items()})
        if rows:
            pd.DataFrame(rows).sort_values(["rho", "root_seed", "domain", "policy_class"]).to_csv(out_dir / f"{name}.csv", index=False, float_format="%.17g")
    status = {"protocol_sha256": protocol["protocol_sha256"], "completed_groups": len(documents), "expected_groups": 30, "complete": len(documents) == 30, "risk_records": sum(len(d["risk_records"]) for d in documents), "boundary_reached_groups": [{"root_seed": d["root_seed"], "rho": d["rho"]} for d in documents if d["boundary_reached"]], "max_baseline_replay_error": max((c["abs_error"] for d in documents for c in d["checks"]), default=None)}
    status["fit_boundary_diagnostic_count"] = sum(len(d.get("fit_boundary_diagnostics", [])) for d in documents)
    status["max_strict_selection_confirmation_risk_replay_error"] = max((c["abs_error"] for d in documents for c in d["checks"] if c["stage"] != "fit"), default=None)
    write_json(out_dir / "run_status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=ROOT_SEEDS)
    parser.add_argument("--rho", type=float, choices=RHOS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = make_protocol()
    protocol_path = out_dir / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text())["protocol_sha256"] != protocol["protocol_sha256"]:
        raise AssertionError("Output directory contains a different protocol/runner; use a new output directory")
    write_json(protocol_path, protocol)
    if args.plan_only:
        print(json.dumps({"protocol": str(protocol_path), "protocol_sha256": protocol["protocol_sha256"], "groups": 30, "new_weights_per_group": 120, "risk_targets": 120}, indent=2), flush=True)
        return
    if not args.aggregate_only:
        tasks = [(seed, rho, str(out_dir), protocol) for seed in (ROOT_SEEDS if args.seed is None else (args.seed,)) for rho in (RHOS if args.rho is None else (args.rho,))]
        if args.workers == 1:
            for task in tasks:
                print(json.dumps(run_group(task)), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_group, task) for task in tasks]
                for future in as_completed(futures):
                    print(json.dumps(future.result()), flush=True)
    print(json.dumps(aggregate(out_dir, protocol), indent=2), flush=True)


if __name__ == "__main__":
    main()
