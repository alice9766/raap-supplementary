#!/usr/bin/env python3
"""Independent small-data QA of frozen kappa-domain output; does not run experiments.

Usage: python verify_kappa_outputs_independent.py --results PATH --output-dir PATH
This script imports no RAAP simulation/evaluation/statistics implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, t


RHOS = (-0.4, 0.0, 0.4)
SEEDS = tuple(range(2026071201, 2026071211))
CLASSES = ("RAAP", "reputation_uniform")
DOMAINS = ("baseline_1", "expanded_2")
KEYS = ["root_seed", "rho", "policy_class", "domain"]


def source_path(protocol, name):
    """Resolve archived paths without editing the archived protocol."""
    recorded = protocol["source_files"][name]["path"]
    engine = os.environ.get("RAAP_ENGINE_ROOT")
    if engine:
        marker = "/engine/work/"
        require(marker in recorded, f"cannot remap non-engine source {name}")
        return Path(engine).resolve() / recorded.split(marker, 1)[1]
    return Path(recorded)


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def equal(actual, expected, label, atol=1e-10):
    if isinstance(actual, (str, bool)):
        require(actual == expected, f"{label}: {actual!r} != {expected!r}")
    else:
        require(np.isfinite(actual) and np.isfinite(expected), f"nonfinite {label}")
        require(abs(float(actual) - float(expected)) <= atol,
                f"{label}: {actual!r} != {expected!r}")


def as_bool(value):
    if isinstance(value, str):
        require(value.lower() in {"true", "false"}, "invalid bool string")
        return value.lower() == "true"
    return bool(value)


def behavioral_hash(kappa, reserve, quota):
    obj = {"mechanism": "score_rank_allowance", "kappa": float(kappa),
           "reserve": float(reserve), "quota": [float(v) for v in quota]}
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def ci(values, family=1):
    x = np.asarray(values, dtype=float)
    require(len(x) == 10 and np.isfinite(x).all(), "each economic CI needs 10 finite roots")
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    half = float(t.ppf(1 - 0.05 / (2 * family), len(x) - 1) * se)
    return mean, mean - half, mean + half


def verify_grid(frame, name):
    require(not frame.duplicated(KEYS).any(), f"duplicate policy slots in {name}")
    actual = set(map(tuple, frame[KEYS].itertuples(index=False, name=None)))
    expected = set(itertools.product(SEEDS, RHOS, CLASSES, DOMAINS))
    require(actual == expected, f"{name} slot mismatch: missing={expected-actual}, extra={actual-expected}")


def verify_replay_records(results, protocol):
    """Keep diagnosed fit residuals visible; never call them strict replays."""
    allowed = set(protocol.get("fit_boundary_policy_hashes", []))
    require(len(allowed) == 5, "expected exactly five prespecified fit-edge policy hashes")
    all_checks, diagnostics = [], []
    documents = [json.loads(p.read_text()) for p in sorted((results / "groups").glob("*.json"))]
    require(len(documents) == 30, "replay audit requires all 30 completed groups")
    expected_counts = {"fit": 24, "selection": 24, "confirmation": 18, "risk_count": 6}
    for doc in documents:
        require(doc["status"] == "COMPLETE", "incomplete group in replay audit")
        equal(doc["protocol_sha256"], protocol["protocol_sha256"], "group protocol")
        group_diagnostics = doc.get("fit_boundary_diagnostics", [])
        for stage, n in expected_counts.items():
            require(sum(c["stage"] == stage for c in doc["checks"]) == n,
                    f"unexpected replay check count for {stage}")
        flagged_classes = set()
        for d in group_diagnostics:
            require(d["policy_hash"] in allowed, "unregistered fit-edge exception")
            require(d["nextafter_steps"] in (1, 2), "fit-edge shift exceeds two ULPs")
            shifted = float(d["original_reserve"])
            for _ in range(d["nextafter_steps"]):
                shifted = float(np.nextafter(shifted, np.inf))
            require(shifted == d["diagnostic_reserve"], "diagnostic reserve is not nextafter copy")
            require(float(d["original_reserve"]).hex() == d["original_reserve_hex"], "original reserve hex mismatch")
            require(shifted.hex() == d["diagnostic_reserve_hex"], "diagnostic reserve hex mismatch")
            require(float(d["score"]).hex() == d["score_hex"], "fit score hex mismatch")
            require(d["original_reserve"] <= d["score"] < shifted, "diagnosed score does not cross threshold")
            require(d["policy_used_for_selection_unchanged"] is True, "diagnostic changed selected policy")
            require(len(d["actual_statistics"]) == len(d["diagnostic_statistics"]) == 8,
                    "expected all eight metrics in edge diagnosis")
            for m, value in d["actual_statistics"].items():
                err = abs(value - d["original_statistics"][m])
                equal(err, d["actual_absolute_errors"][m], "actual fit error", atol=1e-14)
                derr = abs(d["diagnostic_statistics"][m] - d["original_statistics"][m])
                equal(derr, d["diagnostic_absolute_errors"][m], "diagnostic fit error", atol=1e-14)
                require(derr <= 1e-8, "diagnostic fails original metric tolerance")
            equal(d["actual_statistics"]["admission_count"] - d["original_statistics"]["admission_count"],
                  1 / 800, "fit boundary admission difference", atol=1e-12)
            require(max(d["actual_absolute_errors"].values()) > 1e-8,
                    "exception is not an actual strict-replay discrepancy")
            diagnostics.append({"root_seed": doc["root_seed"], "rho": doc["rho"], **d})
        for c in doc["checks"]:
            require(np.isfinite(c["abs_error"]) and c["abs_error"] >= 0, "nonfinite replay residual")
            status = c.get("replay_status", "within_tolerance")
            if status == "documented_fit_boundary_difference":
                require(c["stage"] == "fit" and group_diagnostics, "edge exception outside fit")
                flagged_classes.add(c["class"])
            else:
                require(status == "within_tolerance", "unknown replay status")
                require(c["abs_error"] <= (1e-12 if c["stage"] == "risk_count" else 1e-8),
                        "strict stage exceeded original tolerance")
            all_checks.append({"root_seed": doc["root_seed"], "rho": doc["rho"], **c})
        require(len(flagged_classes) == len(group_diagnostics), "diagnostic/check count mismatch")
    require(len(diagnostics) == 5 and {d["policy_hash"] for d in diagnostics} == allowed,
            "five documented fit-edge policies do not match prespecified list")
    return pd.DataFrame(all_checks), diagnostics


def canonical_policy_mapping(protocol, e, r):
    """Distinguish original fitted-policy identity from final headline serialization."""
    frozen_path = source_path(protocol, "frozen_policies")
    family_path = frozen_path.parents[1] / "final_policy_freeze_v1/final_headline_policy_family.csv"
    with frozen_path.open(newline="") as f:
        frozen = list(csv.DictReader(f))
    with family_path.open(newline="") as f:
        family = list(csv.DictReader(f))
    canonical = {(int(x["root_seed"]), float(x["rho"]), x["policy_class"]): x for x in family}
    original_e = pd.read_csv(source_path(protocol, "economic_results"), float_precision="round_trip")
    original_r = pd.read_csv(source_path(protocol, "risk_results"), float_precision="round_trip")
    rows = []
    for x in frozen:
        if x["mechanism"] not in (*CLASSES, "rank_allowance"):
            continue
        seed, rho, name = int(x["root_seed"]), float(x["rho"]), x["mechanism"]
        h = canonical[(seed, rho, name)]
        b = json.loads(h["behavior_json"])
        fitted_kappa, reserve, quota = round(float(x["kappa"]), 12), float(x["reserve"]), json.loads(x["quota_vector"])
        require(reserve == b["reserve"] and quota == b["quota"], "canonical reserve/quota mismatch")
        require(x["policy_hash"] == h["source_policy_hash"], "canonical provenance hash mismatch")
        row = {"root_seed": seed, "rho": rho, "policy_class": name,
               "source_policy_hash": x["policy_hash"], "canonical_behavior_hash": h["behavior_hash"],
               "fitted_kappa": fitted_kappa, "canonical_kappa": b["kappa"],
               "fitted_kappa_hex": fitted_kappa.hex(), "canonical_kappa_hex": float(b["kappa"]).hex(),
               "kappa_abs_difference": abs(fitted_kappa - b["kappa"]),
               "reserve_exactly_equal": True, "quota_exactly_equal": True,
               "behavior_numerically_identical": fitted_kappa == b["kappa"],
               "fitted_behavior_hash": behavioral_hash(fitted_kappa, reserve, quota)}
        require(row["kappa_abs_difference"] < 1e-14, "nonrounding canonical kappa discrepancy")
        if name in CLASSES:
            eb = e[(e.root_seed == seed) & (e.rho == rho) & (e.policy_class == name) & (e.domain == "baseline_1")]
            rb = r[(r.root_seed == seed) & (r.rho == rho) & (r.policy_class == name) & (r.domain == "baseline_1")]
            oe = original_e[(original_e.task == "headline") & (original_e.root_seed == seed) &
                            (original_e.rho == rho) & (original_e.policy_class == name)]
            ore = original_r[(original_r.risk_family == "headline") & (original_r.root_seed == seed) &
                             (original_r.rho == rho) & (original_r.policy_class == name)]
            require(len(eb) == len(rb) == len(oe) == len(ore) == 1, "canonical replay row missing")
            eb, rb, oe, ore = eb.iloc[0], rb.iloc[0], oe.iloc[0], ore.iloc[0]
            equal(eb.policy_behavior_hash, row["fitted_behavior_hash"], "fitted baseline behavior hash")
            econ_errors = {m: abs(float(eb[m]) - float(oe[m])) for m in
                           ("J", "R", "L", "O_C", "mean_admission", "mean_commitment", "buyer_surplus", "gross_value", "social_welfare")}
            require(max(econ_errors.values()) <= 1e-8, "canonical economic replay failed")
            require(int(rb.violation_count) == int(ore.violation_count), "canonical risk count replay failed")
            row.update({"economic_metric_max_abs_error": max(econ_errors.values()),
                        "risk_count_original": int(ore.violation_count), "risk_count_replayed": int(rb.violation_count),
                        "risk_count_exactly_equal": True,
                        "economic_replay_errors": json.dumps(econ_errors, sort_keys=True, separators=(",", ":"))})
        rows.append(row)
    require(len(rows) == 90, "canonical mapping requires all 90 rank policies")
    return pd.DataFrame(rows)


def run(results: Path, out: Path):
    protocol = json.loads((results / "protocol.json").read_text())
    e = pd.read_csv(results / "economic_records.csv", float_precision="round_trip")
    r = pd.read_csv(results / "risk_records.csv", float_precision="round_trip")
    verify_grid(e, "economic")
    verify_grid(r, "risk")
    require(len(e) == len(r) == 120, "expected 120 economic and risk policy entries")
    require((e["markets"] == 2400).all(), "confirmation sample size differs")
    require((r["trials"] == 50000).all(), "risk sample size differs")
    require((r["family_size"] == 120).all(), "risk family is not M120")
    require((r["risk_family"] == "kappa_domain_2_comparison").all(), "risk family name differs")
    replay_checks, fit_diagnostics = verify_replay_records(results, protocol)
    canonical_mapping = canonical_policy_mapping(protocol, e, r)

    checks = []
    for row in e.itertuples(index=False):
        label = str((row.root_seed, row.rho, row.policy_class, row.domain))
        equal(row.J, row.R - 6 * row.L - row.O_C, "economic identity " + label)
        equal(row.buyer_surplus, row.gross_value - row.R, "buyer surplus " + label)
        equal(row.social_welfare, row.J + row.buyer_surplus, "total welfare " + label)
        q = np.asarray(json.loads(row.quota_vector), dtype=float)
        require(len(q) == 16 and np.isfinite(q).all(), "quota length/finiteness " + label)
        require((q >= 0.5 - 1e-10).all() and (q <= 3 + 1e-10).all(), "quota bounds " + label)
        require((np.diff(q) <= 1e-10).all(), "quota order " + label)
        if row.policy_class == "reputation_uniform":
            require(np.max(q) - np.min(q) <= 1e-10, "nonuniform RU " + label)
        upper = 1.0 if row.domain == "baseline_1" else 2.0
        require(-1e-12 <= row.kappa <= upper + 1e-12, "kappa domain " + label)
        equal(row.policy_behavior_hash, behavioral_hash(row.kappa, row.reserve, q), "behavior hash " + label)

    # Exact binomial bounds independently reconstructed from counts, not from original helper.
    max_cp_error = 0.0
    for row in r.itertuples(index=False):
        x, n = int(row.violation_count), int(row.trials)
        require(0 <= x <= n and x == row.violation_count, "invalid binomial count")
        upper = 1.0 if x == n else float(beta.ppf(1 - 0.05 / 120, x + 1, n - x))
        point = 1.0 if x == n else float(beta.ppf(0.95, x + 1, n - x))
        equal(row.violation_frequency, x / n, "risk frequency", atol=1e-14)
        equal(row.familywise_upper, upper, "CP simultaneous", atol=1e-12)
        equal(row.pointwise_upper, point, "CP pointwise", atol=1e-12)
        equal(row.familywise_confidence, 1 - 0.05 / 120, "CP confidence", atol=1e-14)
        equal(row.alpha_per_target, 0.05 / 120, "CP alpha", atol=1e-14)
        require(as_bool(row.familywise_verified) == (upper <= 0.05), "wrong simultaneous pass flag")
        require(as_bool(row.pointwise_verified) == (point <= 0.05), "wrong pointwise pass flag")
        max_cp_error = max(max_cp_error, abs(row.familywise_upper - upper))

    # Pairing is determined by roots and environments, with common arrays across all four policies.
    for (seed, rho), eg in e.groupby(["root_seed", "rho"]):
        rg = r[(r.root_seed == seed) & (r.rho == rho)]
        for col in ("sample_seed", "sample_hash", "sample_group_id"):
            require(eg[col].nunique() == 1 and rg[col].nunique() == 1,
                    f"pairing {seed}/{rho}: inconsistent {col}")
        require(int(eg.sample_seed.iloc[0]) != int(rg.sample_seed.iloc[0]), "confirmation/risk seed collision")
        # Two independent files must identify identical policies for economic and risk evaluation.
        joined = eg.merge(rg, on=KEYS, suffixes=("_e", "_r"), validate="one_to_one")
        require((joined.policy_behavior_hash_e == joined.policy_behavior_hash_r).all(), "economic/risk policy mismatch")
        freeze_path = results / "selection_freezes" / f"root_{seed}_rho_{rho:+.1f}.json"
        freeze = json.loads(freeze_path.read_text())
        equal(freeze["protocol_sha256"], protocol["protocol_sha256"], "freeze protocol")
        require(len({int(freeze["fit_seed"]), int(freeze["selection_seed"]),
                     int(eg.sample_seed.iloc[0]), int(rg.sample_seed.iloc[0])}) == 4,
                "stage seed collision")
        for name in CLASSES:
            for domain, fkey in (("baseline_1", "baseline_policies"), ("expanded_2", "expanded_policies")):
                ep = eg[(eg.policy_class == name) & (eg.domain == domain)].iloc[0]
                fp = freeze[fkey][name]
                equal(ep.policy_behavior_hash, behavioral_hash(fp["kappa"], fp["reserve"], fp["quota"]), "freeze policy")
            base = eg[(eg.policy_class == name) & (eg.domain == "baseline_1")].iloc[0]
            extended = eg[(eg.policy_class == name) & (eg.domain == "expanded_2")].iloc[0]
            require(extended.selection_J >= base.selection_J - 1e-10, "selection objective decreased")
        # RAAP's selected candidate dominates the available uniform candidate on the selection objective.
        xr = eg[(eg.policy_class == "RAAP") & (eg.domain == "expanded_2")].iloc[0]
        xu = eg[(eg.policy_class == "reputation_uniform") & (eg.domain == "expanded_2")].iloc[0]
        require(xr.selection_J >= xu.selection_J - 1e-10, "RAAP failed to retain new RU candidate")

    pair = e[e.domain == "baseline_1"].merge(e[e.domain == "expanded_2"],
                on=["root_seed", "rho", "policy_class"], suffixes=("_baseline", "_expanded"), validate="one_to_one")
    require((pair.J_baseline > 0).all(), "relative comparison requires positive baseline J here")
    pair["absolute_gain"] = pair.J_expanded - pair.J_baseline
    pair["relative_gain_pct"] = 100 * (pair.J_expanded / pair.J_baseline - 1)
    pair["selection_gain"] = pair.selection_J_expanded - pair.selection_J_baseline
    summary = []
    for (rho, name), g in pair.groupby(["rho", "policy_class"]):
        row = {"rho": rho, "policy_class": name, "repetitions": len(g),
               "mean_kappa_baseline": g.kappa_baseline.mean(), "mean_kappa_expanded": g.kappa_expanded.mean(),
               "expanded_above_one_count": int((g.kappa_expanded > 1 + 1e-12).sum()),
               "expanded_at_two_count": int(np.isclose(g.kappa_expanded, 2, atol=1e-12, rtol=0).sum()),
               "negative_confirmation_gain_count": int((g.absolute_gain < -1e-10).sum()),
               "policy_changed_count": int((g.policy_behavior_hash_baseline != g.policy_behavior_hash_expanded).sum())}
        for metric in ("absolute_gain", "relative_gain_pct"):
            mean, lo, hi = ci(g[metric], 1)
            row.update({metric + "_mean": mean, metric + "_pointwise_lower": lo,
                        metric + "_pointwise_upper": hi})
            if metric == "relative_gain_pct":
                _, slo, shi = ci(g[metric], 6)
                row.update({metric + "_simultaneous6_lower": slo,
                            metric + "_simultaneous6_upper": shi})
        for metric in ("J", "R", "L", "O_C", "mean_admission", "mean_commitment"):
            row[metric + "_baseline_mean"] = float(g[metric + "_baseline"].mean())
            row[metric + "_expanded_mean"] = float(g[metric + "_expanded"].mean())
        summary.append(row)
    # Descriptive original capability comparisons. Rank/posting have no kappa-domain change.
    headline_path = source_path(protocol, "economic_results")
    headline = pd.read_csv(headline_path, float_precision="round_trip")
    comparator_replay_path = results.parent / "rank_posted_confirmation_replay.csv"
    comparator_replay_report = json.loads((results.parent / "rank_posted_confirmation_replay.json").read_text())
    require(comparator_replay_report["status"] == "PASS" and comparator_replay_report["checked_metrics"] == 540,
            "independent rank/posted confirmation replay is missing or failed")
    comparator_replay = pd.read_csv(comparator_replay_path, float_precision="round_trip")
    h = headline[(headline.task == "headline") &
                 headline.policy_class.isin(["rank_allowance", "posted_price"]) &
                 headline.root_seed.isin(SEEDS)].copy()
    require(not h.duplicated(["root_seed", "rho", "policy_class"]).any(), "duplicate official comparator")
    capability_pairs = []
    quota_rows = []
    for (seed, rho, domain), g in e.groupby(["root_seed", "rho", "domain"]):
        rr = g[g.policy_class == "RAAP"].iloc[0]
        uu = g[g.policy_class == "reputation_uniform"].iloc[0]
        hg = h[(h.root_seed == seed) & (h.rho == rho)]
        require(len(hg) == 2, "missing rank/posted official comparators")
        require((hg.sample_seed == rr.sample_seed).all(), "official comparator confirmation seed mismatch")
        require((hg.sample_group_id == rr.sample_group_id).all(), "official comparator sample group mismatch")
        cr = comparator_replay[(comparator_replay.root_seed == seed) & (comparator_replay.rho == rho)]
        require(len(cr) == 2 and (cr.actual_sample_hash == rr.sample_hash).all(),
                "rank/posted replay arrays differ from current paired confirmation arrays")
        require(cr.all_within_1e_8.map(as_bool).all(), "rank/posted denominator replay failed")
        kr = hg[hg.policy_class == "rank_allowance"].iloc[0]
        pp = hg[hg.policy_class == "posted_price"].iloc[0]
        require(min(kr.J, pp.J, uu.J) > 0, "nonpositive capability denominator")
        for metric, baseline_j in (("reputation", kr.J), ("allowance", uu.J), ("joint", pp.J)):
            capability_pairs.append({"root_seed": seed, "rho": rho, "domain": domain,
                                     "capability": metric, "RAAP_J": rr.J, "baseline_J": baseline_j,
                                     "absolute_difference": rr.J - baseline_j,
                                     "relative_gain_pct": 100 * (rr.J / baseline_j - 1)})
        for row in g.itertuples(index=False):
            q = [float(v) for v in json.loads(row.quota_vector)]
            quota_rows.append({"root_seed": seed, "rho": rho, "domain": domain,
                               "policy_class": row.policy_class, "quota_vector": json.dumps(q, separators=(",", ":")),
                               "distinct_levels": len(set(round(v, 9) for v in q)),
                               "kappa": row.kappa, "above_one": row.kappa > 1 + 1e-12,
                               "at_domain_upper": abs(row.kappa - (1 if domain == "baseline_1" else 2)) <= 1e-12})
    cap = pd.DataFrame(capability_pairs)
    cap_summary = cap.groupby(["rho", "domain", "capability"], as_index=False).agg(
        repetitions=("root_seed", "count"), mean_relative_gain_pct=("relative_gain_pct", "mean"),
        mean_absolute_difference=("absolute_difference", "mean"))
    risk_summary = []
    for (rho, name, domain), g in r.groupby(["rho", "policy_class", "domain"]):
        risk_summary.append({"rho": rho, "policy_class": name, "domain": domain,
                             "policies": len(g), "verified": int(g.familywise_verified.map(as_bool).sum()),
                             "mean_frequency": g.violation_frequency.mean(),
                             "max_frequency": g.violation_frequency.max(),
                             "max_simultaneous_upper": g.familywise_upper.max(), "family_size": 120})
    out.mkdir(parents=True, exist_ok=True)
    pair.to_csv(out / "independent_paired_records.csv", index=False, float_format="%.17g")
    pd.DataFrame(summary).to_csv(out / "independent_economic_summary.csv", index=False, float_format="%.17g")
    pd.DataFrame(risk_summary).to_csv(out / "independent_risk_summary.csv", index=False, float_format="%.17g")
    cap.to_csv(out / "independent_capability_pairs.csv", index=False, float_format="%.17g")
    cap_summary.to_csv(out / "independent_capability_summary.csv", index=False, float_format="%.17g")
    pd.DataFrame(quota_rows).to_csv(out / "independent_quota_structures.csv", index=False, float_format="%.17g")
    replay_checks.to_csv(out / "independent_replay_checks.csv", index=False, float_format="%.17g")
    (out / "independent_fit_boundary_diagnostics.json").write_text(json.dumps(fit_diagnostics, ensure_ascii=False, indent=2) + "\n")
    canonical_mapping.to_csv(out / "canonical_policy_mapping.csv", index=False, float_format="%.17g")
    canonical_mapping[~canonical_mapping.behavior_numerically_identical].to_csv(
        out / "canonical_policy_rounding_differences.csv", index=False, float_format="%.17g")
    result = {"status": "PASS", "economic_records": len(e), "risk_records": len(r),
              "paired_records": len(pair), "primary_comparisons": 6, "risk_family_size": 120,
              "max_independent_CP_error": max_cp_error,
              "fit_replay": {"policies": 90, "strict_replays": 85, "documented_boundary_differences": 5,
                             "max_actual_fit_residual": float(replay_checks[replay_checks.stage == "fit"].abs_error.max()),
                             "policy_thresholds_changed": False},
              "canonical_policy_mapping": {"rank_policies": len(canonical_mapping),
                       "sub_float_precision_kappa_differences": int((~canonical_mapping.behavior_numerically_identical).sum()),
                       "all_baseline_confirmation_metrics_within_1e_8": True, "all_baseline_risk_counts_exact": True},
              "official_comparator_replay": {"policies": 60, "metrics": 540,
                      "max_abs_error": comparator_replay_report["max_abs_error"],
                      "current_confirmation_sample_hashes_match": True},
              "scope": "Independent arithmetic, pairing, policy identity, binomial bounds, and Student-t CIs; no experiment rerun.",
              "CI_scope": "Primary relative gain: six environment/class comparisons, M6 Bonferroni. Absolute gain: pointwise 95% only. Capability summaries are descriptive. No simultaneous claim for a domain-3 family.",
              "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                         (results / "protocol.json", results / "economic_records.csv", results / "risk_records.csv")}}
    (out / "independent_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    run(args.results.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
