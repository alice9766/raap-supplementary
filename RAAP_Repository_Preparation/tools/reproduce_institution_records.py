"""Recompute Tables 6/D.6 and the institutional risk family from saved records.

This script does not generate markets, select policies, or change archived data.
It uses the 20 paired replications per environment, including the RAAP policy
whose simultaneous risk bound did not confirm compliance with the 5% standard.

Usage from the release root:
    python tools/reproduce_institution_records.py --root . \
        --output-dir results_recomputed/institutions
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, t


H = "original_full_positive_hardcap"
R = "original_raap"
K = "admission_limited_hardcap"
REGIMES = {H: "All-rank hard budget", R: "RAAP", K: "Buyer-cap hard budget"}
ENVIRONMENTS = {-0.4: "Conflict", 0.0: "Independent", 0.4: "Aligned"}
ROOT_SEEDS = set(range(2026071201, 2026071221))
PAIRS = [("budget", R, H), ("admission", K, H), ("institution", K, R)]

# Frozen displayed entries, in the paper's order H, R, K within each environment.
# Columns: payoff, reserve-qualified buyers, served buyers, commitment,
#          no-allowance percentage, revenue, exposure cost, excess cost, U, T.
PUBLISHED_MEANS = {
    -0.4: [
        [42.76, 3.69, 3.69, 5.67, 0, 62.10, 19.34, 0, 36.65, 79.41],
        [54.50, 3.42, 3.42, 8.80, 0, 83.82, 29.30, .03, 54.13, 108.63],
        [55.34, 3.71, 3.18, 9.53, 14.41, 87.01, 31.67, 0, 57.91, 113.25],
    ],
    0.0: [
        [44.59, 3.60, 3.60, 5.61, 0, 60.89, 16.31, 0, 40.18, 84.77],
        [56.41, 3.41, 3.41, 8.77, 0, 81.55, 25.12, .02, 59.97, 116.38],
        [57.20, 3.61, 3.12, 9.37, 13.55, 83.81, 26.61, 0, 63.37, 120.57],
    ],
    0.4: [
        [48.15, 3.76, 3.76, 5.72, 0, 61.99, 13.85, 0, 40.71, 88.85],
        [61.22, 3.47, 3.47, 8.89, 0, 83.20, 21.95, .03, 60.93, 122.14],
        [62.17, 3.77, 3.21, 9.63, 14.95, 86.14, 23.97, 0, 65.07, 127.24],
    ],
}
MEAN_FIELDS = ["payoff", "buyers_meeting_reserve", "buyers_served", "commitment",
               "no_allowance_percent", "revenue", "exposure_cost", "excess_cost",
               "buyer_surplus", "total_net_value"]
PUBLISHED_DIFFERENCES = {
    -0.4: [[11.74, 11.61, 11.87], [12.59, 12.44, 12.74], [.85, .77, .92]],
    0.0: [[11.82, 11.66, 11.98], [12.62, 12.41, 12.82], [.79, .67, .92]],
    0.4: [[13.07, 12.86, 13.29], [14.02, 13.81, 14.23], [.95, .83, 1.07]],
}


def bool_value(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).lower() not in ("true", "false"):
        raise ValueError("Expected a Boolean value")
    return str(value).lower() == "true"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tolerance=1e-9):
    return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results_recomputed/institutions"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output = output.resolve()
    data_dir = root / "experiments/buyer_cap/hardcap/results"
    risk_dir = root / "experiments/institution_risk60/records"
    if output == root or (root / "experiments") in [output, *output.parents]:
        parser.error("Output must be separate from the archived experiment directories")

    inputs = [data_dir / name for name in ["economic_results.csv", "risk_results.csv",
              "three_institution_paired_summary.csv", "institution_explanation_table.csv"]]
    inputs += [risk_dir / "RAAP_Institution_Risk_60.csv",
               risk_dir / "RAAP_Institution_Policies_60.json"]
    for path in inputs:
        if not path.is_file():
            parser.error(f"Missing release input: {path.relative_to(root)}")
    before = {str(path.relative_to(root)): digest(path) for path in inputs}
    economic = pd.read_csv(inputs[0])
    raw_risk = pd.read_csv(inputs[1])
    archived_pairs = pd.read_csv(inputs[2])
    archived_means = pd.read_csv(inputs[3])
    risk60 = pd.read_csv(inputs[4])
    policy_records = json.loads(inputs[5].read_text())["records"]
    policies = {row["policy_id"]: row for row in policy_records}
    checks = []

    def check(name, passed):
        checks.append({"check": name, "passed": bool(passed)})
        if not passed:
            raise ValueError(f"Saved-record validation failed: {name}")

    # The fourth original regime is retained in the archive but is not a new
    # paper comparison. No economic repetition is removed by risk screening.
    check("240 original economic rows", len(economic) == 240)
    check("240 original risk rows", len(raw_risk) == 240)
    for name, frame in [("economic", economic), ("risk", raw_risk)]:
        check(f"unique {name} keys", not frame.duplicated(["rho", "root_seed", "mechanism"]).any())
        check(f"complete {name} root seeds", set(frame.root_seed) == ROOT_SEEDS)
        check(f"four original {name} regimes", set(frame.mechanism) == {*REGIMES, "truncated_raap"})
        check(f"twenty {name} rows per regime/environment",
              frame.groupby(["rho", "mechanism"]).size().eq(20).all())
    check("common confirmation seeds and hashes within every pair",
          economic.groupby(["rho", "root_seed"])[["sample_seed", "sample_hash"]]
          .nunique().eq(1).all().all())
    check("2400 confirmation markets per economic repetition",
          economic.confirmation_markets.eq(2400).all())
    check("payoff identity", np.max(np.abs(economic.J - (economic.R - 6 * economic.L - economic.O_C))) < 1e-9)
    check("net-value identity", np.max(np.abs(economic.social_welfare - economic.buyer_surplus - economic.J)) < 1e-9)

    means, differences, paired_records, rounding = [], [], [], []
    archived_means = archived_means.set_index(["rho", "mechanism"])
    archived_pairs = archived_pairs.set_index(["rho", "comparison"])
    for rho, environment in ENVIRONMENTS.items():
        env = economic[economic.rho == rho]
        for j, (mechanism, regime) in enumerate(REGIMES.items()):
            group = env[env.mechanism == mechanism]
            check(f"all roots for {environment}/{regime}", set(group.root_seed) == ROOT_SEEDS)
            # Denominator is all reserve-qualified buyer observations, not the
            # unweighted mean of the 20 replication-specific percentages.
            qualified = float((group.mean_admission * group.confirmation_markets).sum())
            served = float((group.mean_service_recipients * group.confirmation_markets).sum())
            row = {"rho": rho, "environment": environment, "regime": regime,
                   "mechanism_record_name": mechanism, "replications": len(group),
                   "payoff": float(group.J.mean()),
                   "buyers_meeting_reserve": float(group.mean_admission.mean()),
                   "buyers_served": float(group.mean_service_recipients.mean()),
                   "commitment": float(group.mean_commitment.mean()),
                   "no_allowance_percent": 100 * (qualified - served) / qualified,
                   "revenue": float(group.R.mean()), "exposure_cost": float((6 * group.L).mean()),
                   "excess_cost": float(group.O_C.mean()),
                   "buyer_surplus": float(group.buyer_surplus.mean()),
                   "total_net_value": float(group.social_welfare.mean())}
            old = archived_means.loc[rho, mechanism]
            mapping = {"payoff": "provider_J", "buyers_meeting_reserve": "mean_reserve_qualified_buyers",
                       "buyers_served": "mean_positive_allowance_recipients", "commitment": "mean_commitment",
                       "revenue": "payment_revenue_R", "exposure_cost": "exposure_cost_lambda_L",
                       "excess_cost": "excess_cost_omega_OC", "buyer_surplus": "buyer_surplus_descriptive",
                       "total_net_value": "social_welfare_descriptive"}
            check(f"archived mean report {environment}/{regime}",
                  all(close(row[field], old[column]) for field, column in mapping.items()))
            for field, expected in zip(MEAN_FIELDS, PUBLISHED_MEANS[rho][j]):
                observed = f"{row[field]:.2f}"
                check(f"published mean {environment}/{regime}/{field}", observed == f"{expected:.2f}")
                rounding.append({"table": "6/D.6", "environment": environment, "regime_or_comparison": regime,
                                 "metric": field, "unrounded": row[field], "displayed": observed,
                                 "published": f"{expected:.2f}"})
            means.append(row)
        pivot = env.pivot(index="root_seed", columns="mechanism", values="J").sort_index()
        for j, (comparison, left, right) in enumerate(PAIRS):
            delta = pivot[left] - pivot[right]
            relative = 100 * delta / pivot[right]
            critical = float(t.ppf(1 - .05 / (2 * 3), len(delta) - 1))
            half = critical * float(delta.std(ddof=1)) / math.sqrt(len(delta))
            relative_half = critical * float(relative.std(ddof=1)) / math.sqrt(len(delta))
            row = {"rho": rho, "environment": environment, "comparison": comparison,
                   "left": REGIMES[left], "right": REGIMES[right], "replications": len(delta),
                   "mean_difference": float(delta.mean()), "difference_ci_lower": float(delta.mean() - half),
                   "difference_ci_upper": float(delta.mean() + half),
                   "mean_paired_percent": float(relative.mean()),
                   "percent_ci_lower": float(relative.mean() - relative_half),
                   "percent_ci_upper": float(relative.mean() + relative_half),
                   "comparison_family_size": 3, "simultaneous_confidence": .95}
            old = archived_pairs.loc[rho, comparison]
            check(f"archived paired report {environment}/{comparison}",
                  all(close(row[field], old[field]) for field in ["mean_difference", "difference_ci_lower",
                      "difference_ci_upper", "mean_paired_percent", "percent_ci_lower", "percent_ci_upper"]))
            for field, expected in zip(["mean_difference", "difference_ci_lower", "difference_ci_upper"],
                                       PUBLISHED_DIFFERENCES[rho][j]):
                observed = f"{row[field]:.2f}"
                check(f"published interval {environment}/{comparison}/{field}", observed == f"{expected:.2f}")
                rounding.append({"table": "6 Panel A", "environment": environment,
                                 "regime_or_comparison": comparison, "metric": field,
                                 "unrounded": row[field], "displayed": observed, "published": f"{expected:.2f}"})
            differences.append(row)
            for seed in delta.index:
                paired_records.append({"rho": rho, "environment": environment, "root_seed": int(seed),
                    "comparison": comparison, "left_payoff": float(pivot.loc[seed, left]),
                    "right_payoff": float(pivot.loc[seed, right]), "difference": float(delta.loc[seed]),
                    "relative_difference_percent": float(relative.loc[seed])})

    check("60 RAAP risk records and policies", len(risk60) == len(policies) == 60)
    check("risk family explicitly 60", risk60.family_size.eq(60).all()
          and set(risk60.risk_family_id) == {"institution_raap_60"})
    check("50000 risk markets per policy", risk60.risk_markets.eq(50000).all())
    check("unique risk policies", risk60.policy_id.nunique() == 60)
    risk_index = raw_risk[raw_risk.mechanism == R].set_index(["rho", "root_seed"])
    econ_index = economic[economic.mechanism == R].set_index(["rho", "root_seed"])
    recomputed = []
    for row in risk60.to_dict("records"):
        key = row["rho"], row["root_seed"]
        archived = risk_index.loc[key]
        econ = econ_index.loc[key]
        policy = policies[row["policy_id"]]["source_record"]["final_policy"]
        count, size = int(row["violation_count"]), int(row["risk_markets"])
        point = 1.0 if count == size else float(beta.ppf(.95, count + 1, size - count))
        simultaneous = 1.0 if count == size else float(beta.ppf(1 - .05 / 60, count + 1, size - count))
        frequency = count / size
        check(f"risk record {row['policy_id']}",
              count == archived.violation_count and size == archived.trials
              and row["risk_sample_hash"] == archived.sample_hash
              and close(frequency, row["empirical_frequency"], 1e-14)
              and close(point, row["pointwise_95_upper"], 1e-14)
              and close(simultaneous, row["simultaneous_95_upper"], 1e-14)
              and close(simultaneous, archived.familywise_upper, 1e-14)
              and (simultaneous <= .05) == bool_value(row["simultaneous_pass"]))
        check(f"risk/economic policy pairing {row['policy_id']}",
              all(close(row[field], econ[field]) and close(row[field], policy[field]) for field in ["kappa", "reserve"])
              and json.loads(row["quota_json"]) == json.loads(econ.quota_json) == policy["quota"]
              and row["economic_seed"] == econ.sample_seed
              and row["economic_sample_hash"] == econ.sample_hash
              and bool_value(row["economic_repetition_retained"]))
        recomputed.append({"policy_id": row["policy_id"], "environment": ENVIRONMENTS[row["rho"]],
            "rho": row["rho"], "root_seed": row["root_seed"], "violation_count": count,
            "risk_markets": size, "frequency": frequency, "pointwise_95_upper": point,
            "simultaneous_95_upper": simultaneous, "confirmed": simultaneous <= .05,
            "risk_family_size": 60, "economic_repetition_retained": True})
    computed_risk = pd.DataFrame(recomputed)
    risk_summary = []
    for rho, environment in ENVIRONMENTS.items():
        group = computed_risk[computed_risk.rho == rho]
        expected_passes, expected_max_count = {-0.4: (20, 2183), 0.0: (20, 2244), .4: (19, 2387)}[rho]
        check(f"published risk family {environment}", len(group) == 20
              and set(group.root_seed) == ROOT_SEEDS and group.confirmed.sum() == expected_passes
              and group.violation_count.max() == expected_max_count)
        risk_summary.append({"environment": environment, "rho": rho, "policies": len(group),
            "confirmed_count": int(group.confirmed.sum()), "not_confirmed_count": int((~group.confirmed).sum()),
            "max_violation_count": int(group.violation_count.max()),
            "risk_markets_per_policy": 50000, "max_frequency_percent": float(100 * group.frequency.max()),
            "max_simultaneous_upper_percent": float(100 * group.simultaneous_95_upper.max()),
            "risk_family_size": 60})
    check("all saved inputs unchanged", all(digest(root / path) == value for path, value in before.items()))

    output.mkdir(parents=True, exist_ok=True)
    tables = {"table6_D6_means.csv": means, "table6_paired_intervals.csv": differences,
              "institution_paired_records.csv": paired_records, "published_rounding_checks.csv": rounding,
              "institution_risk60_recomputed.csv": recomputed, "institution_risk_summary.csv": risk_summary}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(output / name, index=False)
    report = {"status": "PASS", "scope": "Tables 6/D.6 and the Appendix D.8 institutional RAAP family",
              "method": "Saved-record aggregation; no market generation or policy search",
              "economic_rows_retained": len(economic), "primary_regime_rows": int(economic.mechanism.isin(REGIMES).sum()),
              "risk_policies": len(risk60), "risk_not_confirmed_count": int((~computed_risk.confirmed).sum()),
              "published_rounded_values_checked": len(rounding), "checks_passed": len(checks),
              "inputs_sha256": before, "input_files_unchanged": True,
              "interval_method": "Paired Student-t; 20 replications; three environments per comparison family; 95% simultaneous confidence",
              "risk_method": "Exact one-sided Clopper-Pearson; per-policy error 0.05/60; all 60 policies retained",
              "output_files": list(tables), "checks": checks}
    (output / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "PASS", "checks_passed": len(checks),
                      "published_values_checked": len(rounding), "output_directory": str(args.output_dir)}))


if __name__ == "__main__":
    main()
