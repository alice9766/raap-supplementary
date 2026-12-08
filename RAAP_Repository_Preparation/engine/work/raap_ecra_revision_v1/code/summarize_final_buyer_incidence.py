from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

from affected_selection_common import read_json
from build_final_shared_evaluation_protocol import CONFIG_RELATIVE
from final_evaluation_common import generate_sample, mean_ci, model_config, read_csv, write_csv


LABELS = ("Q1 (lowest)", "Q2", "Q3", "Q4 (highest)")


def _incidence(samples: Any, behavior: dict[str, Any], cutoffs: np.ndarray) -> list[dict[str, float]]:
    reliability = np.asarray(samples.reliability, dtype=float)
    valuation = np.asarray(samples.valuation, dtype=float)
    score = reliability ** float(behavior["kappa"]) * valuation
    order = np.argsort(-score, axis=1, kind="stable")
    sorted_score = np.take_along_axis(score, order, axis=1)
    sorted_reliability = np.take_along_axis(reliability, order, axis=1)
    admitted = sorted_score >= float(behavior["reserve"])
    allocation = admitted * np.asarray(behavior["quota"], dtype=float)[None, :]
    quartile = np.digitize(sorted_reliability, cutoffs, right=False)
    total_allocation = float(allocation.sum())
    rows = []
    for q in range(4):
        mask = quartile == q
        population = int(mask.sum())
        rows.append({
            "quartile": q + 1,
            "admission_rate": float((admitted & mask).sum()) / population,
            "allowance_share": float((allocation * mask).sum()) / total_allocation,
        })
    return rows


def summarize(revision_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    defaults = config["model_defaults"]
    family = read_csv(revision_root / config["sources"]["headline_family"])
    policies = {
        (int(row["root_seed"]), round(float(row["rho"]), 12), row["policy_class"]): json.loads(row["behavior_json"])
        for row in family if row["policy_class"] in {"RAAP", "rank_allowance"}
    }
    plans = [row for row in read_csv(revision_root / "protocol/FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv")
             if row["task"] == "headline"]
    economic_manifest = {
        row["group_id"]: row for row in read_csv(
            revision_root / config["execution"]["output_directory"] / "economic/sample_manifest.csv"
        )
    }
    cfg = model_config(defaults)
    raw = beta_dist.ppf([0.25, 0.50, 0.75], cfg.reliability_a, cfg.reliability_b)
    cutoffs = cfg.reliability_floor + (1.0 - cfg.reliability_floor) * raw
    seed_rows: list[dict[str, Any]] = []
    for plan in plans:
        root = int(plan["root_seed"])
        rho = round(float(plan["rho"]), 12)
        sample = generate_sample(int(plan["markets"]), cfg, rho, float(plan["tau"]), int(plan["seed"]))
        from ecr_raap.e2_risk import streaming_market_hash
        if streaming_market_hash(sample) != economic_manifest[plan["group_id"]]["sample_hash"]:
            raise AssertionError("reconstructed headline sample does not match the frozen manifest")
        for policy_class in ("RAAP", "rank_allowance"):
            for item in _incidence(sample, policies[(root, rho, policy_class)], cutoffs):
                seed_rows.append({
                    "root_seed": root, "rho": rho, "policy_class": policy_class,
                    "quartile": item["quartile"], "quartile_label": LABELS[item["quartile"] - 1],
                    "admission_rate": item["admission_rate"], "allowance_share": item["allowance_share"],
                    "sample_group_id": plan["group_id"],
                })
    grouped: dict[tuple[float, int], dict[int, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for row in seed_rows:
        grouped[(float(row["rho"]), int(row["quartile"]))][int(row["root_seed"])][row["policy_class"]] = row
    differences = []
    for (rho, quartile), roots in sorted(grouped.items()):
        admission = []
        allowance = []
        for pair in roots.values():
            admission.append(100.0 * (float(pair["RAAP"]["admission_rate"])
                                      - float(pair["rank_allowance"]["admission_rate"])))
            allowance.append(100.0 * (float(pair["RAAP"]["allowance_share"])
                                      - float(pair["rank_allowance"]["allowance_share"])))
        adm = mean_ci(admission)
        share = mean_ci(allowance)
        differences.append({
            "rho": rho, "quartile": quartile, "quartile_label": LABELS[quartile - 1],
            "roots": len(roots),
            "admission_change_pp": adm[0], "admission_ci95_low_pp": adm[1],
            "admission_ci95_high_pp": adm[2],
            "allowance_share_change_pp": share[0], "allowance_share_ci95_low_pp": share[1],
            "allowance_share_ci95_high_pp": share[2],
        })
    output = revision_root / config["execution"]["output_directory"] / "summary"
    write_csv(output / "buyer_incidence_seed_level.csv", seed_rows)
    write_csv(output / "buyer_incidence_differences.csv", differences)
    return {"status": "COMPLETE", "seed_level_rows": len(seed_rows),
            "difference_rows": len(differences), "sample_groups_reused": len(plans)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize buyer incidence on frozen final samples.")
    parser.add_argument("--revision-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.revision_root.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
