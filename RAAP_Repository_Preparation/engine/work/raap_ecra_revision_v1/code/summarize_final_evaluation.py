from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from affected_selection_common import read_json, sha256_file, write_json
from build_final_shared_evaluation_protocol import CONFIG_RELATIVE
from final_evaluation_common import mean_ci, read_csv, write_csv


def _summary_rows(records: list[dict[str, str]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in records:
        groups[tuple(row[field] for field in key_fields)].append(row)
    out = []
    for key, group in sorted(groups.items()):
        row = dict(zip(key_fields, key))
        row["roots"] = len(group)
        for metric in ("J", "R", "L", "O_C", "violation_frequency", "buyer_surplus", "social_welfare"):
            mean, low, high = mean_ci(float(item[metric]) for item in group)
            row[f"mean_{metric}"] = mean
            row[f"ci95_low_{metric}"] = low
            row[f"ci95_high_{metric}"] = high
        out.append(row)
    return out


def _paired(records: list[dict[str, str]], left: str, right: str, label: str) -> list[dict[str, Any]]:
    by_key = {(int(r["root_seed"]), round(float(r["rho"]), 12), r["policy_class"]): r for r in records}
    out = []
    for rho in sorted({round(float(r["rho"]), 12) for r in records}):
        roots = sorted({int(r["root_seed"]) for r in records if round(float(r["rho"]), 12) == rho})
        absolute, relative = [], []
        for root in roots:
            jl = float(by_key[(root, rho, left)]["J"])
            jr = float(by_key[(root, rho, right)]["J"])
            absolute.append(jl - jr)
            relative.append((jl - jr) / max(abs(jr), 1e-12))
        am, al, ah = mean_ci(absolute)
        rm, rl, rh = mean_ci(relative)
        out.append({"comparison": label, "left": left, "right": right, "rho": rho,
                    "roots": len(roots), "mean_absolute_difference": am,
                    "absolute_ci95_low": al, "absolute_ci95_high": ah,
                    "mean_relative_difference_pct": 100 * rm,
                    "relative_ci95_low_pct": 100 * rl, "relative_ci95_high_pct": 100 * rh})
    return out


def _tier_rows(records: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_key = {(int(r["root_seed"]), round(float(r["rho"]), 12), r["policy_class"]): r for r in records}
    rows = []
    for rho in sorted({round(float(r["rho"]), 12) for r in records}):
        roots = sorted({int(r["root_seed"]) for r in records if round(float(r["rho"]), 12) == rho})
        d21, d32, rel21, rel32 = [], [], [], []
        for root in roots:
            j1 = float(by_key[(root, rho, "reputation_uniform")]["J"])
            j2 = float(by_key[(root, rho, "up_to_two_levels")]["J"])
            j3 = float(by_key[(root, rho, "RAAP")]["J"])
            d21.append(j2 - j1); d32.append(j3 - j2)
            rel21.append((j2 - j1) / max(abs(j1), 1e-12))
            rel32.append((j3 - j2) / max(abs(j2), 1e-12))
        a21 = mean_ci(d21); a32 = mean_ci(d32)
        r21 = mean_ci(rel21); r32 = mean_ci(rel32)
        total = a21[0] + a32[0]
        rows.append({
            "rho": rho, "roots": len(roots),
            "mean_J2_minus_J1": a21[0], "J2_minus_J1_ci95_low": a21[1], "J2_minus_J1_ci95_high": a21[2],
            "mean_J3_minus_J2": a32[0], "J3_minus_J2_ci95_low": a32[1], "J3_minus_J2_ci95_high": a32[2],
            "mean_relative_J2_minus_J1_pct": 100 * r21[0],
            "relative_J2_minus_J1_ci95_low_pct": 100 * r21[1],
            "relative_J2_minus_J1_ci95_high_pct": 100 * r21[2],
            "mean_relative_J3_minus_J2_pct": 100 * r32[0],
            "relative_J3_minus_J2_ci95_low_pct": 100 * r32[1],
            "relative_J3_minus_J2_ci95_high_pct": 100 * r32[2],
            "second_level_share_of_total_differentiation_pct": 100 * a21[0] / total,
            "third_level_share_of_total_differentiation_pct": 100 * a32[0] / total,
            "two_level_practical_closeness_halfwidth_pct": 0.5,
            "two_level_practically_close_to_full": bool(r32[1] >= -0.005 and r32[2] <= 0.005),
        })
    return rows


def _hard_cap_comparison(records: list[dict[str, str]]) -> list[dict[str, Any]]:
    hard = [r for r in records if r["task"] == "hard_cap"]
    groups: dict[tuple[str, int], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in hard:
        groups[(row["cell_id"], int(row["root_seed"]))][row["evaluation_role"]] = row
    by_cell: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (cell, _), pair in groups.items():
        by_cell[cell].append((float(pair["chance_comparator"]["J"]), float(pair["frozen_policy"]["J"])))
    out = []
    for cell, values in sorted(by_cell.items()):
        diff = [chance - hard_value for chance, hard_value in values]
        rel = [(chance - hard_value) / max(abs(hard_value), 1e-12) for chance, hard_value in values]
        a = mean_ci(diff); r = mean_ci(rel)
        out.append({"cell_id": cell, "roots": len(values), "mean_chance_minus_hard_J": a[0],
                    "absolute_ci95_low": a[1], "absolute_ci95_high": a[2],
                    "mean_relative_difference_pct": 100 * r[0],
                    "relative_ci95_low_pct": 100 * r[1], "relative_ci95_high_pct": 100 * r[2]})
    return out


def _risk_summary(records: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in records:
        groups[(row["risk_family"], row["analysis_cell"])].append(row)
    out = []
    for (family, cell), group in sorted(groups.items()):
        formal = [row for row in group if row["formal_family_member"] == "True"]
        evaluated = formal or group
        out.append({
            "risk_family": family, "analysis_cell": cell, "targets": len(group),
            "formal_family_targets": len(formal),
            "mean_violation_frequency": float(np.mean([float(r["violation_frequency"]) for r in group])),
            "maximum_violation_frequency": max(float(r["violation_frequency"]) for r in group),
            "maximum_pointwise_upper": max(float(r["pointwise_upper"]) for r in group),
            "maximum_familywise_upper_formal_targets": max(float(r["familywise_upper"]) for r in evaluated),
            "all_formal_targets_familywise_verified": bool(formal and all(r["familywise_verified"] == "True" for r in formal)),
        })
    return out


def summarize(revision_root: Path) -> dict[str, Any]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    output = revision_root / config["execution"]["output_directory"]
    economic_path = output / "economic" / "economic_results.csv"
    risk_path = output / "risk" / "risk_results.csv"
    economic = read_csv(economic_path)
    risk = read_csv(risk_path)
    summary_dir = output / "summary"
    headline = [r for r in economic if r["task"] == "headline"]
    affected = [r for r in economic if r["task"] != "headline"]
    headline_summary = _summary_rows(headline, ("rho", "policy_class"))
    comparisons = []
    for right, label in (
        ("posted_price", "RAAP_minus_posted"),
        ("reputation_uniform", "RAAP_minus_reputation_uniform"),
        ("rank_allowance", "RAAP_minus_rank_allowance"),
        ("up_to_two_levels", "RAAP_minus_up_to_two_levels"),
        ("strengthened_score_tiered_menu", "RAAP_minus_strengthened_menu"),
        ("original_unconditioned_menu", "RAAP_minus_unconditioned_menu"),
        ("exposure_subtracted", "RAAP_minus_exposure_subtracted"),
    ):
        comparisons.extend(_paired(headline, "RAAP", right, label))
    tiers = _tier_rows(headline)
    affected_summary = _summary_rows(affected, ("task", "analysis_cell"))
    hard = _hard_cap_comparison(affected)
    risk_summary = _risk_summary(risk)
    files = {
        "headline_summary.csv": headline_summary,
        "headline_paired_comparisons.csv": comparisons,
        "tier_comparison.csv": tiers,
        "affected_experiment_summary.csv": affected_summary,
        "hard_cap_comparison.csv": hard,
        "risk_summary.csv": risk_summary,
    }
    for name, rows in files.items():
        write_csv(summary_dir / name, rows)
    headline_risk = [r for r in risk if r["risk_family"] == "headline"]
    common_formal = [r for r in risk if r["risk_family"] == "common_shock_correlation_aware"
                     and r["formal_family_member"] == "True"]
    g3 = [r for r in risk if r["risk_family"] == "g3_capacity"]
    brief = {
        "schema": "raap-final-shared-evaluation-brief-v1",
        "status": "COMPLETE",
        "headline_policy_targets": len(headline),
        "affected_economic_records": len(affected),
        "risk_records": len(risk),
        "headline_risk_familywise_verified": sum(r["familywise_verified"] == "True" for r in headline_risk),
        "headline_risk_targets": len(headline_risk),
        "common_shock_formal_familywise_verified": sum(r["familywise_verified"] == "True" for r in common_formal),
        "common_shock_formal_targets": len(common_formal),
        "g3_familywise_verified": sum(r["familywise_verified"] == "True" for r in g3),
        "g3_targets": len(g3),
        "tier_results": tiers,
        "headline_comparisons": comparisons,
        "manuscript_modified": False,
    }
    write_json(summary_dir / "final_result_brief.json", brief)
    receipt = {"schema": "raap-final-shared-evaluation-summary-receipt-v1", "status": "COMPLETE",
               "summary_files": {name: sha256_file(summary_dir / name) for name in files},
               "brief_sha256": sha256_file(summary_dir / "final_result_brief.json")}
    write_json(summary_dir / "summary_receipt.json", receipt)
    return brief


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize final RAAP evaluation results.")
    parser.add_argument("--revision-root", type=Path, required=True)
    args = parser.parse_args()
    brief = summarize(args.revision_root.resolve())
    print(json.dumps({key: value for key, value in brief.items() if key not in {"tier_results", "headline_comparisons"}}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
