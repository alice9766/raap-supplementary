from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.revision_root.resolve()
    output = root / "results" / "c2"
    config = json.loads((root / "configs" / "c2_menu_cap_expansion_v1.json").read_text())
    decision = json.loads((output / "c2_decision.json").read_text())
    receipt = json.loads((output / "c2_run_receipt.json").read_text())
    budget = pd.read_csv(output / "c2_seed_budget_results.csv")
    transition = pd.read_csv(output / "c2_transition_seed.csv")
    summary = pd.read_csv(output / "c2_transition_summary.csv")
    diagnostics = pd.read_csv(output / "c2_candidate_cap_diagnostics.csv")
    frozen = json.loads((output / "c2_final_selected_policies.json").read_text())

    expected_cells = len(config["root_seeds"]) * len(config["rho_values"])
    final_names = (
        [row["name"] for row in config["budget_levels"]]
        if decision["entered_second_expansion"]
        else list(config["adaptive_expansion"]["first_transition"])
    )
    errors = []
    if len(budget) != expected_cells * len(final_names):
        errors.append("budget row count mismatch")
    if set(budget["budget_name"]) != set(final_names):
        errors.append("budget labels mismatch")
    if int(budget["previous_candidates_missing"].max()) != 0:
        errors.append("candidate nesting failure")
    if float(transition["absolute_improvement"].min()) < -1e-10:
        errors.append("nested selection objective decreased")
    if int(summary["n_roots"].min()) != len(config["root_seeds"]):
        errors.append("incomplete transition summary")
    if budget["fit_hash"].isna().any() or budget["selection_hash"].isna().any():
        errors.append("missing sample hashes")
    if float(budget.filter(regex="selection_J$")["selection_J"].isna().sum()) > 0:
        errors.append("missing selection objective")
    if len(frozen["policies"]) != expected_cells:
        errors.append("frozen policy count mismatch")
    if frozen["confirmation_or_risk_samples_generated"] is not False:
        errors.append("forbidden sample use recorded")
    if decision["confirmation_or_risk_samples_generated"] is not False:
        errors.append("forbidden sample use in decision")
    if receipt["confirmation_or_risk_samples_generated"] is not False:
        errors.append("forbidden sample use in receipt")
    if diagnostics.empty:
        errors.append("missing cap diagnostics")
    identity_max = 0.0
    stage = "stage_second" if decision["entered_second_expansion"] else "stage_first"
    for path in sorted((output / stage / "runs").glob("*.json")):
        cell = json.loads(path.read_text())
        for row in cell["selected_records"]:
            identity_max = max(
                identity_max,
                float(row["fit_stats"]["objective_identity_max_residual"]),
                float(row["selection_stats"]["objective_identity_max_residual"]),
            )
    if identity_max > 1e-10:
        errors.append("objective identity residual exceeds tolerance")

    validation = {
        "schema": "raap-c2-validation-v1",
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "expected_cells": expected_cells,
        "budget_rows": len(budget),
        "transition_rows": len(transition),
        "summary_rows": len(summary),
        "diagnostic_rows": len(diagnostics),
        "candidate_inclusion_all_pass": int(budget["previous_candidates_missing"].max()) == 0,
        "minimum_selection_improvement": float(transition["absolute_improvement"].min()),
        "objective_identity_max_residual": identity_max,
        "entered_second_expansion": decision["entered_second_expansion"],
        "final_budget_name": decision["final_budget_name"],
        "disposition": decision["disposition"],
        "confirmation_or_risk_samples_generated": False,
        "manuscript_modified": False,
    }
    (output / "c2_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(validation, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
