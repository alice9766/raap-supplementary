from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from affected_selection_common import read_json
from run_affected_selection_targeted241 import (
    CONFIG_RELATIVE,
    RESULT_RELATIVE,
    build_target_manifest,
)


def validate_plan(
    revision_root: Path, package_root: Path
) -> dict[str, Any]:
    config = dict(read_json(revision_root / CONFIG_RELATIVE))
    config["package_root"] = str(package_root.resolve())
    manifest = build_target_manifest(revision_root, config)
    campaign = [row for row in manifest if row["target_task"] == "campaign_a"]
    g3 = [row for row in manifest if row["target_task"] == "g3_capacity"]
    if (len(campaign), len(g3), len(manifest)) != (50, 70, 120):
        raise AssertionError("targeted-241 task counts differ from 50 + 70 = 120")
    execution = config["execution"]
    if any(bool(execution[key]) for key in (
        "generate_confirmation_sample",
        "generate_confirmation_seed",
        "generate_risk_sample",
        "generate_risk_seed",
    )):
        raise AssertionError("targeted-241 config activates a forbidden sample")
    if execution["stop_after_selected_policy_freeze"] is not True:
        raise AssertionError("targeted-241 does not stop before evaluation")
    return {
        "status": "PASS",
        "target_policy_records": len(manifest),
        "campaign_a_policy_records": len(campaign),
        "g3_policy_records": len(g3),
        "trigger_groups": 12,
        "evaluation_started": False,
    }


def validate_results(revision_root: Path) -> dict[str, Any]:
    result_root = revision_root / RESULT_RELATIVE
    frame = pd.read_csv(result_root / "selected_policies.csv")
    if len(frame) != 120:
        raise AssertionError("targeted-241 result count is not 120")
    if (frame["selected_241_selection_J"] < (
        frame["selected_121_selection_J"] - 1e-12
    )).any():
        raise AssertionError("targeted-241 nested selection ordering failed")
    actions = pd.read_csv(result_root / "sample_action_manifest.csv")
    if not actions.empty and not set(actions["phase"]).issubset({"fit", "selection"}):
        raise AssertionError("targeted-241 accessed a forbidden sample phase")
    frozen = read_json(result_root / "selected_policies_pre_evaluation.json")
    validation = read_json(result_root / "validation.json")
    if frozen.get("evaluation_started") is not False:
        raise AssertionError("targeted-241 evaluation flag is not false")
    if validation.get("nested_selection_order_verified") is not True:
        raise AssertionError("targeted-241 ordering validation is absent")
    return {
        "status": str(validation["status"]),
        "target_policy_records": len(frame),
        "groups_checked": int(validation["groups_checked"]),
        "groups_requiring_further_review": int(
            validation["groups_requiring_further_review"]
        ),
        "evaluation_started": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate the targeted 241-point refinement plan or results."
    )
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    report = (
        validate_results(args.revision_root.resolve())
        if args.results
        else validate_plan(args.revision_root.resolve(), args.package_root.resolve())
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
