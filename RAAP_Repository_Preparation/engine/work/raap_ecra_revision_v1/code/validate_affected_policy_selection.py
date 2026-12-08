from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from affected_selection_common import stable_json_hash, write_json
from affected_selection_registry import TASK_ORDER, load_registry, target_records_for_task, validate_registry


def validate_implementation(revision_root: Path, package_root: Path) -> dict[str, Any]:
    summary = validate_registry(revision_root, package_root)
    master, configs = load_registry(revision_root)
    records = [
        row
        for task in TASK_ORDER
        for row in target_records_for_task(task, configs[task], package_root)
    ]
    provenance = Counter(row["selection_provenance"] for row in records)
    if provenance != Counter({"new": 4440, "reused_c1": 190}):
        raise AssertionError(f"unexpected provenance counts: {provenance}")

    hard_rows = [
        row for row in records
        if row.get("policy_class") == "hard_commitment_cap_raap"
    ]
    if not hard_rows or any(
        row.get("hard_cap_constraint") != "sum_full_quota_vector_le_capacity"
        for row in hard_rows
    ):
        raise AssertionError("every hard-cap target must constrain the full quota vector")

    screening_rows = [row for row in records if row.get("selection_risk_screen")]
    if not screening_rows or any(
        row.get("policy_class") != "correlation_aware_raap"
        for row in screening_rows
    ):
        raise AssertionError("selection-stage risk screening is not scoped correctly")

    activation_path = revision_root / master["execution"]["requires_activation_file"]
    if activation_path.exists():
        raise AssertionError("execution activation must remain absent in this batch")

    report = {
        "schema": "raap-affected-selection-implementation-validation-v1",
        "status": "PASS",
        "execution_status": "NOT_STARTED",
        "counts": summary["counts"],
        "task_counts": summary["task_counts"],
        "hard_cap_target_records": len(hard_rows),
        "selection_risk_screen_target_records": len(screening_rows),
        "activation_file_present": False,
        "note_on_reuse": (
            "190 counts target-task reuse records; source C1 policies may be referenced "
            "by more than one target task"
        ),
    }
    report["report_sha256"] = stable_json_hash(report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate affected-selection setup.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_implementation(args.revision_root.resolve(), args.package_root.resolve())
    if args.output is not None:
        write_json(args.output.resolve(), report)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
