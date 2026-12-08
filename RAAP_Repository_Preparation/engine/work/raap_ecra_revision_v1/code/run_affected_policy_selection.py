from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, Sequence

from affected_selection_common import (
    SampleAccessRecorder,
    read_json,
    sha256_file,
    stable_json_hash,
    write_json,
)
from affected_selection_outputs import atomic_write_json
from affected_selection_sources import ensure_package_imports
from affected_selection_registry import (
    ADAPTER_MODULES,
    TASK_ORDER,
    load_registry,
    target_records_for_task,
    validate_registry,
)


def require_execution_activation(revision_root: Path, master: dict[str, Any]) -> dict[str, Any]:
    execution = master["execution"]
    activation_path = revision_root / execution["requires_activation_file"]
    if not activation_path.is_file():
        raise PermissionError(
            "affected-policy searches are not approved: activation file is absent"
        )
    activation = read_json(activation_path)
    if activation.get("status") != execution["activation_status"]:
        raise PermissionError("affected-policy search activation status is invalid")
    return activation


def require_kernel_protocol_lock(
    revision_root: Path, master: dict[str, Any]
) -> dict[str, Any]:
    relative = master["execution"]["kernel_protocol_lock"]
    lock_path = revision_root / relative
    if not lock_path.is_file():
        raise PermissionError("affected-selection kernel protocol lock is absent")
    lock = read_json(lock_path)
    if lock.get("status") != "LOCKED_BEFORE_AFFECTED_SELECTION_RESULTS":
        raise PermissionError("affected-selection kernel protocol lock is invalid")
    protocol_path = revision_root / str(lock["protocol_file"])
    if sha256_file(protocol_path) != str(lock["protocol_sha256"]):
        raise PermissionError("affected-selection kernel protocol changed after lock")
    protocol = read_json(protocol_path)
    if protocol.get("status") != "LOCKED_BEFORE_AFFECTED_SELECTION_RESULTS":
        raise PermissionError("affected-selection kernel protocol status is invalid")
    for relative, expected in protocol["implementation_hashes"].items():
        path = revision_root / str(relative)
        if not path.is_file() or sha256_file(path) != str(expected):
            raise PermissionError(
                f"affected-selection implementation changed after lock: {relative}"
            )
    source_manifest_path = revision_root / str(protocol["source_hash_manifest"])
    source_manifest_sha = sha256_file(source_manifest_path)
    if source_manifest_sha != str(protocol["source_hash_manifest_sha256"]):
        raise PermissionError("affected-selection source manifest changed after lock")
    if source_manifest_sha != str(lock["source_hash_manifest_sha256"]):
        raise PermissionError("kernel lock and source manifest differ")
    source_manifest = read_json(source_manifest_path)
    for source_text, expected in source_manifest["files"].items():
        source = Path(source_text)
        if not source.is_file() or sha256_file(source) != str(expected):
            raise PermissionError(
                f"affected-selection source changed after lock: {source}"
            )
    if lock.get("activation_file_present") is not False:
        raise PermissionError("kernel protocol must have been locked before activation")
    checkpoint_protocols = protocol.get(
        "checkpoint_resume_protocol_sha256_by_task", {}
    )
    if not isinstance(checkpoint_protocols, dict):
        raise PermissionError("checkpoint resume protocol mapping is invalid")
    unknown_tasks = set(checkpoint_protocols).difference(TASK_ORDER)
    if unknown_tasks:
        raise PermissionError(
            f"checkpoint resume protocol mapping has unknown tasks: {unknown_tasks}"
        )
    lock = dict(lock)
    lock["checkpoint_protocol_sha256_by_task"] = {
        str(task): str(value) for task, value in checkpoint_protocols.items()
    }
    return lock


def build_target_plan(
    revision_root: Path,
    package_root: Path,
    tasks: Sequence[str],
) -> dict[str, Any]:
    ensure_package_imports(package_root)
    registry_summary = validate_registry(revision_root, package_root)
    master, configs = load_registry(revision_root)
    selected: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        if task not in TASK_ORDER:
            raise KeyError(f"unknown task: {task}")
        selected[task] = target_records_for_task(task, configs[task], package_root)

    task_counts = {
        task: {
            "target_policy_records": len(records),
            "new_policy_selections": sum(
                row["selection_provenance"] == "new" for row in records
            ),
            "reused_target_policy_records": sum(
                row["selection_provenance"] == "reused_c1" for row in records
            ),
        }
        for task, records in selected.items()
    }
    plan = {
        "schema": "raap-affected-selection-target-plan-v1",
        "protocol_id": master["protocol_id"],
        "stage": master["stage"],
        "status": "PLANNED_NOT_EXECUTED",
        "tasks": list(tasks),
        "task_counts": task_counts,
        "registry_summary": registry_summary,
        "target_records": selected,
    }
    plan["plan_sha256"] = stable_json_hash(plan)
    return plan


def execute_approved_tasks(
    revision_root: Path,
    package_root: Path,
    tasks: Sequence[str],
    workers: int = 1,
) -> None:
    ensure_package_imports(package_root)
    master, configs = load_registry(revision_root)
    lock = require_kernel_protocol_lock(revision_root, master)
    require_execution_activation(revision_root, master)
    receipts = []
    for task in tasks:
        sample_access = SampleAccessRecorder()
        module = importlib.import_module(ADAPTER_MODULES[task])
        executor = getattr(module, "execute_selection", None)
        if executor is None:
            raise RuntimeError(
                f"selection executor has not been installed for task: {task}"
            )
        receipt = executor(
            config=configs[task], revision_root=revision_root,
            package_root=package_root, access=sample_access,
            protocol_sha256=str(
                lock["checkpoint_protocol_sha256_by_task"].get(
                    task, lock["protocol_sha256"]
                )
            ),
            workers=int(workers),
        )
        sample_access.assert_fit_select_only()
        receipts.append(receipt.as_record())
    atomic_write_json(
        revision_root / "results" / "affected_selection_v1" / "execution_receipts.json",
        {
            "schema": master["execution"]["execution_output_schema"],
            "protocol_sha256": str(lock["protocol_sha256"]),
            "evaluation_started": False,
            "receipts": receipts,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plan or run the affected-policy fit-selection stage."
    )
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--task", action="append", choices=TASK_ORDER)
    parser.add_argument("--write-plan", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    revision_root = args.revision_root.resolve()
    package_root = args.package_root.resolve()
    tasks = tuple(args.task or TASK_ORDER)
    plan = build_target_plan(revision_root, package_root, tasks)
    if args.write_plan is not None:
        write_json(args.write_plan.resolve(), plan)
    if args.execute:
        execute_approved_tasks(
            revision_root, package_root, tasks, workers=max(1, int(args.workers))
        )
    summary = {
        "status": plan["status"] if not args.execute else "EXECUTION_COMPLETED",
        "tasks": list(tasks),
        "counts": {
            "target_policy_records": sum(
                row["target_policy_records"] for row in plan["task_counts"].values()
            ),
            "new_policy_selections": sum(
                row["new_policy_selections"] for row in plan["task_counts"].values()
            ),
            "reused_target_policy_records": sum(
                row["reused_target_policy_records"]
                for row in plan["task_counts"].values()
            ),
        },
        "plan_sha256": plan["plan_sha256"],
    }
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
