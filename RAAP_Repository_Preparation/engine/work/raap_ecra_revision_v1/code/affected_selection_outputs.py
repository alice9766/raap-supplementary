from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

import pandas as pd

from affected_selection_common import stable_json_hash


@dataclass
class TaskExecutionReceipt:
    task: str
    status: str
    target_policy_records: int
    new_policy_selections: int
    reused_target_policy_records: int
    checkpoint_files: list[str] = field(default_factory=list)
    output_files: list[str] = field(default_factory=list)
    sample_actions: list[dict[str, Any]] = field(default_factory=list)
    refinement_review_required: bool = False

    def as_record(self) -> dict[str, Any]:
        value = asdict(self)
        value["receipt_sha256"] = stable_json_hash(value)
        return value


def _atomic_replace_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_replace_bytes(path, payload)


def atomic_write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    frame = pd.DataFrame(list(rows))
    payload = frame.to_csv(index=False, float_format="%.17g").encode("utf-8")
    _atomic_replace_bytes(path, payload)


def validate_nested_selection_order(
    rows: Iterable[dict[str, Any]],
    *,
    task: str,
    atol: float = 1e-12,
) -> int:
    checked = 0
    violations: list[tuple[int, float, float]] = []
    for index, row in enumerate(rows):
        if "selected_61_selection_J" not in row or "selected_121_selection_J" not in row:
            raise AssertionError(
                f"{task} record {index} is missing nested selection objectives"
            )
        j61 = float(row["selected_61_selection_J"])
        j121 = float(row["selected_121_selection_J"])
        if not math.isfinite(j61) or not math.isfinite(j121):
            raise AssertionError(
                f"{task} record {index} has a non-finite nested selection objective"
            )
        checked += 1
        if j121 < j61 - float(atol):
            violations.append((index, j61, j121))
    if violations:
        preview = violations[:5]
        raise AssertionError(
            f"{task} violates 61-to-121 selection ordering in "
            f"{len(violations)} records; first violations: {preview}"
        )
    return checked


def checkpoint_is_reusable(
    path: Path,
    *,
    protocol_sha256: str,
    target_key_sha256: str,
    source_sha256: str,
) -> bool:
    if not path.is_file():
        return False
    value = json.loads(path.read_text(encoding="utf-8"))
    return (
        value.get("protocol_sha256") == protocol_sha256
        and value.get("target_key_sha256") == target_key_sha256
        and value.get("source_sha256") == source_sha256
    )


def checkpoint_records_or_none(
    path: Path,
    *,
    protocol_sha256: str,
    target_key_sha256: str,
    source_sha256: str,
) -> list[dict[str, Any]] | None:
    value = checkpoint_payload_or_none(
        path, protocol_sha256=protocol_sha256,
        target_key_sha256=target_key_sha256, source_sha256=source_sha256,
    )
    if value is None:
        return None
    records = value.get("records")
    if not isinstance(records, list):
        raise TypeError(f"checkpoint records are invalid: {path}")
    return [dict(row) for row in records]


def checkpoint_payload_or_none(
    path: Path,
    *,
    protocol_sha256: str,
    target_key_sha256: str,
    source_sha256: str,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    if not checkpoint_is_reusable(
        path, protocol_sha256=protocol_sha256,
        target_key_sha256=target_key_sha256, source_sha256=source_sha256,
    ):
        raise FileExistsError(
            f"refusing to overwrite checkpoint with a different identity: {path}"
        )
    value = json.loads(path.read_text(encoding="utf-8"))
    return value


def write_checkpoint(
    path: Path,
    *,
    protocol_sha256: str,
    target_key_sha256: str,
    source_sha256: str,
    records: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing checkpoint: {path}")
    value = {
        "schema": "raap-affected-selection-checkpoint-v1",
        "protocol_sha256": protocol_sha256,
        "target_key_sha256": target_key_sha256,
        "source_sha256": source_sha256,
        "records": records,
    }
    if extra:
        value.update(extra)
    atomic_write_json(path, value)


def write_task_support_files(
    output: Path,
    *,
    task: str,
    rows: list[dict[str, Any]],
    access_actions: list[dict[str, Any]],
    status: str,
    expected_target: int,
    expected_new: int,
    expected_reused: int,
) -> list[str]:
    order_checked = validate_nested_selection_order(rows, task=task)
    reuse_path = output / "reuse_manifest.csv"
    validation_path = output / "validation.json"
    reuse = [row for row in rows if row.get("selection_provenance") == "reused_c1"]
    new_count = sum(row.get("selection_provenance") == "new" for row in rows)
    if (len(rows), new_count, len(reuse)) != (
        int(expected_target), int(expected_new), int(expected_reused)
    ):
        raise AssertionError(f"{task} completion counts do not match its configuration")
    atomic_write_csv(reuse_path, reuse)
    atomic_write_json(validation_path, {
        "schema": "raap-affected-selection-task-validation-v1",
        "task": task, "status": status, "evaluation_started": False,
        "target_policy_records": len(rows), "new_policy_selections": new_count,
        "reused_target_policy_records": len(reuse),
        "forbidden_actions_called": False,
        "sample_action_count": len(access_actions),
        "nested_selection_order_verified": True,
        "nested_selection_order_records_checked": order_checked,
        "nested_selection_order_atol": 1e-12,
    })
    return [str(reuse_path), str(validation_path)]
