from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

import numpy as np


ALLOWED_SAMPLE_PHASES = frozenset({"fit", "selection", "selection_risk_screen"})
FORBIDDEN_SAMPLE_PHASES = frozenset({"economic_confirmation", "independent_risk"})
ALLOWED_STAGE_ACTIONS = frozenset({"generate", "read", "evaluate"})

T = TypeVar("T")


class SampleAccessError(RuntimeError):
    pass


@dataclass
class SampleAccessRecorder:
    """Route fit-selection sample and evaluation actions through one guard."""

    allowed: frozenset[str] = ALLOWED_SAMPLE_PHASES
    forbidden: frozenset[str] = FORBIDDEN_SAMPLE_PHASES
    calls: list[dict[str, Any]] = field(default_factory=list)

    def invoke(
        self,
        phase: str,
        sampler: Callable[..., T],
        *args: Any,
        label: str | None = None,
        **kwargs: Any,
    ) -> T:
        return self.invoke_action(
            "generate", phase, sampler, *args, label=label, **kwargs
        )

    def invoke_action(
        self,
        action: str,
        phase: str,
        callback: Callable[..., T],
        *args: Any,
        label: str | None = None,
        **kwargs: Any,
    ) -> T:
        operation = str(action)
        role = str(phase)
        event = {
            "action": operation,
            "phase": role,
            "label": str(label or getattr(callback, "__name__", "callback")),
            "called": False,
        }
        if operation not in ALLOWED_STAGE_ACTIONS:
            event["blocked"] = True
            self.calls.append(event)
            raise SampleAccessError(f"unknown stage action: {operation}")
        if role in self.forbidden or role not in self.allowed:
            event["blocked"] = True
            self.calls.append(event)
            raise SampleAccessError(
                f"{operation} is not allowed for sample phase in fit-select stage: {role}"
            )
        value = callback(*args, **kwargs)
        event["called"] = True
        event["blocked"] = False
        self.calls.append(event)
        return value

    def generate(
        self, phase: str, callback: Callable[..., T], *args: Any, **kwargs: Any
    ) -> T:
        return self.invoke_action("generate", phase, callback, *args, **kwargs)

    def read(
        self, phase: str, callback: Callable[..., T], *args: Any, **kwargs: Any
    ) -> T:
        return self.invoke_action("read", phase, callback, *args, **kwargs)

    def evaluate(
        self, phase: str, callback: Callable[..., T], *args: Any, **kwargs: Any
    ) -> T:
        return self.invoke_action("evaluate", phase, callback, *args, **kwargs)

    def assert_fit_select_only(self) -> None:
        forbidden_calls = [
            row for row in self.calls
            if row["phase"] in self.forbidden and bool(row.get("called"))
        ]
        if forbidden_calls:
            raise AssertionError(f"forbidden stage actions occurred: {forbidden_calls}")

    def called_actions(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.calls if bool(row.get("called"))]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_sample_identity(
    source: Mapping[str, Any],
    target: Mapping[str, Any],
    fields: Sequence[str] = (
        "fit_seed", "selection_seed", "fit_hash", "selection_hash"
    ),
) -> None:
    mismatch = {
        name: (source.get(name), target.get(name))
        for name in fields
        if source.get(name) != target.get(name)
    }
    if mismatch:
        raise AssertionError(f"sample identity mismatch: {mismatch}")


def full_vector_hard_cap_total(quota: Iterable[float]) -> float:
    values = np.asarray(tuple(quota), dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("quota must be a nonempty finite vector")
    return float(values.sum())


def full_vector_hard_cap_residual(quota: Iterable[float], capacity: float) -> float:
    if not np.isfinite(float(capacity)):
        raise ValueError("capacity must be finite")
    return max(0.0, full_vector_hard_cap_total(quota) - float(capacity))


def assert_full_vector_hard_cap(
    quota: Iterable[float], capacity: float, tolerance: float = 1e-10
) -> None:
    residual = full_vector_hard_cap_residual(quota, capacity)
    if residual > float(tolerance):
        raise AssertionError(
            "hard-cap violation: the full quota vector has "
            f"sum(d)={full_vector_hard_cap_total(quota):.17g} > C={float(capacity):.17g}"
        )


def _relative_change(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    return (new - old) / np.maximum(np.abs(old), 1e-12)


def refinement_diagnostics(
    objective_31: Sequence[float],
    objective_61: Sequence[float],
    objective_121: Sequence[float],
    continue_threshold_fraction: float = 0.001,
) -> dict[str, Any]:
    j31 = np.asarray(objective_31, dtype=float)
    j61 = np.asarray(objective_61, dtype=float)
    j121 = np.asarray(objective_121, dtype=float)
    if j31.shape != j61.shape or j31.shape != j121.shape or j31.size == 0:
        raise ValueError("31, 61, and 121 objective vectors must share a nonempty shape")
    if not (np.isfinite(j31).all() and np.isfinite(j61).all() and np.isfinite(j121).all()):
        raise ValueError("objective vectors must be finite")
    correction = _relative_change(j121, j31)
    recent = _relative_change(j121, j61)
    recent_mean = float(recent.mean())
    return {
        "report_correction_comparison": "31_to_121",
        "correction_relative_change_mean": float(correction.mean()),
        "correction_absolute_change_mean": float((j121 - j31).mean()),
        "continue_refinement_comparison": "61_to_121",
        "recent_relative_change_mean": recent_mean,
        "recent_absolute_change_mean": float((j121 - j61).mean()),
        "continue_threshold_fraction": float(continue_threshold_fraction),
        "continue_refinement": bool(recent_mean > float(continue_threshold_fraction)),
    }


def validate_fit_select_config(master: Mapping[str, Any]) -> None:
    if master.get("stage") != "FIT_SELECT_FREEZE_ONLY":
        raise AssertionError("master stage must be FIT_SELECT_FREEZE_ONLY")
    access = master.get("sample_access", {})
    if set(access.get("allowed_phases", [])) != set(ALLOWED_SAMPLE_PHASES):
        raise AssertionError("allowed sample phases differ from the approved set")
    if set(access.get("forbidden_phases", [])) != set(FORBIDDEN_SAMPLE_PHASES):
        raise AssertionError("forbidden sample phases differ from the approved set")
    execution = master.get("execution", {})
    for name in (
        "generate_confirmation_seed",
        "generate_confirmation_sample",
        "read_legacy_confirmation_results",
        "generate_risk_seed",
        "generate_risk_sample",
    ):
        if execution.get(name) is not False:
            raise AssertionError(f"{name} must be false")
    if execution.get("stop_after_selected_policy_freeze") is not True:
        raise AssertionError("selection runner must stop after policy freeze")
