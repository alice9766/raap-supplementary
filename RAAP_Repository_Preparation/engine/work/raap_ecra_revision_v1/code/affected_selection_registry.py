from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterable

from affected_selection_common import read_json, validate_fit_select_config


TASK_ORDER = (
    "e3_external",
    "campaign_a",
    "g3_capacity",
    "score_quality",
    "additive_score",
    "curvature",
    "hard_cap",
    "common_shock",
)

ADAPTER_MODULES = {
    "e3_external": "affected_tasks.select_e3_external",
    "campaign_a": "affected_tasks.select_campaign_a",
    "g3_capacity": "affected_tasks.select_g3_capacity",
    "score_quality": "affected_tasks.select_score_quality",
    "additive_score": "affected_tasks.select_additive_score",
    "curvature": "affected_tasks.select_curvature",
    "hard_cap": "affected_tasks.select_hard_cap",
    "common_shock": "affected_tasks.select_common_shock",
}


@dataclass(frozen=True)
class TaskCounts:
    target: int
    new: int
    reused: int


def _count(task: str, config: dict[str, Any]) -> TaskCounts:
    target_key = (
        "unique_target_policy_records"
        if task == "score_quality" else "target_policy_records"
    )
    return TaskCounts(
        target=int(config[target_key]),
        new=int(config["new_policy_selections"]),
        reused=int(config["reused_target_policy_records"]),
    )


def load_registry(revision_root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    master_path = revision_root / "configs" / "affected_selection_master_v1.json"
    master = read_json(master_path)
    validate_fit_select_config(master)
    task_paths = master["task_configs"]
    if tuple(task_paths) != TASK_ORDER:
        raise AssertionError("task order or task set differs from the approved design")
    configs = {
        task: read_json(revision_root / relative)
        for task, relative in task_paths.items()
    }
    for task, config in configs.items():
        if config.get("task") != task:
            raise AssertionError(f"task config mismatch: {task}")
        if config.get("stop_after_selected_policy_freeze") is not True:
            raise AssertionError(f"task does not stop after selection: {task}")
    return master, configs


def campaign_a_design_cells(config: dict[str, Any]) -> tuple[tuple[float, float, float], ...]:
    cells: set[tuple[float, float, float]] = set()
    for block in config["design_union"].values():
        for rho, capacity, liability_price in product(
            block["rho"], block["capacity"], block["lambda"]
        ):
            cells.add((float(rho), float(capacity), float(liability_price)))
    return tuple(sorted(cells))


def g3_design_cells(source_config: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    cells: set[tuple[Any, ...]] = set()
    for block in source_config["design_blocks"]:
        cells.update(product(
            tuple(float(x) for x in block["rho"]),
            tuple(float(x) for x in block["tau"]),
            tuple(str(x) for x in block["sla_methods"]),
            tuple(float(x) for x in block["quota_floors"]),
            tuple(float(x) for x in block["omegas"]),
        ))
    return tuple(sorted(cells))


def validate_registry(
    revision_root: Path, package_root: Path
) -> dict[str, Any]:
    master, configs = load_registry(revision_root)
    bridge_tasks = {
        "campaign_a", "g3_capacity", "additive_score", "curvature"
    }
    for task, config in configs.items():
        bridge = config.get("historical_hash_bridge")
        if task in bridge_tasks:
            if not isinstance(bridge, dict) or bridge.get("allowed") is not True:
                raise AssertionError(
                    f"approved historical hash bridge is missing: {task}"
                )
            if bridge.get("preserve_source_and_regenerated_hashes") is not True:
                raise AssertionError(
                    f"historical hashes must be preserved: {task}"
                )
            if bridge.get("require_exact_c1_hash_when_overlap") is not True:
                raise AssertionError(
                    f"C1 overlaps must retain exact hash checks: {task}"
                )
            if float(bridge.get("parent_selection_objective_tolerance", -1.0)) != 1e-10:
                raise AssertionError(
                    f"historical parent-objective tolerance differs: {task}"
                )
        elif bridge is not None:
            raise AssertionError(
                f"historical hash bridge is not approved for task: {task}"
            )
    counts = {task: _count(task, config) for task, config in configs.items()}
    totals = TaskCounts(
        target=sum(x.target for x in counts.values()),
        new=sum(x.new for x in counts.values()),
        reused=sum(x.reused for x in counts.values()),
    )
    expected = master["expected_counts"]
    if totals.target != int(expected["target_policy_records"]):
        raise AssertionError("target policy count mismatch")
    if totals.new != int(expected["new_policy_selections"]):
        raise AssertionError("new policy count mismatch")
    if totals.reused != int(expected["reused_target_policy_records"]):
        raise AssertionError("reused policy-record count mismatch")
    if totals.target != totals.new + totals.reused:
        raise AssertionError("target = new + reused identity failed")

    campaign_cells = campaign_a_design_cells(configs["campaign_a"])
    if len(campaign_cells) != 57:
        raise AssertionError(f"Campaign A must have 57 cells, found {len(campaign_cells)}")
    g3_source = read_json(package_root / configs["g3_capacity"]["source_config"])
    g3_cells = g3_design_cells(g3_source)
    if len(g3_cells) != 68:
        raise AssertionError(f"G3 must have 68 cells, found {len(g3_cells)}")

    hard = configs["hard_cap"]
    common_hard = configs["common_shock"]["path_rules"]["hard_commitment_cap_raap"]
    for item in (hard, common_hard):
        if item["hard_cap_constraint"] != "sum_full_quota_vector_le_capacity":
            raise AssertionError("hard cap must constrain the full quota vector")
        if item["sample_prefix_checks_are_additional_only"] is not True:
            raise AssertionError("sample-prefix checks may only be additional checks")

    search = master["search"]
    if search["report_correction_comparison"] != "31_to_121":
        raise AssertionError("31-to-121 correction comparison is missing")
    if search["continue_refinement_comparison"] != "61_to_121":
        raise AssertionError("61-to-121 continuation comparison is missing")
    return {
        "status": "PASS",
        "counts": {
            "target_policy_records": totals.target,
            "new_policy_selections": totals.new,
            "reused_target_policy_records": totals.reused,
        },
        "campaign_a_unique_cells": len(campaign_cells),
        "g3_unique_cells": len(g3_cells),
        "historical_hash_bridge_tasks": sorted(bridge_tasks),
        "task_counts": {
            task: {"target": value.target, "new": value.new, "reused": value.reused}
            for task, value in counts.items()
        },
    }


def target_records_for_task(
    task: str,
    config: dict[str, Any],
    package_root: Path,
) -> list[dict[str, Any]]:
    import importlib
    import sys

    if task not in ADAPTER_MODULES:
        raise KeyError(f"unknown task: {task}")
    source = str((package_root / "code" / "src").resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    module = importlib.import_module(ADAPTER_MODULES[task])
    records = module.target_records(config, package_root)
    expected = _count(task, config)
    if len(records) != expected.target:
        raise AssertionError(
            f"{task} target count mismatch: {len(records)} != {expected.target}"
        )
    new = sum(row["selection_provenance"] == "new" for row in records)
    reused = sum(row["selection_provenance"] == "reused_c1" for row in records)
    if (new, reused) != (expected.new, expected.reused):
        raise AssertionError(
            f"{task} provenance count mismatch: {(new, reused)} != "
            f"{(expected.new, expected.reused)}"
        )
    return records
