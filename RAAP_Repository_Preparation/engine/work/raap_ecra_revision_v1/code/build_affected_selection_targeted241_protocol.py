from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from affected_selection_common import read_json, sha256_file, stable_json_hash, write_json
from run_affected_selection_targeted241 import CONFIG_RELATIVE
from validate_affected_selection_targeted241 import validate_plan


IMPLEMENTATION_FILES = (
    "configs/affected_selection_targeted241_v1.json",
    "code/affected_search_refinement.py",
    "code/affected_selection_common.py",
    "code/affected_selection_engine.py",
    "code/affected_selection_outputs.py",
    "code/affected_selection_sources.py",
    "code/search_grid_refinement.py",
    "code/run_affected_selection_targeted241.py",
    "code/validate_affected_selection_targeted241.py",
    "code/build_affected_selection_targeted241_protocol.py",
    "tests/test_affected_selection_targeted241.py",
)


def _relative_hashes(paths: Iterable[Path], base: Path) -> dict[str, str]:
    return {
        path.relative_to(base).as_posix(): sha256_file(path)
        for path in sorted(set(paths))
    }


def build_protocol(revision_root: Path, package_root: Path) -> dict[str, Path]:
    plan = validate_plan(revision_root, package_root)
    config = read_json(revision_root / CONFIG_RELATIVE)
    activation = revision_root / config["execution"]["activation_file"]
    if activation.exists():
        raise RuntimeError(
            "targeted-241 protocol must be locked before execution activation"
        )

    implementation_paths = [
        (revision_root / relative).resolve()
        for relative in IMPLEMENTATION_FILES
    ]
    missing = [str(path) for path in implementation_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"targeted-241 implementation files are missing: {missing}"
        )

    source_paths = [
        (revision_root / config["sources"]["affected_selection_protocol_lock"]).resolve(),
        (revision_root / config["sources"]["campaign_a_selected_policies"]).resolve(),
        (revision_root / config["sources"]["campaign_a_config"]).resolve(),
        (revision_root / config["sources"]["g3_selected_policies"]).resolve(),
        (revision_root / config["sources"]["g3_config"]).resolve(),
        (package_root / config["g3_capacity"]["source_config"]).resolve(),
    ]
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"targeted-241 source files are missing: {missing}")

    protocol_dir = revision_root / "protocol"
    source_path = protocol_dir / "AFFECTED_SELECTION_TARGETED241_SOURCE_HASHES.json"
    protocol_path = protocol_dir / "AFFECTED_SELECTION_TARGETED241_PROTOCOL.json"
    lock_path = protocol_dir / "AFFECTED_SELECTION_TARGETED241_PROTOCOL_LOCK.json"
    source_manifest = {
        "schema": "raap-affected-selection-targeted241-source-hashes-v1",
        "files": {str(path): sha256_file(path) for path in sorted(source_paths)},
    }
    write_json(source_path, source_manifest)
    protocol = {
        "schema": "raap-affected-selection-targeted241-protocol-v1",
        "protocol_id": config["protocol_id"],
        "stage": config["stage"],
        "status": "LOCKED_BEFORE_TARGETED241_RESULTS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "target_policy_records": plan["target_policy_records"],
            "campaign_a_policy_records": plan["campaign_a_policy_records"],
            "g3_policy_records": plan["g3_policy_records"],
            "trigger_groups": plan["trigger_groups"],
        },
        "search": {
            "parent_precision_spec": config["parent_precision_spec"],
            "precision_spec": config["precision_spec"],
            "kappa_points": config["kappa_points"],
            "threshold_quantile_points": config["threshold_quantile_points"],
            "retain_parent_selected_policy": config["retain_parent_selected_policy"],
            "nested_selection_order_atol": config["nested_selection_order_atol"],
            "mean_selection_objective_improvement_trigger_fraction": config[
                "mean_selection_objective_improvement_trigger_fraction"
            ],
        },
        "sample_access": config["sample_access"],
        "execution": config["execution"],
        "implementation_hashes": _relative_hashes(
            implementation_paths, revision_root
        ),
        "source_hash_manifest": source_path.relative_to(revision_root).as_posix(),
        "source_hash_manifest_sha256": sha256_file(source_path),
    }
    write_json(protocol_path, protocol)
    lock = {
        "schema": "raap-affected-selection-targeted241-protocol-lock-v1",
        "protocol_id": config["protocol_id"],
        "status": "LOCKED_BEFORE_TARGETED241_RESULTS",
        "protocol_file": protocol_path.relative_to(revision_root).as_posix(),
        "protocol_sha256": sha256_file(protocol_path),
        "source_hash_manifest_sha256": sha256_file(source_path),
        "activation_file_present": False,
    }
    lock["lock_sha256"] = stable_json_hash(lock)
    write_json(lock_path, lock)
    return {"protocol": protocol_path, "source_hashes": source_path, "lock": lock_path}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lock the approved targeted 241-point refinement."
    )
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    paths = build_protocol(
        args.revision_root.resolve(), args.package_root.resolve()
    )
    print({key: str(value) for key, value in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
