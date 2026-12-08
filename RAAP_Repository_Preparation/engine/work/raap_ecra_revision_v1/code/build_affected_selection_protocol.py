from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from affected_selection_common import sha256_file, stable_json_hash, write_json
from affected_selection_registry import load_registry, validate_registry


def _hash_manifest(paths: Iterable[Path], base: Path) -> dict[str, str]:
    return {
        path.relative_to(base).as_posix(): sha256_file(path)
        for path in sorted(paths)
    }


def build_protocol(revision_root: Path, package_root: Path) -> dict[str, Path]:
    summary = validate_registry(revision_root, package_root)
    master, configs = load_registry(revision_root)
    code_files = list((revision_root / "code").glob("*affected*.py"))
    code_files += list((revision_root / "code" / "affected_tasks").glob("*.py"))
    test_files = list((revision_root / "tests").glob("test_affected_*.py"))
    config_files = [revision_root / "configs" / "affected_selection_master_v1.json"]
    config_files += [revision_root / relative for relative in master["task_configs"].values()]

    source_files: list[Path] = []
    for config in configs.values():
        for key in ("source_config", "source_seed_plan", "source_cell_file", "source_entry"):
            value = config.get(key)
            if value:
                source_files.append(package_root / value)
    for config in configs.values():
        reuse = config.get("reuse", {})
        if reuse.get("source"):
            source_files.append(revision_root / reuse["source"])
    source_files.extend([
        revision_root / "results/c1/c1_refined121_seed_policy_results.csv",
        revision_root / "results/c2/c2_final_selected_policies.json",
        revision_root / "results/c3/c3_seed_policy_results.csv",
    ])
    source_files = sorted({path.resolve() for path in source_files})
    missing = [str(path) for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"protocol source inputs are missing: {missing}")

    protocol_dir = revision_root / "protocol"
    source_hash_path = protocol_dir / "AFFECTED_SELECTION_SOURCE_HASHES.json"
    protocol_path = protocol_dir / "AFFECTED_SELECTION_PROTOCOL.json"
    lock_path = protocol_dir / "AFFECTED_SELECTION_PROTOCOL_LOCK.json"

    source_hashes = {
        "schema": "raap-affected-selection-source-hashes-v1",
        "source_release": master["source_release"],
        "source_zip_sha256": master["source_zip_sha256"],
        "files": {
            str(path): sha256_file(path)
            for path in source_files
        },
    }
    write_json(source_hash_path, source_hashes)

    implementation_files = code_files + test_files + config_files
    protocol = {
        "schema": "raap-affected-selection-protocol-v1",
        "protocol_id": master["protocol_id"],
        "stage": master["stage"],
        "status": "LOCKED_BEFORE_AFFECTED_SELECTION_RESULTS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "counts": summary["counts"],
        "task_counts": summary["task_counts"],
        "search": master["search"],
        "sample_access": master["sample_access"],
        "execution": master["execution"],
        "implementation_hashes": _hash_manifest(implementation_files, revision_root),
        "source_hash_manifest": source_hash_path.relative_to(revision_root).as_posix(),
        "source_hash_manifest_sha256": sha256_file(source_hash_path),
    }
    write_json(protocol_path, protocol)

    lock = {
        "schema": "raap-affected-selection-protocol-lock-v1",
        "protocol_id": master["protocol_id"],
        "status": "LOCKED_BEFORE_AFFECTED_SELECTION_RESULTS",
        "protocol_file": protocol_path.relative_to(revision_root).as_posix(),
        "protocol_sha256": sha256_file(protocol_path),
        "source_hash_manifest_sha256": sha256_file(source_hash_path),
        "activation_file_present": (
            revision_root / master["execution"]["requires_activation_file"]
        ).is_file(),
    }
    lock["lock_sha256"] = stable_json_hash(lock)
    write_json(lock_path, lock)
    return {
        "protocol": protocol_path,
        "source_hashes": source_hash_path,
        "lock": lock_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lock affected-selection implementation.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = build_protocol(args.revision_root.resolve(), args.package_root.resolve())
    print({name: str(path) for name, path in outputs.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
