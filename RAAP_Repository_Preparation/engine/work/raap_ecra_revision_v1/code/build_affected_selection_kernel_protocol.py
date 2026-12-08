from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from affected_selection_common import sha256_file, stable_json_hash, write_json
from affected_selection_registry import load_registry, validate_registry


def _relative_hashes(paths: Iterable[Path], base: Path) -> dict[str, str]:
    return {
        path.relative_to(base).as_posix(): sha256_file(path)
        for path in sorted(set(paths))
    }


def build_kernel_protocol(revision_root: Path, package_root: Path) -> dict[str, Path]:
    summary = validate_registry(revision_root, package_root)
    master, configs = load_registry(revision_root)
    activation = revision_root / master["execution"]["requires_activation_file"]
    if activation.exists():
        raise RuntimeError("kernel protocol must be locked before execution activation")

    implementation_files = list((revision_root / "code").glob("*.py"))
    implementation_files += list((revision_root / "code" / "affected_tasks").glob("*.py"))
    implementation_files += list((revision_root / "tests").glob("test_affected_*.py"))
    implementation_files += list((revision_root / "configs").glob("*selection_v1.json"))

    source_files: list[Path] = []
    for config in configs.values():
        for field in (
            "source_config", "source_seed_plan", "source_cell_file",
            "source_entry", "parent_policy_source",
        ):
            if config.get(field):
                source_files.append(package_root / str(config[field]))
        if config.get("comparison_source"):
            source_files.append(
                revision_root / str(config["comparison_source"])
            )
        reuse = config.get("reuse", {})
        if reuse.get("source"):
            source_files.append(revision_root / str(reuse["source"]))
    source_files.extend([
        revision_root / "results/c1/c1_refined121_seed_policy_results.csv",
        revision_root / "results/c1/c1_121_search_precision_seed.csv",
        revision_root / "results/c1/c1_search_precision_seed.csv",
    ])
    source_files = sorted(set(path.resolve() for path in source_files))
    missing = [str(path) for path in source_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"kernel protocol inputs are missing: {missing}")

    protocol_dir = revision_root / "protocol"
    source_path = protocol_dir / "AFFECTED_SELECTION_KERNEL_SOURCE_HASHES.json"
    protocol_path = protocol_dir / "AFFECTED_SELECTION_KERNEL_PROTOCOL.json"
    lock_path = protocol_dir / "AFFECTED_SELECTION_KERNEL_PROTOCOL_LOCK.json"
    source_manifest = {
        "schema": "raap-affected-selection-kernel-source-hashes-v1",
        "source_release": master["source_release"],
        "source_zip_sha256": master["source_zip_sha256"],
        "files": {str(path): sha256_file(path) for path in source_files},
    }
    write_json(source_path, source_manifest)
    protocol = {
        "schema": "raap-affected-selection-kernel-protocol-v1",
        "protocol_id": master["protocol_id"],
        "stage": master["stage"],
        "status": "LOCKED_BEFORE_AFFECTED_SELECTION_RESULTS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "counts": summary["counts"], "task_counts": summary["task_counts"],
        "search": master["search"], "sample_access": master["sample_access"],
        "execution": master["execution"],
        "implementation_hashes": _relative_hashes(implementation_files, revision_root),
        "source_hash_manifest": source_path.relative_to(revision_root).as_posix(),
        "source_hash_manifest_sha256": sha256_file(source_path),
    }
    write_json(protocol_path, protocol)
    lock = {
        "schema": "raap-affected-selection-kernel-protocol-lock-v1",
        "protocol_id": master["protocol_id"],
        "status": "LOCKED_BEFORE_AFFECTED_SELECTION_RESULTS",
        "protocol_file": protocol_path.relative_to(revision_root).as_posix(),
        "protocol_sha256": sha256_file(protocol_path),
        "source_hash_manifest_sha256": sha256_file(source_path),
        "activation_file_present": False,
    }
    lock["lock_sha256"] = stable_json_hash(lock)
    write_json(lock_path, lock)
    return {"protocol": protocol_path, "source_hashes": source_path, "lock": lock_path}


def main() -> int:
    parser = argparse.ArgumentParser(description="Lock the affected-selection kernel.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    paths = build_kernel_protocol(args.revision_root.resolve(), args.package_root.resolve())
    print({key: str(value) for key, value in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
