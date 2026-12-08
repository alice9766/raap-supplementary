from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from affected_selection_common import read_json, sha256_file, stable_json_hash, write_json
from build_final_policy_freeze import CONFIG_RELATIVE
from validate_final_policy_freeze import validate_plan


IMPLEMENTATION_FILES = (
    "configs/final_policy_freeze_v1.json",
    "code/affected_selection_common.py",
    "code/build_final_policy_freeze.py",
    "code/validate_final_policy_freeze.py",
    "code/build_final_policy_freeze_protocol.py",
    "tests/test_final_policy_freeze.py",
)


def _source_paths(revision_root: Path, package_root: Path, config: dict[str, Any]) -> list[Path]:
    local = [
        revision_root / relative for key, relative in config["sources"].items()
        if key != "legacy_seven_class_family"
    ]
    local.extend(revision_root / relative for relative in config["affected_tasks"].values())
    return [path.resolve() for path in local] + [
        (package_root / config["sources"]["legacy_seven_class_family"]).resolve()
    ]


def build_protocol(revision_root: Path, package_root: Path) -> dict[str, Path]:
    plan = validate_plan(revision_root, package_root)
    config = read_json(revision_root / CONFIG_RELATIVE)
    output = revision_root / config["execution"]["output_directory"]
    if output.exists():
        raise RuntimeError("final-freeze protocol must precede final-freeze outputs")
    implementation = [(revision_root / relative).resolve() for relative in IMPLEMENTATION_FILES]
    sources = _source_paths(revision_root, package_root, config)
    missing = [str(path) for path in implementation + sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"final-freeze files are missing: {missing}")

    protocol_dir = revision_root / "protocol"
    source_path = protocol_dir / "FINAL_POLICY_FREEZE_SOURCE_HASHES.json"
    protocol_path = protocol_dir / "FINAL_POLICY_FREEZE_PROTOCOL.json"
    lock_path = revision_root / config["execution"]["protocol_lock"]
    activation_path = revision_root / config["execution"]["activation_file"]
    write_json(source_path, {
        "schema": "raap-final-policy-freeze-source-hashes-v1",
        "files": {str(path): sha256_file(path) for path in sorted(sources)},
    })
    protocol = {
        "schema": "raap-final-policy-freeze-protocol-v1",
        "protocol_id": config["protocol_id"],
        "stage": config["stage"],
        "status": "LOCKED_BEFORE_FINAL_POLICY_FREEZE_OUTPUTS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "plan": plan,
        "search_stopping_rule": config["search_stopping_rule"],
        "counts": config["counts"],
        "headline_policy_order": config["headline_policy_order"],
        "future_evaluation": config["future_evaluation"],
        "execution": config["execution"],
        "implementation_hashes": {
            path.relative_to(revision_root).as_posix(): sha256_file(path)
            for path in sorted(implementation)
        },
        "source_hash_manifest": source_path.relative_to(revision_root).as_posix(),
        "source_hash_manifest_sha256": sha256_file(source_path),
    }
    write_json(protocol_path, protocol)
    lock = {
        "schema": "raap-final-policy-freeze-protocol-lock-v1",
        "protocol_id": config["protocol_id"],
        "status": "LOCKED_BEFORE_FINAL_POLICY_FREEZE_OUTPUTS",
        "protocol_file": protocol_path.relative_to(revision_root).as_posix(),
        "protocol_sha256": sha256_file(protocol_path),
        "source_hash_manifest_sha256": sha256_file(source_path),
    }
    lock["lock_sha256"] = stable_json_hash(lock)
    write_json(lock_path, lock)
    write_json(activation_path, {
        "schema": "raap-final-policy-freeze-activation-v1",
        "status": config["execution"]["activation_status"],
        "approved_scope": "final policy and evaluation manifest freeze only",
        "protocol_sha256": lock["protocol_sha256"],
        "confirmation_or_risk_sample_generation_authorized": False,
        "manuscript_modification_authorized": False,
    })
    return {"protocol": protocol_path, "source_hashes": source_path, "lock": lock_path, "activation": activation_path}


def main() -> int:
    parser = argparse.ArgumentParser(description="Lock the approved final policy-freeze batch.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    print({k: str(v) for k, v in build_protocol(args.revision_root.resolve(), args.package_root.resolve()).items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
