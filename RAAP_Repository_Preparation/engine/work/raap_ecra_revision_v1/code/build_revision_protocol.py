from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys


SOURCE_FILES = (
    "requirements.txt",
    "environment.json",
    "configs/model.json",
    "configs/search.json",
    "configs/sampling.json",
    "configs/certification_protocol.json",
    "code/src/ecr_raap/config.py",
    "code/src/ecr_raap/environment.py",
    "code/src/ecr_raap/intervals.py",
    "code/src/ecr_raap/mechanism.py",
    "code/src/ecr_raap/optimize.py",
    "code/src/ecr_raap/optimize_sla.py",
    "code/src/ecr_raap/optimize_omega.py",
    "code/src/ecr_raap/sla_admission.py",
    "code/src/ecr_raap/capacity_sla.py",
    "code/src/ecr_raap/quota_solver_sla.py",
    "code/src/ecr_raap/sparse_solver_omega.py",
    "code/src/ecr_raap/baseline_fixed_plan.py",
    "code/src/ecr_raap/baselines_omega.py",
    "code/campaigns/campaign_a/campaignA_runner.py",
    "data/verification/campaign_a_full_seed_policy.csv",
)

REVISION_FILES = (
    "configs/revision_protocol_v1.json",
    "configs/c1_search_refinement_v1.json",
    "code/build_revision_protocol.py",
    "code/search_grid_refinement.py",
    "code/run_c1_search_refinement.py",
    "code/validate_c1_search_refinement.py",
    "tests/test_search_grid_refinement.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--source-zip", type=Path, required=True)
    args = parser.parse_args()

    revision_root = args.revision_root.resolve()
    package_root = args.package_root.resolve()
    source_zip = args.source_zip.resolve()
    config_dir = revision_root / "configs"
    protocol_dir = revision_root / "protocol"

    revision_protocol = json.loads((config_dir / "revision_protocol_v1.json").read_text())
    search_protocol = json.loads((config_dir / "c1_search_refinement_v1.json").read_text())
    expected_zip_hash = revision_protocol["approved_source_zip_sha256"]
    actual_zip_hash = sha256_file(source_zip)
    if actual_zip_hash != expected_zip_hash:
        raise AssertionError(
            f"source ZIP hash differs from approved value: {actual_zip_hash}"
        )

    missing = [relative for relative in SOURCE_FILES if not (package_root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"required source files are missing: {missing}")
    source_hashes = {
        relative: sha256_file(package_root / relative) for relative in SOURCE_FILES
    }
    missing_revision = [
        relative for relative in REVISION_FILES if not (revision_root / relative).is_file()
    ]
    if missing_revision:
        raise FileNotFoundError(f"required revision files are missing: {missing_revision}")
    revision_hashes = {
        relative: sha256_file(revision_root / relative) for relative in REVISION_FILES
    }

    sys.path.insert(0, str(package_root / "code" / "src"))
    import numpy
    import pandas
    import scipy

    environment = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
    }
    approved_requirements = (package_root / "requirements.txt").read_text(encoding="utf-8")

    record = {
        "schema": "raap-c1-protocol-record-v1",
        "status": "LOCKED_BEFORE_C1_RESULTS",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "revision_protocol": revision_protocol,
        "c1_search_protocol": search_protocol,
        "approved_source_zip_sha256": actual_zip_hash,
        "approved_source_release": revision_protocol["approved_source_release"],
        "source_file_hashes": source_hashes,
        "revision_file_hashes": revision_hashes,
        "runtime_environment": environment,
        "approved_requirements_text": approved_requirements,
        "confirmation_or_risk_seeds_materialized": False,
        "confirmation_or_risk_samples_generated": False,
    }
    record_path = protocol_dir / "C1_PROTOCOL.json"
    hashes_path = protocol_dir / "C1_SOURCE_HASHES.json"
    revision_hashes_path = protocol_dir / "C1_REVISION_HASHES.json"
    write_json(hashes_path, source_hashes)
    write_json(revision_hashes_path, revision_hashes)
    write_json(record_path, record)

    lock = {
        "schema": "raap-c1-protocol-lock-v1",
        "status": "LOCKED_BEFORE_C1_RESULTS",
        "approved_source_zip_sha256": actual_zip_hash,
        "protocol_sha256": sha256_file(record_path),
        "source_hashes_sha256": sha256_file(hashes_path),
        "revision_hashes_sha256": sha256_file(revision_hashes_path),
        "revision_file_hashes": revision_hashes,
        "revision_protocol_sha256": sha256_file(config_dir / "revision_protocol_v1.json"),
        "c1_search_protocol_sha256": sha256_file(config_dir / "c1_search_refinement_v1.json"),
        "combined_lock_hash": canonical_hash({
            "protocol": sha256_file(record_path),
            "source_hashes": sha256_file(hashes_path),
        }),
    }
    write_json(protocol_dir / "C1_PROTOCOL_LOCK.json", lock)
    print(json.dumps({
        "status": lock["status"],
        "source_zip_sha256": actual_zip_hash,
        "protocol_sha256": lock["protocol_sha256"],
        "runtime": environment,
    }, indent=2))


if __name__ == "__main__":
    main()
