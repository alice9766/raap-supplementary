from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


REVISION_FILES = (
    "configs/c1_search_refinement_v1.json",
    "configs/c1_adaptive_refinement_v1.json",
    "configs/c3_two_level_v1.json",
    "code/search_grid_refinement.py",
    "code/run_c1_search_refinement.py",
    "code/two_level_solver.py",
    "code/two_level_candidates.py",
    "code/run_c3_two_level.py",
    "code/validate_c3_two_level.py",
    "code/summarize_c3_two_level.py",
    "tests/test_two_level_solver.py",
    "tests/test_two_level_candidates.py",
    "protocol/C1_121_PROTOCOL_LOCK.json",
    "results/c1/c1_refined121_seed_policy_results.csv",
    "results/c1/c1_121_validation.json",
)

SOURCE_FILES = (
    "requirements.txt",
    "code/src/ecr_raap/config.py",
    "code/src/ecr_raap/environment.py",
    "code/src/ecr_raap/exceedance.py",
    "code/src/ecr_raap/intervals.py",
    "code/src/ecr_raap/mechanism.py",
    "code/src/ecr_raap/objective_omega.py",
    "code/src/ecr_raap/optimize.py",
    "code/src/ecr_raap/optimize_omega.py",
    "code/src/ecr_raap/optimize_sla.py",
    "code/src/ecr_raap/quota_solver_sla.py",
    "code/src/ecr_raap/sla_admission.py",
    "code/src/ecr_raap/sparse_solver_omega.py",
    "code/src/ecr_raap/splits.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.revision_root.resolve()
    package = args.package_root.resolve()

    parent = json.loads((root / "results" / "c1" / "c1_121_validation.json").read_text())
    if parent["status"] != "PASS" or parent["partial_run"]:
        raise AssertionError("complete passing C1-121 results are required")
    if parent["refined241_triggered"]:
        raise AssertionError("C1 requires further refinement before C3")

    missing_revision = [name for name in REVISION_FILES if not (root / name).is_file()]
    missing_source = [name for name in SOURCE_FILES if not (package / name).is_file()]
    if missing_revision or missing_source:
        raise FileNotFoundError({
            "missing_revision": missing_revision,
            "missing_source": missing_source,
        })
    hashes = {name: sha256_file(root / name) for name in REVISION_FILES}
    hashes.update({f"source_package/{name}": sha256_file(package / name) for name in SOURCE_FILES})

    protocol = {
        "schema": "raap-c3-protocol-lock-v1",
        "status": "LOCKED_BEFORE_C3_RESULTS",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_file_hashes": hashes,
        "parent_c1_status": parent["status"],
        "parent_c1_refined241_triggered": parent["refined241_triggered"],
        "policy_generation_frozen_before_shared_confirmation": False,
        "confirmation_or_risk_samples_generated": False,
        "manuscript_modified": False,
    }
    output = root / "protocol" / "C3_PROTOCOL_LOCK.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": protocol["status"],
        "locked_files": len(hashes),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
