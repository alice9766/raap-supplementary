from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


LOCKED_FILES = (
    "configs/c1_adaptive_refinement_v1.json",
    "code/search_grid_refinement.py",
    "code/run_c1_search_refinement.py",
    "code/run_c1_refined121.py",
    "code/validate_c1_refined121.py",
    "tests/test_c1_refined121.py",
    "protocol/C1_PROTOCOL_LOCK.json",
    "results/c1/c1_seed_policy_results.csv",
    "results/c1/c1_validation.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.revision_root.resolve()

    validation = json.loads((root / "results" / "c1" / "c1_validation.json").read_text())
    if validation["status"] != "PASS" or validation["partial_run"]:
        raise AssertionError("complete passing 61-point C1 results are required")
    if not validation["refined121_triggered"]:
        raise AssertionError("the preregistered 121-point trigger was not met")

    missing = [relative for relative in LOCKED_FILES if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"required files are missing: {missing}")
    hashes = {relative: sha256_file(root / relative) for relative in LOCKED_FILES}
    protocol = {
        "schema": "raap-c1-121-protocol-lock-v1",
        "status": "LOCKED_BEFORE_C1_121_RESULTS",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "trigger_cells": validation["trigger_cells"],
        "locked_file_hashes": hashes,
        "confirmation_or_risk_samples_generated": False,
        "parent_c1_status": validation["status"],
    }
    write_json(root / "protocol" / "C1_121_PROTOCOL_LOCK.json", protocol)
    print(json.dumps({
        "status": protocol["status"],
        "locked_files": len(hashes),
        "parent_results_sha256": hashes["results/c1/c1_seed_policy_results.csv"],
    }, indent=2))


if __name__ == "__main__":
    main()
