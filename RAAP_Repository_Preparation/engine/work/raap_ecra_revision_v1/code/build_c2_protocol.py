from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


REVISION_FILES = (
    "configs/c2_menu_cap_expansion_v1.json",
    "code/run_c2_menu_cap_expansion.py",
    "tests/test_c2_menu_protocol.py",
    "protocol/C1_121_PROTOCOL_LOCK.json",
    "protocol/C3_PROTOCOL_LOCK.json",
    "results/c1/c1_refined121_seed_policy_results.csv",
    "results/c1/c1_121_validation.json",
    "results/c3/c3_seed_policy_results.csv",
    "results/c3/c3_validation.json",
)

SOURCE_FILES = (
    "requirements.txt",
    "code/src/ecr_raap/baseline_fixed_plan.py",
    "code/src/ecr_raap/baseline_posted_menu.py",
    "code/src/ecr_raap/config.py",
    "code/src/ecr_raap/environment.py",
    "code/src/ecr_raap/intervals.py",
    "code/src/ecr_raap/score_tiered_menu_cap_expansion.py",
    "code/src/ecr_raap/sla_admission.py",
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

    c1 = json.loads((root / "results" / "c1" / "c1_121_validation.json").read_text())
    c3 = json.loads((root / "results" / "c3" / "c3_validation.json").read_text())
    if c1["status"] != "PASS" or c1["partial_run"] or c1["refined241_triggered"]:
        raise AssertionError("complete final C1 results are required before C2")
    if c3["status"] != "PASS":
        raise AssertionError("complete passing C3 results are required before C2")

    missing_revision = [name for name in REVISION_FILES if not (root / name).is_file()]
    missing_source = [name for name in SOURCE_FILES if not (package / name).is_file()]
    if missing_revision or missing_source:
        raise FileNotFoundError({
            "missing_revision": missing_revision,
            "missing_source": missing_source,
        })

    hashes = {name: sha256_file(root / name) for name in REVISION_FILES}
    hashes.update({
        f"source_package/{name}": sha256_file(package / name)
        for name in SOURCE_FILES
    })
    config = json.loads((root / "configs" / "c2_menu_cap_expansion_v1.json").read_text())
    budget_map = {
        row["name"]: [
            row["adaptive_parent_keep"],
            row["joint_partial_keep"],
            row["joint_finalists"],
        ]
        for row in config["budget_levels"]
    }
    protocol = {
        "schema": "raap-c2-protocol-lock-v1",
        "status": "LOCKED_BEFORE_C2_RESULTS",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_file_hashes": hashes,
        "execution_hashes": {
            "config": hashes["configs/c2_menu_cap_expansion_v1.json"],
            "runner": hashes["code/run_c2_menu_cap_expansion.py"],
            "source_core": hashes[
                "source_package/code/src/ecr_raap/score_tiered_menu_cap_expansion.py"
            ],
            "source_environment": hashes[
                "source_package/code/src/ecr_raap/environment.py"
            ],
            "c1_raap_results": hashes[
                "results/c1/c1_refined121_seed_policy_results.csv"
            ],
        },
        "budget_ladder": budget_map,
        "candidate_union_rule": (
            "Each higher-budget selection library is the policy-hash union of all "
            "lower-budget finalists and its own finalists, without retruncating the union."
        ),
        "conditional_rule": config["adaptive_expansion"],
        "selection_samples_only": True,
        "confirmation_or_risk_samples_generated": False,
        "manuscript_modified": False,
    }
    output = root / "protocol" / "C2_PROTOCOL_LOCK.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": protocol["status"],
        "locked_files": len(hashes),
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
