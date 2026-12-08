from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from affected_selection_common import read_json, sha256_file, stable_json_hash, write_json
from final_evaluation_common import (
    evaluation_seed, group_id, model_config, read_csv, sample_definition, write_csv,
)


CONFIG_RELATIVE = Path("configs/final_shared_evaluation_v1.json")

IMPLEMENTATION_FILES = (
    "configs/final_shared_evaluation_v1.json",
    "code/affected_selection_common.py",
    "code/final_evaluation_common.py",
    "code/build_final_shared_evaluation_protocol.py",
    "code/run_final_economic_evaluation.py",
    "code/run_final_risk_evaluation.py",
    "code/summarize_final_evaluation.py",
    "code/validate_final_shared_evaluation.py",
    "tests/test_final_shared_evaluation.py",
)


def _unique(records: list[dict[str, Any]], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in records:
        key = tuple(row.get(field) for field in fields)
        out.setdefault(key, row)
    return list(out.values())


def _plan_row(task: str, row: Mapping[str, Any], defaults: Mapping[str, Any], namespace: str,
              markets: int, *, tau: float = 0.0, cfg_updates: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = model_config(defaults, **dict(cfg_updates or {}))
    definition = sample_definition(task, int(row["root_seed"]), cfg, float(row["rho"]), float(tau))
    return {
        "task": task, "group_id": group_id(definition),
        "root_seed": int(row["root_seed"]), "rho": float(row["rho"]), "tau": float(tau),
        "n_buyers": int(cfg.n_buyers), "value_mu": float(cfg.value_mu),
        "value_sigma": float(cfg.value_sigma), "markets": int(markets),
        "seed_namespace": namespace,
        "seed": evaluation_seed(int(row["root_seed"]), namespace, definition),
        "definition_json": json.dumps(definition, sort_keys=True, separators=(",", ":")),
    }


def build_economic_seed_plan(revision_root: Path, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    defaults = config["model_defaults"]
    section = config["economic_confirmation"]
    namespace = str(section["namespace"])
    markets = int(section["markets_per_group"])
    headline = read_csv(revision_root / config["sources"]["headline_family"])
    affected = read_json(revision_root / config["sources"]["affected_policies"])["records"]
    rows: list[dict[str, Any]] = []

    for row in _unique(headline, ("root_seed", "rho")):
        dgp = json.loads(row["dgp_json"])
        rows.append(_plan_row("headline", row, defaults, namespace, markets, cfg_updates=dgp))

    specifications = {
        "e3_external": (("cell_id", "root_seed"), lambda r: {
            "n_buyers": r["n_buyers"], "capacity": r["capacity"],
            "value_mu": r["value_mu"], "value_sigma": r["value_sigma"],
        }),
        "campaign_a": (("root_seed", "rho"), lambda r: {}),
        "g3_capacity": (("root_seed", "rho", "tau"), lambda r: {
            "capacity": r["final_policy"].get("capacity_limit", 12.0),
        }),
        "score_quality": (("root_seed",), lambda r: {}),
        "curvature": (("root_seed",), lambda r: {"capacity": r["capacity"]}),
        "hard_cap": (("cell_id", "root_seed"), lambda r: {
            "capacity": r["final_policy"].get("capacity_limit", 12.0),
        }),
        "common_shock": (("cell_id", "root_seed"), lambda r: {
            "capacity": r["final_policy"].get("capacity_limit", 12.0),
        }),
    }
    for task, (fields, updates) in specifications.items():
        task_rows = [row for row in affected if row.get("task") == task]
        for row in _unique(task_rows, fields):
            rho = float(row.get("rho", -0.4))
            source = {**row, "rho": rho}
            rows.append(_plan_row(
                task, source, defaults, namespace, markets,
                tau=float(row.get("tau", 0.0)), cfg_updates=updates(row),
            ))
    rows.sort(key=lambda r: (r["task"], r["group_id"]))
    if len(rows) != 590 or len({r["group_id"] for r in rows}) != 590:
        raise AssertionError(f"economic seed plan must contain 590 unique groups, found {len(rows)}")
    if len({r["seed"] for r in rows}) != 590:
        raise AssertionError("economic evaluation seeds are not unique")
    return rows


def build_risk_seed_plan(revision_root: Path, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    defaults = config["model_defaults"]
    section = config["risk_evaluation"]
    namespace = str(section["namespace"])
    markets = int(section["markets_per_group"])
    headline = read_csv(revision_root / config["sources"]["headline_family"])
    affected = read_json(revision_root / config["sources"]["affected_policies"])["records"]
    rows: list[dict[str, Any]] = []
    for row in _unique(headline, ("root_seed", "rho")):
        dgp = json.loads(row["dgp_json"])
        plan = _plan_row("risk_headline", row, defaults, namespace, markets, cfg_updates=dgp)
        plan.update({"risk_family": "headline", "family_size": 240})
        rows.append(plan)
    for task, family, fields, expected in (
        ("common_shock", "common_shock_correlation_aware", ("cell_id", "root_seed"), 40),
        ("g3_capacity", "g3_capacity", ("root_seed", "rho", "tau"), 50),
    ):
        task_rows = [row for row in affected if row.get("task") == task]
        for row in _unique(task_rows, fields):
            source = {**row, "rho": float(row.get("rho", -0.4))}
            plan = _plan_row(
                f"risk_{task}", source, defaults, namespace, markets,
                tau=float(row.get("tau", 0.0)),
                cfg_updates={"capacity": row["final_policy"].get("capacity_limit", 12.0)},
            )
            plan.update({"risk_family": family, "family_size": int(section["families"][family]["family_size"])})
            rows.append(plan)
        if len([row for row in rows if row["risk_family"] == family]) != expected:
            raise AssertionError(f"{family} risk group count mismatch")
    rows.sort(key=lambda r: (r["risk_family"], r["group_id"]))
    if len(rows) != 120 or len({r["seed"] for r in rows}) != 120:
        raise AssertionError("risk seed plan must contain 120 unique groups")
    return rows


def build_protocol(revision_root: Path, package_root: Path) -> dict[str, Path]:
    config = read_json(revision_root / CONFIG_RELATIVE)
    output = revision_root / config["execution"]["output_directory"]
    if output.exists():
        raise RuntimeError("evaluation protocol must be locked before results")
    freeze_receipt = read_json(revision_root / config["sources"]["final_freeze_receipt"])
    freeze_lock = read_json(revision_root / config["sources"]["final_freeze_lock"])
    if freeze_receipt.get("status") != "FROZEN_PRE_EVALUATION":
        raise AssertionError("final policies are not frozen")
    if freeze_receipt.get("protocol_sha256") != freeze_lock.get("protocol_sha256"):
        raise AssertionError("final policy freeze receipt and lock disagree")

    protocol_dir = revision_root / "protocol"
    economic_path = protocol_dir / "FINAL_EVALUATION_ECONOMIC_SEED_PLAN.csv"
    risk_path = protocol_dir / "FINAL_EVALUATION_RISK_SEED_PLAN.csv"
    economic = build_economic_seed_plan(revision_root, config)
    risk = build_risk_seed_plan(revision_root, config)
    write_csv(economic_path, economic)
    write_csv(risk_path, risk)

    implementation = [(revision_root / relative).resolve() for relative in IMPLEMENTATION_FILES]
    local_sources = [
        revision_root / relative for key, relative in config["sources"].items()
        if key != "g4_consumed_hashes"
    ]
    sources = [path.resolve() for path in local_sources] + [
        (package_root / config["sources"]["g4_consumed_hashes"]).resolve()
    ]
    missing = [str(path) for path in implementation + sources if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"final evaluation files are missing: {missing}")
    source_path = protocol_dir / "FINAL_SHARED_EVALUATION_SOURCE_HASHES.json"
    protocol_path = protocol_dir / "FINAL_SHARED_EVALUATION_PROTOCOL.json"
    lock_path = revision_root / config["execution"]["protocol_lock"]
    activation_path = revision_root / config["execution"]["activation_file"]
    write_json(source_path, {
        "schema": "raap-final-shared-evaluation-source-hashes-v1",
        "files": {str(path): sha256_file(path) for path in sorted(sources)},
    })
    protocol = {
        "schema": "raap-final-shared-evaluation-protocol-v1",
        "protocol_id": config["protocol_id"], "stage": config["stage"],
        "status": "LOCKED_BEFORE_FRESH_EVALUATION_SAMPLES",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "final_policy_freeze_protocol_sha256": freeze_lock["protocol_sha256"],
        "economic_confirmation": config["economic_confirmation"],
        "risk_evaluation": config["risk_evaluation"],
        "economic_sample_groups": len(economic), "risk_sample_groups": len(risk),
        "implementation_hashes": {
            path.relative_to(revision_root).as_posix(): sha256_file(path)
            for path in sorted(implementation)
        },
        "source_hash_manifest_sha256": sha256_file(source_path),
        "economic_seed_plan_sha256": sha256_file(economic_path),
        "risk_seed_plan_sha256": sha256_file(risk_path),
    }
    write_json(protocol_path, protocol)
    lock = {
        "schema": "raap-final-shared-evaluation-protocol-lock-v1",
        "status": "LOCKED_BEFORE_FRESH_EVALUATION_SAMPLES",
        "protocol_file": protocol_path.relative_to(revision_root).as_posix(),
        "protocol_sha256": sha256_file(protocol_path),
        "economic_seed_plan_sha256": sha256_file(economic_path),
        "risk_seed_plan_sha256": sha256_file(risk_path),
        "source_hash_manifest_sha256": sha256_file(source_path),
    }
    lock["lock_sha256"] = stable_json_hash(lock)
    write_json(lock_path, lock)
    write_json(activation_path, {
        "schema": "raap-final-shared-evaluation-activation-v1",
        "status": config["execution"]["activation_status"],
        "protocol_sha256": lock["protocol_sha256"],
        "economic_confirmation_authorized": True,
        "independent_risk_evaluation_authorized": True,
        "manuscript_modification_authorized": False,
    })
    return {"protocol": protocol_path, "lock": lock_path, "activation": activation_path,
            "economic_seed_plan": economic_path, "risk_seed_plan": risk_path}


def main() -> int:
    parser = argparse.ArgumentParser(description="Lock final shared evaluation protocol and seeds.")
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    print({key: str(path) for key, path in build_protocol(args.revision_root.resolve(), args.package_root.resolve()).items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
