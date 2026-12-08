from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from affected_selection_common import SampleAccessRecorder, read_json, stable_json_hash
from affected_selection_engine import ParentPolicyCoordinates


@dataclass(frozen=True)
class SelectionSamplePair:
    fit: Any
    selection: Any
    fit_seed: int
    selection_seed: int
    fit_hash: str
    selection_hash: str


def ensure_package_imports(package_root: Path) -> None:
    source = str((package_root / "code" / "src").resolve())
    if source not in sys.path:
        sys.path.insert(0, source)


def _market_hash(sample: Any, method: str) -> str:
    if method == "market_sample_hash":
        from ecr_raap.splits import market_sample_hash

        return str(market_sample_hash(sample))
    if method == "streaming_market_hash":
        from ecr_raap.e2_risk import streaming_market_hash

        return str(streaming_market_hash(sample))
    raise ValueError(f"unknown sample hash method: {method}")


def explicit_seed_pair(
    *,
    access: SampleAccessRecorder,
    sampler: Callable[..., Any],
    fit_args: tuple[Any, ...],
    selection_args: tuple[Any, ...],
    fit_seed: int,
    selection_seed: int,
    hash_method: str = "market_sample_hash",
    label_prefix: str,
) -> SelectionSamplePair:
    fit = access.generate(
        "fit", sampler, *fit_args, int(fit_seed), label=f"{label_prefix}:fit"
    )
    selection = access.generate(
        "selection",
        sampler,
        *selection_args,
        int(selection_seed),
        label=f"{label_prefix}:selection",
    )
    fit_hash = _market_hash(fit, hash_method)
    selection_hash = _market_hash(selection, hash_method)
    if fit_hash == selection_hash:
        raise AssertionError("fit and selection sample hashes collide")
    return SelectionSamplePair(
        fit=fit,
        selection=selection,
        fit_seed=int(fit_seed),
        selection_seed=int(selection_seed),
        fit_hash=fit_hash,
        selection_hash=selection_hash,
    )


def standard_sample_pair(
    *,
    access: SampleAccessRecorder,
    root_seed: int,
    cfg: Any,
    rho: float,
    fit_markets: int,
    selection_markets: int,
    hash_method: str = "market_sample_hash",
    label_prefix: str = "standard",
) -> SelectionSamplePair:
    from ecr_raap.environment import sample_markets
    from ecr_raap.intervals import deterministic_seed

    fit_seed = int(deterministic_seed(int(root_seed), "fit"))
    selection_seed = int(deterministic_seed(int(root_seed), "holdout"))
    return explicit_seed_pair(
        access=access,
        sampler=sample_markets,
        fit_args=(int(fit_markets), cfg, float(rho)),
        selection_args=(int(selection_markets), cfg, float(rho)),
        fit_seed=fit_seed,
        selection_seed=selection_seed,
        hash_method=hash_method,
        label_prefix=label_prefix,
    )


def common_shock_sample_pair(
    *,
    access: SampleAccessRecorder,
    root_seed: int,
    cfg: Any,
    rho: float,
    tau: float,
    fit_markets: int,
    selection_markets: int,
    hash_method: str = "market_sample_hash",
    label_prefix: str = "common-shock",
) -> SelectionSamplePair:
    from ecr_raap.environment import sample_markets_common_shock
    from ecr_raap.intervals import deterministic_seed

    fit_seed = int(deterministic_seed(int(root_seed), "fit"))
    selection_seed = int(deterministic_seed(int(root_seed), "holdout"))
    return explicit_seed_pair(
        access=access,
        sampler=sample_markets_common_shock,
        fit_args=(int(fit_markets), cfg, float(rho), float(tau)),
        selection_args=(int(selection_markets), cfg, float(rho), float(tau)),
        fit_seed=fit_seed,
        selection_seed=selection_seed,
        hash_method=hash_method,
        label_prefix=label_prefix,
    )


def require_pair_identity(
    pair: SelectionSamplePair,
    source: Mapping[str, Any],
    *,
    fit_hash_field: str = "fit_hash",
    selection_hash_field: str = "selection_hash",
    fit_seed_field: str = "fit_seed",
    selection_seed_field: str = "selection_seed",
) -> None:
    expected = {
        "fit_hash": str(source[fit_hash_field]),
        "selection_hash": str(source[selection_hash_field]),
    }
    if fit_seed_field in source and not pd.isna(source[fit_seed_field]):
        expected["fit_seed"] = int(source[fit_seed_field])
    if selection_seed_field in source and not pd.isna(source[selection_seed_field]):
        expected["selection_seed"] = int(source[selection_seed_field])
    actual = {
        "fit_seed": pair.fit_seed,
        "selection_seed": pair.selection_seed,
        "fit_hash": pair.fit_hash,
        "selection_hash": pair.selection_hash,
    }
    mismatch = {
        key: (expected[key], actual[key])
        for key in expected
        if expected[key] != actual[key]
    }
    if mismatch:
        raise AssertionError(f"fit-selection sample identity mismatch: {mismatch}")


def historical_hash_bridge(
    pair: SelectionSamplePair,
    source: Mapping[str, Any],
    *,
    actual_parent_selection_j: float,
    expected_parent_selection_j: float,
    selection_hash_field: str = "selection_hash",
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Validate a historical hash namespace through seeds and parent outcomes."""

    for source_field, actual in (
        ("fit_seed", pair.fit_seed), ("selection_seed", pair.selection_seed)
    ):
        if source_field in source and not pd.isna(source[source_field]):
            if int(source[source_field]) != int(actual):
                raise AssertionError(
                    f"historical sample seed mismatch for {source_field}"
                )
    gap = abs(float(actual_parent_selection_j) - float(expected_parent_selection_j))
    if gap > float(tolerance):
        raise AssertionError(
            f"historical parent selection objective gap {gap:.17g} exceeds "
            f"{float(tolerance):.17g}"
        )
    source_fit_hash = str(source["fit_hash"])
    source_selection_hash = str(source[selection_hash_field])
    direct = (
        pair.fit_hash == source_fit_hash
        and pair.selection_hash == source_selection_hash
    )
    return {
        "sample_identity_mode": (
            "direct_hash_match" if direct
            else "historical_hash_bridge_parent_objective"
        ),
        "source_fit_hash": source_fit_hash,
        "source_selection_hash": source_selection_hash,
        "regenerated_fit_hash": pair.fit_hash,
        "regenerated_selection_hash": pair.selection_hash,
        "source_hashes_match_regenerated": bool(direct),
        "parent_selection_objective_gap": float(gap),
        "parent_selection_objective_tolerance": float(tolerance),
    }


def read_policy_records(path: Path, record_key: str | None = None) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path).to_dict("records")
    value = read_json(path)
    if record_key is None:
        for candidate in ("policies", "scenarios", "records"):
            if isinstance(value.get(candidate), list):
                record_key = candidate
                break
    records = value.get(record_key) if record_key is not None else None
    if not isinstance(records, list):
        raise TypeError(f"could not locate policy records in {path}")
    return [dict(row) for row in records]


def one_record(
    records: Iterable[Mapping[str, Any]],
    criteria: Mapping[str, Any],
    *,
    float_tolerance: float = 1e-12,
) -> dict[str, Any]:
    matched: list[dict[str, Any]] = []
    for raw in records:
        row = dict(raw)
        ok = True
        for field, expected in criteria.items():
            actual = row.get(field)
            if isinstance(expected, float):
                try:
                    ok = bool(np.isclose(
                        float(actual), expected, atol=float_tolerance, rtol=0.0
                    ))
                except (TypeError, ValueError):
                    ok = False
            else:
                ok = actual == expected
            if not ok:
                break
        if ok:
            matched.append(row)
    if len(matched) != 1:
        raise LookupError(
            f"expected one record for {dict(criteria)}, found {len(matched)}"
        )
    return matched[0]


def parse_quota(value: Any) -> np.ndarray:
    if isinstance(value, str):
        value = json.loads(value)
    quota = np.asarray(value, dtype=float)
    if quota.ndim != 1 or quota.size == 0 or not np.isfinite(quota).all():
        raise ValueError("quota must be a finite one-dimensional vector")
    return quota


def ranked_parent_coordinates(
    record: Mapping[str, Any],
    *,
    policy_class: str | None = None,
    kappa_field: str = "kappa",
    reserve_field: str = "reserve",
    quota_field: str = "quota",
    source_policy_hash: str | None = None,
) -> ParentPolicyCoordinates:
    quota = parse_quota(record[quota_field])
    policy_hash = (
        source_policy_hash
        or (str(record["policy_hash"]) if record.get("policy_hash") else None)
        or stable_json_hash({
            "policy_class": str(policy_class or record.get("policy_class") or record.get("mechanism")),
            "kappa": float(record[kappa_field]),
            "reserve": float(record[reserve_field]),
            "quota": quota.tolist(),
        })
    )
    return ParentPolicyCoordinates(
        policy_class=str(policy_class or record.get("policy_class") or record.get("mechanism")),
        kappa=float(record[kappa_field]),
        reserve=float(record[reserve_field]),
        quota=quota,
        source_policy_hash=policy_hash,
    )


def posted_parent_coordinates(
    record: Mapping[str, Any],
    *,
    price_field: str = "posted_price",
    quota_field: str = "quota",
) -> ParentPolicyCoordinates:
    quota = parse_quota(record[quota_field])
    if quota.size != 1:
        raise ValueError("posted policy parent must have one quota value")
    return ParentPolicyCoordinates(
        policy_class="posted_price",
        posted_price=float(record[price_field]),
        quota=quota,
        source_policy_hash=(
            str(record["policy_hash"]) if record.get("policy_hash")
            else stable_json_hash({
                "policy_class": "posted_price",
                "posted_price": float(record[price_field]),
                "quota": quota.tolist(),
            })
        ),
    )


def deserialize_omega_policy(record: Mapping[str, Any]) -> Any:
    from ecr_raap.optimize_omega import OmegaPolicy

    raw = dict(record.get("policy", record))
    return OmegaPolicy(
        policy_class=str(raw.get("policy_class", raw.get("path", raw.get("mechanism", "RAAP")))),
        kappa=float(raw["kappa"]),
        reserve=float(raw["reserve"]),
        reserve_quantile=float(raw.get("reserve_quantile", raw.get("reserve_q", 1.0))),
        quota=parse_quota(raw.get("quota", raw.get("quota_vector"))),
        fit_objective=float(raw.get("fit_objective", raw.get("fit_J", 0.0))),
        fit_revenue=float(raw.get("fit_revenue", raw.get("fit_R", 0.0))),
        fit_exposure=float(raw.get("fit_exposure", raw.get("fit_L", 0.0))),
        fit_capacity=float(raw.get("fit_capacity", 0.0)),
        quota_levels=int(raw.get("quota_levels", 1)),
        positive_upgrades=int(raw.get("positive_upgrades", raw.get("positive_increments", 0))),
        no_trade=bool(raw.get("no_trade", False)),
        fit_exceedance=float(raw.get("fit_exceedance", raw.get("fit_O", 0.0))),
        fit_exceedance_probability=float(raw.get("fit_exceedance_probability", 0.0)),
        omega=float(raw.get("omega", 1.0)),
        capacity_limit=float(raw.get("capacity_limit", raw.get("capacity", np.nan))),
    )


def deserialize_fixed_policy(record: Mapping[str, Any]) -> Any:
    from ecr_raap.baseline_fixed_plan import FixedPlanPolicy

    raw = dict(record)
    quota = parse_quota(raw.get("quota", raw.get("quota_vector")))
    return FixedPlanPolicy(
        price=float(raw.get("posted_price", raw.get("price"))),
        quota=float(quota[0]),
        k_eps_fit=int(raw.get("posted_k_epsilon", raw.get("k_eps", 0))),
        fit_objective=float(raw.get("fit_objective", raw.get("fit_J", 0.0))),
        fit_revenue=float(raw.get("fit_revenue", raw.get("fit_R", 0.0))),
        fit_exposure=float(raw.get("fit_exposure", raw.get("fit_L", 0.0))),
        price_quantile=float(raw.get("posted_price_quantile", raw.get("price_quantile", 1.0))),
        no_trade=bool(raw.get("no_trade", False)),
    )


def source_path(package_root: Path, config: Mapping[str, Any], field: str) -> Path:
    path = package_root / str(config[field])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


@lru_cache(maxsize=4)
def _c1_tables(revision_root_text: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    revision_root = Path(revision_root_text)
    return (
        pd.read_csv(revision_root / "results/c1/c1_refined121_seed_policy_results.csv"),
        pd.read_csv(revision_root / "results/c1/c1_121_search_precision_seed.csv"),
        pd.read_csv(revision_root / "results/c1/c1_search_precision_seed.csv"),
    )


def c1_reuse_record(
    revision_root: Path,
    *,
    root_seed: int,
    rho: float,
    mechanism: str,
) -> dict[str, Any]:
    selected, recent, correction = _c1_tables(str(revision_root.resolve()))
    criteria = {
        "root_seed": int(root_seed), "rho": float(rho), "mechanism": mechanism
    }
    policy = one_record(selected.to_dict("records"), criteria)
    row_recent = one_record(recent.to_dict("records"), criteria)
    row_correction = one_record(correction.to_dict("records"), criteria)
    quota = parse_quota(policy["quota_vector"])
    if mechanism == "posted_price":
        policy121 = {
            "policy_kind": "posted",
            "policy_class": mechanism,
            "posted_price": float(policy["posted_price"]),
            "posted_price_quantile": float(policy["posted_price_quantile"]),
            "quota": quota.tolist(),
            "posted_k_epsilon": int(policy["k_eps_fit"]),
            "policy_hash": str(policy["policy_hash"]),
        }
    else:
        policy121 = {
            "policy_kind": "ranked",
            "policy_class": mechanism,
            "kappa": float(policy["kappa"]),
            "reserve": float(policy["reserve"]),
            "reserve_quantile": float(policy["reserve_quantile"]),
            "quota": quota.tolist(),
            "quota_levels": int(policy["quota_levels"]),
            "policy_hash": str(policy["policy_hash"]),
        }
    return {
        "selection_provenance": "reused_c1",
        "source_policy_hash": str(policy["policy_hash"]),
        "fit_seed": int(policy["fit_seed"]),
        "selection_seed": int(policy["selection_seed"]),
        "fit_hash": str(policy["fit_hash"]),
        "selection_hash": str(policy["selection_hash"]),
        "parent_31_selection_J": float(row_correction["selection_J_old"]),
        "selected_61_selection_J": float(row_recent["selection_J_61"]),
        "selected_121_selection_J": float(row_recent["selection_J_121"]),
        "relative_change_31_to_121": float(row_correction["relative_change_pct"]) / 100.0,
        "relative_change_61_to_121": float(row_recent["relative_change_pct"]) / 100.0,
        "continue_threshold_fraction": 0.001,
        "continue_refinement_record": bool(
            float(row_recent["relative_change_pct"]) / 100.0 > 0.001
        ),
        "policy_121": policy121,
        "fit_121": {
            "J": float(policy["fit_J"]), "R": float(policy["fit_R"]),
            "L": float(policy["fit_L"]), "O": float(policy["fit_O"]),
        },
        "selection_121": {
            "J": float(policy["selection_J"]), "R": float(policy["selection_R"]),
            "L": float(policy["selection_L"]), "O": float(policy["selection_O"]),
        },
        "candidate_origin_121": str(policy["candidate_origin"]),
        "parent_candidate_retained_61": True,
        "parent_candidate_retained_121": True,
    }
