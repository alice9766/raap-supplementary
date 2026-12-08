from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from affected_selection_common import stable_json_hash


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[Mapping[str, Any]], fields: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    names = list(fields or (rows[0].keys() if rows else []))
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def model_config(defaults: Mapping[str, Any], **updates: Any) -> Any:
    from ecr_raap.config import ModelConfig

    names = {
        "n_buyers", "capacity", "quota_floor", "quota_cap",
        "reliability_floor", "reliability_a", "reliability_b",
        "value_mu", "value_sigma", "value_truncation_quantile",
    }
    values = {name: defaults[name] for name in names}
    values.update({name: value for name, value in updates.items() if name in names and value is not None})
    return ModelConfig(**values)


def sample_definition(task: str, root_seed: int, cfg: Any, rho: float, tau: float = 0.0) -> dict[str, Any]:
    return {
        "task": str(task), "root_seed": int(root_seed), "rho": float(rho),
        "tau": float(tau), "n_buyers": int(cfg.n_buyers),
        "reliability_floor": float(cfg.reliability_floor),
        "reliability_a": float(cfg.reliability_a),
        "reliability_b": float(cfg.reliability_b),
        "value_mu": float(cfg.value_mu), "value_sigma": float(cfg.value_sigma),
        "value_truncation_quantile": float(cfg.value_truncation_quantile),
    }


def group_id(definition: Mapping[str, Any]) -> str:
    return f"{definition['task']}_{definition['root_seed']}_{stable_json_hash(definition)[:16]}"


def evaluation_seed(root_seed: int, namespace: str, definition: Mapping[str, Any]) -> int:
    from ecr_raap.intervals import deterministic_seed

    return int(deterministic_seed(int(root_seed), str(namespace), stable_json_hash(definition)))


def generate_sample(markets: int, cfg: Any, rho: float, tau: float, seed: int) -> Any:
    from ecr_raap.environment import sample_markets, sample_markets_common_shock

    if abs(float(tau)) <= 1e-15:
        return sample_markets(int(markets), cfg, float(rho), int(seed))
    return sample_markets_common_shock(int(markets), cfg, float(rho), float(tau), int(seed))


def affected_behavior(policy: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(policy["policy_kind"])
    if kind == "posted":
        return {
            "mechanism": "value_threshold_uniform_allowance",
            "price": float(policy["posted_price"]),
            "quota": float(policy["quota"][0]),
        }
    if kind == "exposure_subtracted":
        return {
            "mechanism": "exposure_subtracted_rank_allowance",
            "eta": float(policy["eta"]), "theta": float(policy["theta"]),
            "reserve": float(policy["reserve"]),
            "quota": [float(x) for x in policy["quota"]],
        }
    if kind == "ranked":
        return {
            "mechanism": "score_rank_allowance",
            "kappa": float(policy["kappa"]), "reserve": float(policy["reserve"]),
            "quota": [float(x) for x in policy["quota"]],
        }
    raise ValueError(f"unsupported affected policy kind: {kind}")


def _score_outcomes(samples: Any, observed: Any, cfg: Any, behavior: Mapping[str, Any], gamma: float) -> dict[str, np.ndarray]:
    from ecr_raap.environment import exposure_per_unit
    from ecr_raap.mechanism import per_market_payment_coefficients, prepare_markets

    kappa = float(behavior["kappa"])
    quota = np.asarray(behavior["quota"], dtype=float)
    reserve = float(behavior["reserve"])
    prepared = prepare_markets(observed, cfg, kappa, gamma)
    admitted = prepared.sorted_scores >= reserve
    revenue = per_market_payment_coefficients(prepared, reserve) @ quota
    score = np.asarray(observed.reliability) ** kappa * np.asarray(observed.valuation)
    order = np.argsort(-score, axis=1, kind="stable")
    true_exposure = np.take_along_axis(
        exposure_per_unit(samples.reliability, cfg, gamma), order, axis=1
    )
    true_value = np.take_along_axis(np.asarray(samples.valuation), order, axis=1)
    exposure = (true_exposure * admitted) @ quota
    load = admitted @ quota
    gross = (true_value * admitted) @ quota
    return {"revenue": revenue, "exposure": exposure, "load": load,
            "admission": admitted.sum(axis=1).astype(float), "gross": gross}


def _posted_outcomes(samples: Any, cfg: Any, behavior: Mapping[str, Any], gamma: float) -> dict[str, np.ndarray]:
    from ecr_raap.environment import exposure_per_unit

    value = np.asarray(samples.valuation, dtype=float)
    admitted = value >= float(behavior["price"])
    quota = float(behavior["quota"])
    allocation = admitted * quota
    return {
        "revenue": admitted.sum(axis=1).astype(float) * float(behavior["price"]) * quota,
        "exposure": (exposure_per_unit(samples.reliability, cfg, gamma) * allocation).sum(axis=1),
        "load": allocation.sum(axis=1), "admission": admitted.sum(axis=1).astype(float),
        "gross": (value * allocation).sum(axis=1),
    }


def _menu_outcomes(samples: Any, cfg: Any, behavior: Mapping[str, Any], gamma: float) -> dict[str, np.ndarray]:
    from ecr_raap.baseline_posted_menu import choose_from_bundles
    from ecr_raap.environment import exposure_per_unit

    value = np.asarray(samples.valuation, dtype=float)
    reliability = np.asarray(samples.reliability, dtype=float)
    mechanism = behavior["mechanism"]
    allowance = np.zeros_like(value)
    payment = np.zeros_like(value)
    admitted = np.zeros_like(value, dtype=bool)
    if mechanism == "buyer_selected_posted_menu":
        menus = [behavior]
        masks = [np.ones_like(value, dtype=bool)]
    else:
        cuts = np.asarray(behavior["cut_values"], dtype=float)
        group_index = np.digitize(reliability, cuts, right=False)
        menus = list(behavior["group_menus"])
        masks = [group_index == int(menu["group_index"]) for menu in menus]
    for menu, mask in zip(menus, masks):
        if bool(menu.get("no_trade", False)):
            continue
        allowances = np.asarray(menu["allowances"], dtype=float)
        prices = np.asarray(menu["total_prices"], dtype=float)
        choices = choose_from_bundles(value, allowances, prices)
        a = np.concatenate(([0.0], allowances))[choices]
        p = np.concatenate(([0.0], prices))[choices]
        allowance[mask] = a[mask]
        payment[mask] = p[mask]
        admitted[mask] = choices[mask] > 0
    return {
        "revenue": payment.sum(axis=1),
        "exposure": (exposure_per_unit(reliability, cfg, gamma) * allowance).sum(axis=1),
        "load": allowance.sum(axis=1), "admission": admitted.sum(axis=1).astype(float),
        "gross": (value * allowance).sum(axis=1),
    }


def _additive_outcomes(samples: Any, cfg: Any, behavior: Mapping[str, Any], gamma: float, lam: float) -> dict[str, np.ndarray]:
    from ecr_raap.environment import exposure_per_unit
    from ecr_raap.exposure_subtracted import (
        per_market_outcomes_exposure_subtracted,
        prepare_exposure_subtracted_markets,
    )

    eta = float(behavior["eta"])
    if not np.isclose(float(behavior["theta"]), eta * lam, atol=1e-10, rtol=0.0):
        raise AssertionError("additive policy theta is inconsistent with lambda")
    prepared = prepare_exposure_subtracted_markets(samples, cfg, eta, lam, gamma)
    quota = np.asarray(behavior["quota"], dtype=float)
    reserve = float(behavior["reserve"])
    out = per_market_outcomes_exposure_subtracted(prepared, reserve, quota, lam)
    admitted = prepared.sorted_scores >= reserve
    raw_exposure = exposure_per_unit(samples.reliability, cfg, gamma)
    score = np.asarray(samples.valuation) - eta * lam * raw_exposure
    order = np.argsort(-score, axis=1, kind="stable")
    sorted_value = np.take_along_axis(np.asarray(samples.valuation), order, axis=1)
    gross = (sorted_value * admitted) @ quota
    return {"revenue": out["revenue"], "exposure": out["exposure"],
            "load": out["realized_quota"], "admission": out["admission_count"], "gross": gross}


def evaluate_economic(samples: Any, cfg: Any, behavior: Mapping[str, Any], *, lam: float,
                      gamma: float, omega: float, observed: Any | None = None) -> dict[str, Any]:
    mechanism = str(behavior["mechanism"])
    if mechanism == "score_rank_allowance":
        arrays = _score_outcomes(samples, observed or samples, cfg, behavior, gamma)
    elif mechanism == "value_threshold_uniform_allowance":
        arrays = _posted_outcomes(samples, cfg, behavior, gamma)
    elif mechanism in {"buyer_selected_posted_menu", "reputation_conditioned_buyer_menu"}:
        arrays = _menu_outcomes(samples, cfg, behavior, gamma)
    elif mechanism == "exposure_subtracted_rank_allowance":
        arrays = _additive_outcomes(samples, cfg, behavior, gamma, lam)
    else:
        raise ValueError(f"unsupported economic mechanism: {mechanism}")
    revenue = np.asarray(arrays["revenue"], dtype=float)
    exposure = np.asarray(arrays["exposure"], dtype=float)
    load = np.asarray(arrays["load"], dtype=float)
    gross = np.asarray(arrays["gross"], dtype=float)
    excess = np.maximum(load - float(cfg.capacity), 0.0)
    objective = revenue - float(lam) * exposure - float(omega) * excess
    residual = float(np.max(np.abs(objective - (revenue - lam * exposure - omega * excess))))
    violated = load > float(cfg.capacity) + 1e-12
    positive = excess[violated]
    return {
        "R": float(revenue.mean()), "L": float(exposure.mean()),
        "O_C": float(excess.mean()), "J": float(objective.mean()),
        "gross_value": float(gross.mean()),
        "buyer_surplus": float((gross - revenue).mean()),
        "social_welfare": float((gross - lam * exposure - omega * excess).mean()),
        "mean_admission": float(np.asarray(arrays["admission"]).mean()),
        "mean_commitment": float(load.mean()),
        "violation_frequency": float(violated.mean()),
        "conditional_excess": float(positive.mean()) if positive.size else 0.0,
        "maximum_commitment": float(load.max(initial=0.0)),
        "maximum_excess": float(excess.max(initial=0.0)),
        "objective_identity_max_residual": residual,
        "loads": load,
    }


def observed_score_sample(samples: Any, sigma: float, innovation: np.ndarray, cfg: Any) -> Any:
    if float(sigma) == 0.0:
        return samples
    proxy = np.asarray(samples.reliability) * np.exp(float(sigma) * innovation - 0.5 * float(sigma) ** 2)
    return replace(samples, reliability=np.clip(proxy, cfg.reliability_floor, 1.0))


def mean_ci(values: Iterable[float], confidence: float = 0.95) -> tuple[float, float, float]:
    from scipy.stats import t

    x = np.asarray(list(values), dtype=float)
    mean = float(x.mean())
    if x.size < 2:
        return mean, mean, mean
    half = float(t.ppf(0.5 + confidence / 2.0, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))
    return mean, mean - half, mean + half
