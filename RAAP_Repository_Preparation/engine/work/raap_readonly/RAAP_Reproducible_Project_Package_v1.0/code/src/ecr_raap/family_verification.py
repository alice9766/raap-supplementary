"""Load evaluators for frozen DGP-conditional capacity verification.

The functions in this module deliberately return only realized aggregate
allowances.  They do not compute payments, exposure, or provider objectives,
so a verification market cannot accidentally become an economic evaluation
or policy-selection sample.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np

from .baseline_posted_menu import choose_from_bundles
from .config import ModelConfig
from .environment import MarketSamples
from .exposure_subtracted import prepare_exposure_subtracted_markets
from .mechanism import prepare_markets


def parse_behavior(value: str | Mapping[str, Any]) -> dict[str, Any]:
    """Return a mutable behavior dictionary from JSON text or a mapping."""
    if isinstance(value, str):
        parsed = json.loads(value)
    else:
        parsed = dict(value)
    if "mechanism" not in parsed:
        raise ValueError("frozen behavior must specify a mechanism")
    return parsed


def realized_loads(
    samples: MarketSamples,
    cfg: ModelConfig,
    behavior_value: str | Mapping[str, Any],
    *,
    gamma: float = 2.0,
    liability_price: float = 6.0,
) -> np.ndarray:
    """Evaluate aggregate committed allowance for one frozen behavior."""
    behavior = parse_behavior(behavior_value)
    mechanism = str(behavior["mechanism"])

    if mechanism == "score_rank_allowance":
        prepared = prepare_markets(
            samples, cfg, float(behavior["kappa"]), float(gamma)
        )
        quota = np.asarray(behavior["quota"], dtype=float)
        if quota.shape != (cfg.n_buyers,):
            raise ValueError("score-rank quota must have n_buyers entries")
        admitted = prepared.sorted_scores >= float(behavior["reserve"])
        loads = admitted @ quota

    elif mechanism == "value_threshold_uniform_allowance":
        admitted = np.asarray(samples.valuation, dtype=float) >= float(
            behavior["price"]
        )
        loads = admitted.sum(axis=1, dtype=float) * float(behavior["quota"])

    elif mechanism == "buyer_selected_posted_menu":
        allowances = np.asarray(behavior["allowances"], dtype=float)
        total_prices = np.asarray(behavior["total_prices"], dtype=float)
        choices = choose_from_bundles(
            samples.valuation, allowances, total_prices
        )
        lookup = np.concatenate(([0.0], allowances))
        loads = lookup[choices].sum(axis=1)

    elif mechanism == "exposure_subtracted_rank_allowance":
        eta = float(behavior["eta"])
        frozen_theta = float(behavior["theta"])
        implied_theta = eta * float(liability_price)
        if not np.isclose(frozen_theta, implied_theta, atol=1e-10, rtol=0.0):
            raise ValueError("frozen eta and theta are inconsistent")
        prepared = prepare_exposure_subtracted_markets(
            samples,
            cfg,
            eta,
            float(liability_price),
            float(gamma),
        )
        quota = np.asarray(behavior["quota"], dtype=float)
        if quota.shape != (cfg.n_buyers,):
            raise ValueError("exposure-subtracted quota must have n_buyers entries")
        admitted = prepared.sorted_scores >= float(behavior["reserve"])
        loads = admitted @ quota

    elif mechanism == "reputation_conditioned_buyer_menu":
        cut_values = np.asarray(behavior["cut_values"], dtype=float)
        if cut_values.ndim != 1 or (
            cut_values.size and np.any(np.diff(cut_values) <= 0.0)
        ):
            raise ValueError("reputation cut values must be strictly increasing")
        groups = np.digitize(
            np.asarray(samples.reliability, dtype=float),
            cut_values,
            right=False,
        )
        buyer_loads = np.zeros_like(samples.valuation, dtype=float)
        menus = list(behavior["group_menus"])
        expected_groups = set(range(cut_values.size + 1))
        observed_groups = {int(menu["group_index"]) for menu in menus}
        if observed_groups != expected_groups:
            raise ValueError("group menus must cover every reliability bin once")
        for menu in menus:
            group_index = int(menu["group_index"])
            if bool(menu.get("no_trade", False)):
                continue
            allowances = np.asarray(menu["allowances"], dtype=float)
            total_prices = np.asarray(menu["total_prices"], dtype=float)
            choices = choose_from_bundles(
                samples.valuation, allowances, total_prices
            )
            lookup = np.concatenate(([0.0], allowances))
            mask = groups == group_index
            buyer_loads[mask] = lookup[choices][mask]
        loads = buyer_loads.sum(axis=1)

    else:
        raise ValueError(f"unsupported frozen mechanism: {mechanism}")

    loads = np.asarray(loads, dtype=float)
    if loads.shape != (samples.markets,) or not np.isfinite(loads).all():
        raise AssertionError("realized-load evaluator returned invalid output")
    if np.any(loads < -1e-12):
        raise AssertionError("realized loads cannot be negative")
    return loads

