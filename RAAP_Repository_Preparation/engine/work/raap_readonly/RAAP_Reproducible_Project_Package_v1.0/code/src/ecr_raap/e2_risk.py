"""Locked E2 risk-verification helpers.

The risk-only path intentionally exposes aggregate committed loads and exact
binomial bounds only.  It does not expose provider-objective or buyer-outcome
calculations, which prevents risk verification samples from becoming economic
evaluation data.
"""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

import numpy as np

from .capacity_sla import clopper_pearson_upper
from .environment import MarketSamples


def streaming_market_hash(samples: MarketSamples) -> str:
    """Hash sample content without materializing large nested JSON lists."""
    digest = hashlib.sha256()
    for name, value in (
        ("reliability", samples.reliability),
        ("valuation", samples.valuation),
    ):
        array = np.ascontiguousarray(np.asarray(value, dtype=float))
        digest.update(name.encode("utf-8"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def family_confidence(familywise_alpha: float, family_size: int) -> float:
    """Bonferroni per-target confidence for one-sided exact bounds."""
    if not 0.0 < float(familywise_alpha) < 1.0:
        raise ValueError("familywise_alpha must lie in (0,1)")
    if int(family_size) <= 0:
        raise ValueError("family_size must be positive")
    return float(1.0 - float(familywise_alpha) / int(family_size))


def exact_risk_record(
    loads: np.ndarray,
    capacity: float,
    eps_report: float,
    *,
    pointwise_confidence: float,
    familywise_alpha: float,
    family_size: int,
    tolerance: float = 1e-12,
) -> dict[str, float | int | bool]:
    """Return point, pointwise, and familywise risk evidence for frozen loads."""
    q = np.asarray(loads, dtype=float)
    if q.ndim != 1 or q.size == 0 or not np.isfinite(q).all():
        raise ValueError("loads must be a finite nonempty one-dimensional array")
    if np.any(q < -float(tolerance)):
        raise ValueError("loads cannot be negative")
    excess = np.maximum(q - float(capacity), 0.0)
    violations = int(np.sum(q > float(capacity) + float(tolerance)))
    trials = int(q.size)
    point_upper = clopper_pearson_upper(
        violations, trials, conf=float(pointwise_confidence)
    )
    simultaneous_confidence = family_confidence(familywise_alpha, family_size)
    family_upper = clopper_pearson_upper(
        violations, trials, conf=simultaneous_confidence
    )
    positive = excess[excess > 0.0]
    return {
        "violation_count": violations,
        "trials": trials,
        "violation_frequency": float(violations / trials),
        "pointwise_confidence": float(pointwise_confidence),
        "pointwise_upper": float(point_upper),
        "familywise_confidence": float(simultaneous_confidence),
        "familywise_upper": float(family_upper),
        "pointwise_verified": bool(point_upper <= float(eps_report)),
        "familywise_verified": bool(family_upper <= float(eps_report)),
        "mean_positive_excess": float(positive.mean()) if positive.size else 0.0,
        "mean_unconditional_excess": float(excess.mean()),
        "maximum_excess": float(excess.max(initial=0.0)),
        "maximum_load": float(q.max(initial=0.0)),
    }


def score_rank_load_behavior(policy: Mapping[str, object]) -> dict[str, object]:
    """Convert a frozen RAAP policy to the load-only evaluator schema."""
    return {
        "mechanism": "score_rank_allowance",
        "kappa": float(policy["kappa"]),
        "reserve": float(policy["reserve"]),
        "quota": [float(x) for x in policy["quota"]],
    }

