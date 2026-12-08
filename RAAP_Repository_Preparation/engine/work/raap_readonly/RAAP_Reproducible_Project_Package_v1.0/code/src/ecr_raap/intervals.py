from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from typing import Mapping, Sequence

import numpy as np


def deterministic_seed(*parts: object) -> int:
    """Return a process-independent 32-bit seed derived from SHA-256."""
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**32)


def stable_object_hash(obj: object) -> str:
    """Hash a frozen policy or other JSON-serializable analysis object."""
    if is_dataclass(obj):
        data = asdict(obj)
    elif isinstance(obj, Mapping):
        data = dict(obj)
    else:
        data = obj

    def normalize(value: object) -> object:
        if isinstance(value, np.ndarray):
            return np.asarray(value, dtype=float).round(12).tolist()
        if isinstance(value, (np.floating, float)):
            return round(float(value), 12)
        if isinstance(value, (np.integer, int)):
            return int(value)
        if isinstance(value, Mapping):
            return {str(k): normalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]
        if isinstance(value, bool) or value is None or isinstance(value, str):
            return value
        return str(value)

    payload = json.dumps(normalize(data), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def classify_difference(point_percent: float, low_percent: float, high_percent: float,
                        equivalence_percent: float = 0.5) -> str:
    if low_percent > 0 and point_percent >= equivalence_percent:
        return "materially positive"
    if low_percent > 0:
        return "positive below practical threshold"
    if low_percent >= -equivalence_percent and high_percent <= equivalence_percent:
        return "practically equivalent"
    if high_percent < 0 and abs(point_percent) >= equivalence_percent:
        return "materially negative"
    return "inconclusive"


def seed_stratified_paired_interval(
    left_by_seed: Sequence[np.ndarray],
    right_by_seed: Sequence[np.ndarray],
    *,
    seed: int,
    repetitions: int = 1200,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap with within-seed resampling and equal seed weight.

    The selected policies must already be frozen. The interval is conditional on
    those policy selections and does not cover policy-selection uncertainty.
    """
    if len(left_by_seed) != len(right_by_seed) or not left_by_seed:
        raise ValueError("left/right seed lists must be nonempty and aligned")
    diffs: list[np.ndarray] = []
    lefts: list[np.ndarray] = []
    rights: list[np.ndarray] = []
    for left, right in zip(left_by_seed, right_by_seed):
        l = np.asarray(left, dtype=float)
        r = np.asarray(right, dtype=float)
        if l.ndim != 1 or r.ndim != 1 or l.size == 0 or l.shape != r.shape:
            raise ValueError("each seed must contain aligned nonempty 1D arrays")
        lefts.append(l)
        rights.append(r)
        diffs.append(l - r)

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    raw_boot = np.empty(repetitions, dtype=float)
    pct_boot = np.empty(repetitions, dtype=float)
    for b in range(repetitions):
        seed_left: list[float] = []
        seed_right: list[float] = []
        for l, r in zip(lefts, rights):
            idx = rng.integers(0, l.size, l.size)
            seed_left.append(float(np.mean(l[idx])))
            seed_right.append(float(np.mean(r[idx])))
        left_mean = float(np.mean(seed_left))
        right_mean = float(np.mean(seed_right))
        raw_boot[b] = left_mean - right_mean
        pct_boot[b] = 100.0 * raw_boot[b] / max(abs(right_mean), 1e-12)

    seed_left_means = np.array([float(np.mean(x)) for x in lefts])
    seed_right_means = np.array([float(np.mean(x)) for x in rights])
    seed_raw = seed_left_means - seed_right_means
    seed_pct = 100.0 * seed_raw / np.maximum(np.abs(seed_right_means), 1e-12)
    observed_left = float(np.mean(seed_left_means))
    observed_right = float(np.mean(seed_right_means))
    observed_raw = observed_left - observed_right
    observed_pct = 100.0 * observed_raw / max(abs(observed_right), 1e-12)

    return {
        "left_mean": observed_left,
        "right_mean": observed_right,
        "difference_raw": observed_raw,
        "difference_percent": observed_pct,
        "ci_low_raw": float(np.quantile(raw_boot, alpha)),
        "ci_high_raw": float(np.quantile(raw_boot, 1.0 - alpha)),
        "ci_low_percent": float(np.quantile(pct_boot, alpha)),
        "ci_high_percent": float(np.quantile(pct_boot, 1.0 - alpha)),
        "se_raw": float(np.std(raw_boot, ddof=1)),
        "seed_min_percent": float(np.min(seed_pct)),
        "seed_max_percent": float(np.max(seed_pct)),
        "positive_seed_fraction": float(np.mean(seed_raw > 0)),
        "negative_seed_fraction": float(np.mean(seed_raw < 0)),
    }
