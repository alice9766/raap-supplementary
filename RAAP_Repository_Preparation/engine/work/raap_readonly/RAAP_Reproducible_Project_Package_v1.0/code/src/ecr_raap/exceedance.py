"""Expected excess-capacity primitives for V8-omega."""

from __future__ import annotations

import numpy as np


TOL = 1e-12


def admission_count_probabilities(
    admitted_counts: np.ndarray,
    n_buyer: int | None = None,
) -> np.ndarray:
    """Convert realized admission counts into a probability vector on 0..n."""
    counts_raw = np.asarray(admitted_counts)
    if counts_raw.ndim != 1 or counts_raw.size == 0:
        raise ValueError("admitted_counts must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(counts_raw)):
        raise ValueError("admitted_counts contains non-finite values")
    if not np.all(np.equal(counts_raw, np.floor(counts_raw))):
        raise ValueError("admitted_counts must contain integers")
    counts = counts_raw.astype(int)
    if np.any(counts < 0):
        raise ValueError("admitted_counts cannot be negative")
    if n_buyer is None:
        n_buyer = int(counts.max(initial=0))
    if n_buyer < 0 or np.any(counts > n_buyer):
        raise ValueError("admitted_counts lies outside 0..n_buyer")
    return np.bincount(counts, minlength=n_buyer + 1).astype(float) / counts.size


def normalize_admission_count_prob(
    admission_count_prob: np.ndarray,
    n_buyer: int | None = None,
) -> np.ndarray:
    """Validate a probability vector whose index is the admitted-buyer count."""
    prob = np.asarray(admission_count_prob, dtype=float)
    if prob.ndim != 1 or prob.size == 0:
        raise ValueError("admission_count_prob must be a nonempty one-dimensional array")
    if n_buyer is not None and prob.size != n_buyer + 1:
        raise ValueError(
            f"admission_count_prob must have length {n_buyer + 1}; got {prob.size}"
        )
    if not np.all(np.isfinite(prob)):
        raise ValueError("admission_count_prob contains non-finite values")
    if np.any(prob < -TOL):
        raise ValueError("admission_count_prob cannot contain negative probabilities")
    prob = np.maximum(prob, 0.0)
    total = float(prob.sum())
    if total <= 0.0:
        raise ValueError("admission_count_prob must have positive total mass")
    if not np.isclose(total, 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError(f"admission_count_prob must sum to one; got {total}")
    return prob / total


def aggregate_quota_by_admission_count(quota: np.ndarray) -> np.ndarray:
    """Return S_a = sum of the first a quotas for a=0,...,n."""
    d = np.asarray(quota, dtype=float)
    if d.ndim != 1:
        raise ValueError("quota must be one-dimensional")
    if not np.all(np.isfinite(d)) or np.any(d < -TOL):
        raise ValueError("quota must be finite and nonnegative")
    return np.concatenate(([0.0], np.cumsum(d)))


def expected_exceedance(
    admission_count_prob: np.ndarray,
    quota: np.ndarray,
    capacity: float,
) -> float:
    """Compute E[(S_A-C)^+] exactly from the admission-count distribution."""
    d = np.asarray(quota, dtype=float)
    prob = normalize_admission_count_prob(admission_count_prob, d.size)
    if not np.isfinite(capacity) or capacity < 0.0:
        raise ValueError("capacity must be finite and nonnegative")
    loads = aggregate_quota_by_admission_count(d)
    return float(prob @ np.maximum(loads - float(capacity), 0.0))


def exceedance_probability(
    admission_count_prob: np.ndarray,
    quota: np.ndarray,
    capacity: float,
    tol: float = TOL,
) -> float:
    """Compute Pr(S_A>C), with tol used only for the strict comparison."""
    d = np.asarray(quota, dtype=float)
    prob = normalize_admission_count_prob(admission_count_prob, d.size)
    loads = aggregate_quota_by_admission_count(d)
    return float(prob[loads > float(capacity) + tol].sum())
