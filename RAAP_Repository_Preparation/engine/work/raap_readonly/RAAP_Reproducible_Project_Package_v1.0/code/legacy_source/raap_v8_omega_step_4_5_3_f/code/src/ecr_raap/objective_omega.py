"""Provider objective for the V8-omega extension.

The V7 revenue and downstream-exposure terms are left unchanged. V8 adds
the expected excess-capacity term O with nonnegative shadow price omega:

    J = R - lambda * L - omega * O.
"""

from __future__ import annotations

import numpy as np


def provider_objective(
    revenue: float | np.ndarray,
    exposure: float | np.ndarray,
    exceedance: float | np.ndarray,
    lam: float,
    omega: float,
) -> float | np.ndarray:
    """Return R - lam L - omega O for scalar or array inputs."""
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError("lam must be finite and nonnegative")
    if not np.isfinite(omega) or omega < 0.0:
        raise ValueError("omega must be finite and nonnegative")

    value = (
        np.asarray(revenue, dtype=float)
        - float(lam) * np.asarray(exposure, dtype=float)
        - float(omega) * np.asarray(exceedance, dtype=float)
    )
    return float(value) if value.ndim == 0 else value


def compute_objective(
    revenue: float | np.ndarray,
    exposure: float | np.ndarray,
    exceedance: float | np.ndarray,
    lam: float,
    omega: float,
) -> float | np.ndarray:
    """Backward-compatible name used by the Step 4.5.3 branch."""
    return provider_objective(revenue, exposure, exceedance, lam, omega)
