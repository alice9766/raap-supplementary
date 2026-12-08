"""Shared service-level admission-quantile calculations.

All reported policy classes use the same frozen ``SLAConfig`` and the same
admission-quantile estimator. Rank-dependent policies retain their own revenue
and exposure coefficient tables, while common-allowance policies share the
uniform SLA feasibility rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .capacity_sla import (
    clopper_pearson_upper,
    k_epsilon_empirical,
    k_epsilon_from_alpha,
)
from .config import ModelConfig


KMethod = Literal["point_alpha", "empirical", "alpha_ucb"]


# ---------------------------------------------------------------------
# SLAConfig -- one frozen object shared by all policy classes
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class SLAConfig:
    """The service-level contract. Pass ONE instance to every mechanism.

    Two admissible conservatism modes, never both (patch 2):

      margin-only : k_method in {point_alpha, empirical},
                    eps_design < eps_report, ucb_conf is None
      ucb-only    : k_method == alpha_ucb,
                    eps_design == eps_report, ucb_conf is not None

    Stacking a design margin on top of a Clopper-Pearson upper bound compounds
    two conservatism devices whose joint tightness is unknown. It can push the
    realized violation rate an order of magnitude below the committed level,
    silently sacrificing the provider objective. The constructor therefore refuses the combination.
    """
    eps_report: float = 0.05
    eps_design: float = 0.04
    k_method: KMethod = "point_alpha"
    ucb_conf: float | None = None
    audit_conf: float = 0.95

    def __post_init__(self) -> None:
        if not (0.0 < self.eps_report < 1.0):
            raise ValueError(f"eps_report must lie in (0,1); got {self.eps_report}")
        if not (0.0 < self.eps_design <= self.eps_report):
            raise ValueError(
                f"eps_design must lie in (0, eps_report]; got {self.eps_design} "
                f"with eps_report={self.eps_report}"
            )
        if self.k_method not in ("point_alpha", "empirical", "alpha_ucb"):
            raise ValueError(f"unknown k_method: {self.k_method!r}")

        margin = self.eps_design < self.eps_report
        ucb = self.k_method == "alpha_ucb"

        if ucb and self.ucb_conf is None:
            raise ValueError("k_method='alpha_ucb' requires ucb_conf")
        if not ucb and self.ucb_conf is not None:
            raise ValueError(
                "ucb_conf is set but k_method is not 'alpha_ucb'. Use ucb-only or "
                "margin-only; do not carry a UCB confidence in margin mode."
            )
        if ucb and margin:
            raise ValueError(
                "margin+ucb stacking is forbidden. Use margin-only "
                "(eps_design < eps_report, point_alpha/empirical) or ucb-only "
                "(eps_design == eps_report, alpha_ucb)."
            )
        if self.k_method == "empirical" and not margin:
            # Would be labelled 'point-alpha-no-margin' by `mode`, which is false.
            # The S1 audit table admits exactly three modes; do not invent a
            # fourth. Use empirical WITH a margin, or point_alpha without one.
            raise ValueError(
                "empirical-no-margin is not a reported production mode. "
                "Use margin-only empirical (eps_design < eps_report) or "
                "point-alpha-no-margin (k_method='point_alpha')."
            )

    @property
    def mode(self) -> str:
        """One of exactly three strings admitted by the S1 audit table.

        NOTE for the S1 table: `mode` records the CONSERVATISM device, not the
        estimator. margin-only covers both (point_alpha, margin) and
        (empirical, margin); those two are indistinguishable in `mode` alone.
        Report `k_method` as its own column, or the audit under-identifies the
        production configuration.
        """
        if self.k_method == "alpha_ucb":
            return "ucb-only"
        if self.eps_design < self.eps_report:
            return "margin-only"
        return "point-alpha-no-margin"   # implies k_method == 'point_alpha'



MARGIN_ONLY = SLAConfig(eps_report=0.05, eps_design=0.04,
                        k_method="point_alpha", ucb_conf=None)
UCB_ONLY = SLAConfig(eps_report=0.05, eps_design=0.05,
                     k_method="alpha_ucb", ucb_conf=0.95)


# ---------------------------------------------------------------------
# Admission counts and K series
# ---------------------------------------------------------------------

def admission_counts(admitted: np.ndarray) -> np.ndarray:
    """Realized number of admitted buyers per market.

    admitted : bool, shape (markets, n_buyers) or (n_thresholds, markets, n_buyers)
    returns  : int,  shape (markets,)          or (n_thresholds, markets)
    """
    a = np.asarray(admitted)
    if a.ndim not in (2, 3):
        raise ValueError(f"admitted must be 2D or 3D; got shape {a.shape}")
    return a.sum(axis=-1).astype(int)


@dataclass(frozen=True)
class KSeries:
    admitted_counts: np.ndarray   # (T, markets)
    alpha_hat: np.ndarray         # (T,)
    k_eps: np.ndarray             # (T,) int
    m_calib: int
    n_buyer: int
    sla: SLAConfig

    def k_at(self, index: int) -> int:
        return int(self.k_eps[index])


def k_series_from_counts(counts: np.ndarray, n_buyer: int, sla: SLAConfig) -> KSeries:
    """The single K_eps entry point shared by all policy classes.

    counts : int, shape (markets,) or (n_thresholds, markets)
    """
    c = np.atleast_2d(np.asarray(counts, dtype=int))
    if c.ndim != 2:
        raise ValueError(f"counts must be 1D or 2D; got shape {c.shape}")
    n_threshold, markets = c.shape
    if markets == 0:
        raise ValueError("counts has no markets; cannot estimate K.")

    alpha_hat = np.empty(n_threshold)
    k_eps = np.empty(n_threshold, dtype=int)

    for t in range(n_threshold):
        row = c[t]
        alpha_hat[t] = float(row.mean()) / n_buyer

        if sla.k_method == "point_alpha":
            k_eps[t] = k_epsilon_from_alpha(float(alpha_hat[t]), n_buyer, sla.eps_design)
        elif sla.k_method == "empirical":
            k_eps[t] = k_epsilon_empirical(row, sla.eps_design)
        else:  # alpha_ucb
            successes = int(row.sum())
            trials = int(markets * n_buyer)
            alpha_ucb = clopper_pearson_upper(successes, trials, conf=sla.ucb_conf)
            k_eps[t] = k_epsilon_from_alpha(alpha_ucb, n_buyer, sla.eps_design)

    return KSeries(admitted_counts=c, alpha_hat=alpha_hat, k_eps=k_eps,
                   m_calib=int(markets), n_buyer=int(n_buyer), sla=sla)


def k_series_from_admission(admitted: np.ndarray, sla: SLAConfig) -> KSeries:
    a = np.asarray(admitted)
    n_buyer = int(a.shape[-1])
    return k_series_from_counts(admission_counts(a), n_buyer, sla)


# ---------------------------------------------------------------------
# Common-allowance SLA rule
# ---------------------------------------------------------------------

def uniform_quota_sla(net_positive: bool, k_eps: int, cfg: ModelConfig) -> float | None:
    """Largest admissible common quota under the SLA prefix constraint.

    A uniform d gives prefix sum_{j<=K} d_j = K*d, so the SLA reads K*d <= C,
    i.e. d <= C/K. When K == 0 the prefix is an empty sum and the SLA is slack
    for every admissible d (Lemma X remark), so the cap binds instead.

    Returns None if the resulting quota falls below the floor, or if the
    objective coefficient sum is nonpositive.
    """
    if not net_positive:
        return None
    if k_eps < 0 or k_eps > cfg.n_buyers:
        raise ValueError(f"k_eps out of range [0, {cfg.n_buyers}]: {k_eps}")

    q = cfg.quota_cap if k_eps == 0 else min(cfg.quota_cap, cfg.capacity / float(k_eps))
    return None if q < cfg.quota_floor - 1e-9 else float(q)


def sla_floor_feasible(k_eps: int, cfg: ModelConfig, tol: float = 1e-9) -> bool:
    """SLA floor test: K * d_floor <= C.  NOT  d_floor * sum_j q_j <= C."""
    return cfg.quota_floor * float(k_eps) <= cfg.capacity + tol


# ---------------------------------------------------------------------
# Provenance -- identical block for every mechanism
# ---------------------------------------------------------------------

def make_sla_provenance(sla: SLAConfig, cfg: ModelConfig,
                        liability_price: float, gamma: float) -> dict:
    """Consumed by protocol_checks.check_same_sla and check_same_k_method.

    Because every mechanism receives the same SLAConfig, the (k_method,
    eps_design, ucb_conf) triple cannot diverge unless someone constructs a
    second SLAConfig -- which the pilot runner must not do.
    """
    return {
        "eps_report": float(sla.eps_report),
        "eps_design": float(sla.eps_design),
        "k_method": str(sla.k_method),
        "ucb_conf": sla.ucb_conf,
        "capacity": float(cfg.capacity),
        "lambda_": float(liability_price),
        "gamma": float(gamma),
    }
