"""
capacity_sla.py
SLA (chance-constrained) capacity primitives.

Locked symbols (do not reuse):
    alpha      : individual admission probability  Pr(e^kappa * v >= r)
    eps        : SLA violation tolerance (eps_design or eps_report)
    K          : SLA prefix index K_eps(kappa, r)
    n_buyer    : number of buyers per market
    m_calib    : number of calibration markets used to estimate alpha / A
    q_agg      : realized aggregate quota  sum_i x_i   (NEVER call this `S`)
    n_seed     : number of root seeds       (NEVER call this `S`)

Reference: Lemma X (SLA capacity reduction).
    Pr(sum_i x_i <= C) >= 1 - eps   <=>   sum_{j=1}^{K_eps} d_j <= C
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import scipy.stats


# ---------------------------------------------------------------------
# K_epsilon: production (parametric) route
# ---------------------------------------------------------------------

def k_epsilon_from_alpha(alpha: float, n_buyer: int, eps: float) -> int:
    """min{k : Pr(A <= k) >= 1 - eps} with A ~ Bin(n_buyer, alpha).

    Valid only under Assumption 3.1 (admission indicators iid across buyers).
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0,1]; got {alpha}.")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must lie in (0,1); got {eps}.")
    return int(scipy.stats.binom.ppf(1.0 - eps, n_buyer, alpha))


def k_epsilon_from_alpha_ucb(
    admitted_count: int,
    total_count: int,
    n_buyer: int,
    eps: float,
    conf: float = 0.95,
) -> int:
    """UCB-only fallback. Uses the Clopper-Pearson upper bound on alpha.

    K_eps is nondecreasing in alpha, and the prefix constraint tightens as K
    grows, so an upper bound on alpha yields a conservative K.
    """
    alpha_ucb = clopper_pearson_upper(admitted_count, total_count, conf=conf)
    return k_epsilon_from_alpha(alpha_ucb, n_buyer, eps)


# ---------------------------------------------------------------------
# K_epsilon: empirical sentinel route
# ---------------------------------------------------------------------

def k_epsilon_empirical(admitted_counts: np.ndarray, eps: float) -> int:
    """min{k : Fhat(k) >= 1 - eps} from the empirical distribution of A.

    Deliberately NOT np.quantile: interpolation conventions on a discrete
    support do not coincide with the definition in Lemma X.
    """
    if admitted_counts is None or len(admitted_counts) == 0:
        raise ValueError("admitted_counts is empty; cannot compute empirical K.")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must lie in (0,1); got {eps}.")

    counts = np.asarray(admitted_counts)
    max_k = int(np.max(counts))
    for k in range(max_k + 1):
        if np.mean(counts <= k) >= 1.0 - eps:
            return k
    raise RuntimeError("Unreachable: empirical CDF did not reach 1.")


def k_tolerance(alpha: float, n_buyer: int, m_calib: int) -> int:
    """Two-sigma sentinel tolerance, scaled by the calibration sample size.

    The dominant error in K_param is  (dK/dalpha) * se(alpha_hat)
      ~ n_buyer * sqrt(alpha(1-alpha) / (m_calib * n_buyer))
      = sqrt(n_buyer * alpha(1-alpha) / m_calib).

    A fixed tolerance of 1 is too loose for large n_buyer and would mask
    violations of the binomial (iid) assumption -- the sentinel's sole purpose.
    """
    if m_calib is None or m_calib <= 0:
        raise ValueError("m_calib must be positive for the K tolerance.")
    a = float(min(max(alpha, 0.0), 1.0))
    tol = int(np.ceil(2.0 * np.sqrt(n_buyer * a * (1.0 - a) / m_calib)))
    return max(1, tol)


@dataclass
class KSentinelResult:
    """Diagnostic record for numerical capacity checks; this function never raises."""
    module: str
    scenario: str
    policy: str
    k_param_point: int
    k_empirical: int
    k_selected: int
    k_tolerance: int
    m_calib: int
    alpha_hat: float
    k_method: str
    k_pass: bool

    def as_row(self) -> dict:
        return asdict(self)


def k_epsilon_crosscheck(
    alpha_hat: float,
    admitted_counts: np.ndarray,
    n_buyer: int,
    eps: float,
    m_calib: int,
    k_selected: int,
    module: str = "",
    scenario: str = "",
    policy: str = "",
    k_method: str = "point_alpha",
) -> KSentinelResult:
    """Parametric vs empirical cross-check.

    Returns a diagnostic record. It does NOT raise on mismatch: the S4 audit
    the caller may record infeasibility without interrupting a larger experiment.

    Note: under k_method == 'alpha_ucb' we expect k_selected > k_param_point.
    That is by design and is NOT a sentinel failure. The sentinel compares the
    two *point* routes only.
    """
    k_param = k_epsilon_from_alpha(alpha_hat, n_buyer, eps)
    k_emp = k_epsilon_empirical(admitted_counts, eps)
    tol = k_tolerance(alpha_hat, n_buyer, m_calib)

    return KSentinelResult(
        module=module,
        scenario=scenario,
        policy=policy,
        k_param_point=k_param,
        k_empirical=k_emp,
        k_selected=k_selected,
        k_tolerance=tol,
        m_calib=int(m_calib),
        alpha_hat=float(alpha_hat),
        k_method=k_method,
        k_pass=bool(abs(k_param - k_emp) <= tol),
    )


# ---------------------------------------------------------------------
# SLA satisfaction audit
# ---------------------------------------------------------------------

def clopper_pearson_upper(successes: int, trials: int, conf: float = 0.95) -> float:
    """Exact one-sided upper confidence bound on a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive.")
    if successes >= trials:
        return 1.0
    return float(scipy.stats.beta.ppf(conf, successes + 1, trials - successes))


@dataclass
class SLAAuditResult:
    scenario: str
    policy: str
    mode: str                    # margin-only | ucb-only | point-alpha-no-margin
    eps_design: float
    eps_report: float
    empirical_violation: float
    violation_ucb: float
    sla_met: bool

    def as_row(self) -> dict:
        return asdict(self)


def sla_audit(
    q_agg: np.ndarray,
    capacity: float,
    eps_report: float,
    eps_design: float,
    mode: str,
    scenario: str = "",
    policy: str = "",
    audit_conf: float = 0.95,
) -> SLAAuditResult:
    """Feasibility is judged by Pr(q_agg > C), never by E[q_agg]/C.

    Both the point estimate and the upper confidence bound are reported;
    The reported service requirement is supported when the UCB is at or below eps_report.
    """
    q = np.asarray(q_agg)
    if q.size == 0:
        raise ValueError("q_agg is empty; cannot audit the SLA.")

    violations = int(np.sum(q > capacity))
    n_market = int(q.size)
    point = violations / n_market
    ucb = clopper_pearson_upper(violations, n_market, conf=audit_conf)

    return SLAAuditResult(
        scenario=scenario,
        policy=policy,
        mode=mode,
        eps_design=float(eps_design),
        eps_report=float(eps_report),
        empirical_violation=float(point),
        violation_ucb=float(ucb),
        sla_met=bool(ucb <= eps_report),
    )
