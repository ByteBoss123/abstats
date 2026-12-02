"""Treatment-versus-control comparison with absolute and relative lift CIs.

Inference uses the large-sample normal approximation with unpooled (Welch)
standard errors. The relative-lift interval uses the delta method on the ratio
of means, which is the standard choice in online experimentation platforms.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm

__all__ = ["LiftResult", "compare", "compare_from_stats"]


@dataclass(frozen=True)
class LiftResult:
    n_control: int
    n_treatment: int
    mean_control: float
    mean_treatment: float
    abs_lift: float
    abs_ci: tuple[float, float]
    rel_lift: float
    rel_ci: tuple[float, float]
    se: float
    z: float
    p_value: float
    alpha: float

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict:
        return asdict(self)


def compare_from_stats(
    n_control: int,
    mean_control: float,
    var_control: float,
    n_treatment: int,
    mean_treatment: float,
    var_treatment: float,
    alpha: float = 0.05,
) -> LiftResult:
    """Compare arms from sufficient statistics (n, mean, sample variance).

    This is the entry point for warehouse-side aggregation: compute
    ``COUNT``, ``AVG`` and ``VAR_SAMP`` per arm in SQL and pass them here.
    """
    if n_control < 2 or n_treatment < 2:
        raise ValueError("each arm needs at least 2 observations")
    v_c = var_control / n_control
    v_t = var_treatment / n_treatment
    se = math.sqrt(v_c + v_t)
    diff = mean_treatment - mean_control
    zc = norm.ppf(1 - alpha / 2)
    z = diff / se if se > 0 else 0.0
    p = float(2 * norm.sf(abs(z)))

    if mean_control != 0:
        rel = mean_treatment / mean_control - 1
        se_rel = math.sqrt(v_t / mean_control**2 + mean_treatment**2 * v_c / mean_control**4)
        rel_ci = (rel - zc * se_rel, rel + zc * se_rel)
    else:
        rel, rel_ci = float("nan"), (float("nan"), float("nan"))

    return LiftResult(
        n_control=int(n_control),
        n_treatment=int(n_treatment),
        mean_control=float(mean_control),
        mean_treatment=float(mean_treatment),
        abs_lift=float(diff),
        abs_ci=(float(diff - zc * se), float(diff + zc * se)),
        rel_lift=float(rel),
        rel_ci=(float(rel_ci[0]), float(rel_ci[1])),
        se=float(se),
        z=float(z),
        p_value=p,
        alpha=alpha,
    )


def compare(control, treatment, alpha: float = 0.05) -> LiftResult:
    """Compare two arrays of per-user metric values."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    if np.isnan(c).any() or np.isnan(t).any():
        raise ValueError("metric arrays contain NaN")
    return compare_from_stats(
        c.size, c.mean(), c.var(ddof=1), t.size, t.mean(), t.var(ddof=1), alpha
    )
