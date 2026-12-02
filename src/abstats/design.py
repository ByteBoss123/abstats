"""Experiment design: sample size, minimum detectable effect, and power.

All formulas use the normal approximation for a difference in means between a
control arm (n_control) and a treatment arm (n_treatment = ratio * n_control).
A binary metric is a mean of 0/1 values with variance p * (1 - p).

``variance_reduction`` is the fraction of metric variance removed by an
adjustment such as CUPED (0.2 means the adjusted variance is 80% of the raw
variance). It lets you size a test for the variance you will actually analyze.
"""

from __future__ import annotations

import math

from scipy.stats import norm

__all__ = ["mde", "power", "sample_size", "sample_size_proportion"]


def _z_alpha(alpha: float, two_sided: bool) -> float:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    return norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)


def _check(power_: float, ratio: float, variance_reduction: float) -> None:
    if not 0 < power_ < 1:
        raise ValueError("power must be in (0, 1)")
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    if not 0 <= variance_reduction < 1:
        raise ValueError("variance_reduction must be in [0, 1)")


def sample_size(
    sd: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> tuple[int, int]:
    """Users per arm needed to detect an absolute difference ``mde_abs``.

    Assumes equal variance ``sd**2`` in both arms. Returns
    ``(n_control, n_treatment)``, each rounded up.
    """
    _check(power, ratio, variance_reduction)
    if sd <= 0 or mde_abs == 0:
        raise ValueError("sd must be positive and mde_abs non-zero")
    var = sd**2 * (1 - variance_reduction)
    z = _z_alpha(alpha, two_sided) + norm.ppf(power)
    n_c = z**2 * var * (1 + 1 / ratio) / mde_abs**2
    return math.ceil(n_c), math.ceil(n_c * ratio)


def sample_size_proportion(
    p_baseline: float,
    mde: float,
    relative: bool = True,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> tuple[int, int]:
    """Users per arm for a conversion-rate test.

    ``mde`` is relative (0.05 = +5% of baseline) when ``relative`` is True,
    otherwise absolute (0.005 = +0.5 percentage points). Uses the unpooled
    variance p_c(1-p_c)/n_c + p_t(1-p_t)/n_t.
    """
    _check(power, ratio, 0.0)
    if not 0 < p_baseline < 1:
        raise ValueError("p_baseline must be in (0, 1)")
    p_t = p_baseline * (1 + mde) if relative else p_baseline + mde
    if not 0 < p_t < 1 or p_t == p_baseline:
        raise ValueError("treatment rate implied by mde must be in (0, 1) and differ")
    delta = p_t - p_baseline
    z = _z_alpha(alpha, two_sided) + norm.ppf(power)
    n_c = z**2 * (p_baseline * (1 - p_baseline) + p_t * (1 - p_t) / ratio) / delta**2
    return math.ceil(n_c), math.ceil(n_c * ratio)


def mde(
    n_control: int,
    sd: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> float:
    """Smallest absolute difference detectable with the given ``power``."""
    _check(power, ratio, variance_reduction)
    var = sd**2 * (1 - variance_reduction)
    se = math.sqrt(var / n_control + var / (n_control * ratio))
    return (_z_alpha(alpha, two_sided) + norm.ppf(power)) * se


def power(
    n_control: int,
    sd: float,
    mde_abs: float,
    alpha: float = 0.05,
    ratio: float = 1.0,
    two_sided: bool = True,
    variance_reduction: float = 0.0,
) -> float:
    """Probability of a significant result if the true difference is ``mde_abs``."""
    _check(0.5, ratio, variance_reduction)
    var = sd**2 * (1 - variance_reduction)
    se = math.sqrt(var / n_control + var / (n_control * ratio))
    za = _z_alpha(alpha, two_sided)
    d = abs(mde_abs) / se
    if two_sided:
        return float(norm.cdf(d - za) + norm.cdf(-d - za))
    return float(norm.cdf(d - za))
