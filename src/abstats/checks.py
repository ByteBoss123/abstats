"""Trust checks and result classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import chisquare, norm

from .lift import LiftResult

__all__ = ["SRMResult", "Verdict", "classify", "srm_test"]


@dataclass(frozen=True)
class SRMResult:
    observed: tuple[int, ...]
    expected_share: tuple[float, ...]
    chi2: float
    p_value: float
    threshold: float

    @property
    def mismatch(self) -> bool:
        return self.p_value < self.threshold


def srm_test(
    counts: Sequence[int], expected_share: Sequence[float] | None = None, threshold: float = 0.001
) -> SRMResult:
    """Sample ratio mismatch test (chi-square goodness of fit).

    A p-value below ``threshold`` (0.001 by convention) means assignment or
    logging is broken and the lift estimate should not be trusted.
    """
    obs = np.asarray(counts, dtype=float)
    share = (
        np.full(obs.size, 1 / obs.size)
        if expected_share is None
        else np.asarray(expected_share, dtype=float)
    )
    if share.size != obs.size or not np.isclose(share.sum(), 1):
        raise ValueError("expected_share must match counts and sum to 1")
    chi2, p = chisquare(obs, share * obs.sum())
    return SRMResult(
        tuple(int(v) for v in obs), tuple(float(s) for s in share), float(chi2), float(p), threshold
    )


@dataclass(frozen=True)
class BalanceResult:
    names: tuple[str, ...]
    smd: tuple[float, ...]  # standardized mean difference, treatment minus control
    z: tuple[float, ...]
    p_value: tuple[float, ...]
    threshold: float  # per-covariate threshold after Bonferroni correction

    @property
    def imbalanced(self) -> tuple[str, ...]:
        return tuple(n for n, p in zip(self.names, self.p_value) if p < self.threshold)

    @property
    def ok(self) -> bool:
        """True if no covariate is more imbalanced than randomization explains."""
        return not self.imbalanced


def balance_from_smd(
    smd: Sequence[float],
    n_control: int,
    n_treatment: int,
    names: Sequence[str] | None = None,
    alpha: float = 0.001,
) -> BalanceResult:
    """Pre-treatment covariate balance test from standardized mean differences.

    Under randomization, SMD / sqrt(1/n_c + 1/n_t) is approximately N(0, 1).
    Use this with SMDs computed in a warehouse. ``alpha`` is family-wise and is
    Bonferroni-split across covariates. CUPED assumes balance: if this check
    fails, the CUPED-adjusted estimate is biased and the raw estimate should be used.
    """
    d = np.asarray(smd, dtype=float)
    names = tuple(names) if names is not None else tuple(f"x{i}" for i in range(d.size))
    if len(names) != d.size:
        raise ValueError("names must match smd length")
    z = d / np.sqrt(1 / n_control + 1 / n_treatment)
    p = 2 * norm.sf(np.abs(z))
    return BalanceResult(
        names, tuple(map(float, d)), tuple(map(float, z)), tuple(map(float, p)), alpha / d.size
    )


def covariate_balance(x_control, x_treatment, names=None, alpha: float = 0.001) -> BalanceResult:
    """Covariate balance test from raw pre-treatment covariates (n x k arrays)."""
    xc = np.asarray(x_control, dtype=float)
    xt = np.asarray(x_treatment, dtype=float)
    xc = xc.reshape(-1, 1) if xc.ndim == 1 else xc
    xt = xt.reshape(-1, 1) if xt.ndim == 1 else xt
    pooled_sd = np.sqrt((xc.var(axis=0, ddof=1) + xt.var(axis=0, ddof=1)) / 2)
    smd = (xt.mean(axis=0) - xc.mean(axis=0)) / pooled_sd
    return balance_from_smd(smd, xc.shape[0], xt.shape[0], names, alpha)


@dataclass(frozen=True)
class Verdict:
    label: str  # "positive", "negative", "flat", "inconclusive"
    reason: str
    achieved_mde: float  # absolute effect detectable at 80% power with this n and variance


def classify(result: LiftResult, practical_threshold: float, power: float = 0.8) -> Verdict:
    """Turn a lift result into a decision-ready label.

    - positive / negative: the CI excludes zero.
    - flat: the CI includes zero but lies entirely inside
      +-``practical_threshold``, so the test rules out any effect that matters.
    - inconclusive: the CI is too wide to rule out a meaningful effect.
    """
    if practical_threshold <= 0:
        raise ValueError("practical_threshold must be positive (absolute units)")
    lo, hi = result.abs_ci
    za = norm.ppf(1 - result.alpha / 2)
    achieved = float((za + norm.ppf(power)) * result.se)
    if lo > 0:
        return Verdict("positive", f"CI [{lo:.4g}, {hi:.4g}] is above 0", achieved)
    if hi < 0:
        return Verdict("negative", f"CI [{lo:.4g}, {hi:.4g}] is below 0", achieved)
    if -practical_threshold < lo and hi < practical_threshold:
        return Verdict(
            "flat",
            f"CI [{lo:.4g}, {hi:.4g}] lies inside +-{practical_threshold:.4g}",
            achieved,
        )
    return Verdict(
        "inconclusive",
        f"CI [{lo:.4g}, {hi:.4g}] includes 0 and effects beyond +-{practical_threshold:.4g}",
        achieved,
    )
