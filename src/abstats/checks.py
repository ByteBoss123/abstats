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
