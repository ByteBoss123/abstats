"""CUPED variance reduction (Deng, Xu, Kohavi and Walker, WSDM 2013).

Each user's metric y is adjusted with pre-experiment covariates X:

    y_adj = y - (X - mean(X)) @ theta,  theta = Cov(X)^-1 Cov(X, y)

theta is estimated on the pooled sample, so the adjustment does not depend on
treatment assignment. Covariates must be measured before randomization;
anything the treatment can move will bias the estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lift import LiftResult, compare

__all__ = ["CupedResult", "cuped"]


@dataclass(frozen=True)
class CupedResult:
    theta: np.ndarray
    variance_reduction: float  # 1 - se_adj^2 / se_raw^2
    raw: LiftResult
    adjusted: LiftResult


def _as_2d(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x.reshape(-1, 1) if x.ndim == 1 else x


def cuped(y_control, y_treatment, x_control, x_treatment, alpha: float = 0.05) -> CupedResult:
    """Return raw and CUPED-adjusted comparisons of treatment vs control."""
    yc = np.asarray(y_control, dtype=float)
    yt = np.asarray(y_treatment, dtype=float)
    xc, xt = _as_2d(x_control), _as_2d(x_treatment)
    if xc.shape[0] != yc.size or xt.shape[0] != yt.size:
        raise ValueError("covariate rows must match metric length in each arm")

    y = np.concatenate([yc, yt])
    x = np.vstack([xc, xt])
    xm = x.mean(axis=0)
    xd = x - xm
    cov_xx = xd.T @ xd / (len(y) - 1)
    cov_xy = xd.T @ (y - y.mean()) / (len(y) - 1)
    theta = np.linalg.lstsq(cov_xx, cov_xy, rcond=None)[0]

    adj_c = yc - (xc - xm) @ theta
    adj_t = yt - (xt - xm) @ theta
    raw = compare(yc, yt, alpha)
    adjusted = compare(adj_c, adj_t, alpha)
    vr = 1 - adjusted.se**2 / raw.se**2
    return CupedResult(theta=theta, variance_reduction=float(vr), raw=raw, adjusted=adjusted)
