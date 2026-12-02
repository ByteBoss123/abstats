"""Group sequential testing with Lan-DeMets alpha spending.

Two-sided symmetric efficacy boundaries for K interim analyses at information
fractions 0 < t_1 < ... < t_K <= 1. Boundaries are computed with the
recursive numerical integration of Armitage, McPherson and Rowe (1969), as
described in Jennison and Turnbull, *Group Sequential Methods* (2000), ch. 19.

Because boundaries come from a spending function, looks need not be equally
spaced or planned exactly: call :func:`boundaries` with the information
fractions actually observed so far.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "SequentialDecision",
    "boundaries",
    "crossing_probabilities",
    "inflation_factor",
    "obrien_fleming_spending",
    "pocock_spending",
    "sequential_test",
]

_GRID = 1601  # odd, for Simpson's rule


def obrien_fleming_spending(t, alpha: float = 0.05):
    """Lan-DeMets O'Brien-Fleming-type spending (two-sided alpha)."""
    t = np.asarray(t, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(t > 0, 2 - 2 * norm.cdf(norm.ppf(1 - alpha / 2) / np.sqrt(t)), 0.0)


def pocock_spending(t, alpha: float = 0.05):
    """Lan-DeMets Pocock-type spending."""
    t = np.asarray(t, dtype=float)
    return alpha * np.log(1 + (np.e - 1) * t)


_SPENDING: dict[str, Callable] = {"obf": obrien_fleming_spending, "pocock": pocock_spending}


def _spending_fn(spending) -> Callable:
    if callable(spending):
        return spending
    try:
        return _SPENDING[spending]
    except KeyError as e:
        raise ValueError(f"unknown spending function {spending!r}; use 'obf' or 'pocock'") from e


def _check_t(t: Sequence[float]) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("information fractions must be a non-empty 1-D sequence")
    if t[0] <= 0 or t[-1] > 1 + 1e-12 or np.any(np.diff(t) <= 0):
        raise ValueError("information fractions must be strictly increasing in (0, 1]")
    return t


def _simpson_weights(a: float, b: float, n: int = _GRID) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(a, b, n)
    h = (b - a) / (n - 1)
    w = np.ones(n)
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    return x, w * h / 3


class _Recursion:
    """Sub-density of Z_k on the continuation region, carried look to look."""

    def __init__(self, t: np.ndarray, drift: float):
        self.t = t
        self.drift = drift  # E[Z_k] = drift * sqrt(t_k)
        self.k = -1
        self.x = None  # grid on continuation region of previous look
        self.wf = None  # quadrature weight * density on that grid

    def exit_prob(self, k: int, c: float) -> tuple[float, float]:
        """(upper, lower) crossing probability at look k for boundary +-c."""
        tk = self.t[k]
        if k == 0:
            mu = self.drift * np.sqrt(tk)
            return float(norm.sf(c - mu)), float(norm.cdf(-c - mu))
        tp = self.t[k - 1]
        dt = tk - tp
        m = self.x * np.sqrt(tp) + self.drift * dt
        s = np.sqrt(dt)
        up = norm.sf((c * np.sqrt(tk) - m) / s)
        lo = norm.cdf((-c * np.sqrt(tk) - m) / s)
        return float(self.wf @ up), float(self.wf @ lo)

    def advance(self, k: int, c: float) -> None:
        """Move the density to look k, restricted to |z| < c."""
        tk = self.t[k]
        x, w = _simpson_weights(-c, c)
        if k == 0:
            f = norm.pdf(x - self.drift * np.sqrt(tk))
        else:
            tp = self.t[k - 1]
            dt = tk - tp
            s = np.sqrt(dt)
            m = self.x[:, None] * np.sqrt(tp) + self.drift * dt
            kern = norm.pdf((x[None, :] * np.sqrt(tk) - m) / s) * np.sqrt(tk) / s
            f = self.wf @ kern
        self.x, self.wf, self.k = x, w * f, k


def boundaries(t: Sequence[float], alpha: float = 0.05, spending="obf") -> np.ndarray:
    """Two-sided z-boundaries for looks at information fractions ``t``.

    The last look spends all remaining alpha only if ``t[-1] == 1``.
    """
    t = _check_t(t)
    cum = _spending_fn(spending)(t, alpha)
    inc = np.diff(np.concatenate([[0.0], cum]))
    rec = _Recursion(t, drift=0.0)
    out = np.empty(t.size)
    for k in range(t.size):
        target = inc[k]
        if target <= 1e-15:
            c = np.inf
            out[k] = c
            rec.advance(k, 12.0)
            continue

        def f(c, k=k, target=target):
            u, lo = rec.exit_prob(k, c)
            return u + lo - target

        c = brentq(f, 1e-6, 12.0, xtol=1e-10)
        out[k] = c
        rec.advance(k, c)
    return out


def crossing_probabilities(bounds: Sequence[float], t: Sequence[float], drift: float = 0.0):
    """Per-look probability of first crossing the upper and lower boundary.

    ``drift`` is the expected z-statistic at full information (t = 1).
    Returns arrays ``(upper, lower)``.
    """
    t = _check_t(t)
    b = np.asarray(bounds, dtype=float)
    if b.size != t.size:
        raise ValueError("bounds and t must have the same length")
    rec = _Recursion(t, drift)
    up, lo = np.empty(t.size), np.empty(t.size)
    for k in range(t.size):
        c = min(b[k], 12.0)
        up[k], lo[k] = rec.exit_prob(k, c)
        rec.advance(k, c)
    return up, lo


def inflation_factor(
    t: Sequence[float], alpha: float = 0.05, power: float = 0.8, spending="obf"
) -> float:
    """Maximum sample size of the sequential design relative to a fixed design."""
    b = boundaries(t, alpha, spending)
    fixed = norm.ppf(1 - alpha / 2) + norm.ppf(power)

    def g(d):
        u, lo = crossing_probabilities(b, t, drift=d)
        return u.sum() + lo.sum() - power

    d = brentq(g, fixed * 0.5, fixed * 2.0, xtol=1e-8)
    return float((d / fixed) ** 2)


@dataclass(frozen=True)
class SequentialDecision:
    stopped: bool
    stop_look: int | None  # 1-based look index where a boundary was crossed
    direction: str | None  # "positive" or "negative"
    z: np.ndarray
    bounds: np.ndarray
    t: np.ndarray


def sequential_test(
    z_stats: Sequence[float], t: Sequence[float], alpha: float = 0.05, spending="obf"
) -> SequentialDecision:
    """Check observed z-statistics against spending-function boundaries.

    Pass the z-statistics and information fractions of every look so far. If
    the planned maximum sample size is not yet reached, the last fraction is
    below 1 and the test simply reports whether any boundary was crossed.
    """
    z = np.asarray(z_stats, dtype=float)
    t = _check_t(t)
    if z.size != t.size:
        raise ValueError("z_stats and t must have the same length")
    b = boundaries(t, alpha, spending)
    for k in range(z.size):
        if abs(z[k]) >= b[k]:
            return SequentialDecision(
                True, k + 1, "positive" if z[k] > 0 else "negative", z, b, t
            )
    return SequentialDecision(False, None, None, z, b, t)
