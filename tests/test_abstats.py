import math

import numpy as np
import pytest
from scipy.stats import norm

import abstats as ab

RNG = np.random.default_rng(20261201)


# ---------- design ----------
def test_power_at_mde_equals_target():
    n = 10_000
    d = ab.mde(n, sd=1.0, power=0.8)
    assert ab.power(n, sd=1.0, mde_abs=d) == pytest.approx(0.8, abs=1e-3)


def test_sample_size_round_trips_with_mde():
    n_c, n_t = ab.sample_size(sd=2.0, mde_abs=0.05)
    assert n_c == n_t
    assert ab.mde(n_c, sd=2.0) <= 0.05 < ab.mde(n_c - 50, sd=2.0)


def test_sample_size_proportion_textbook_value():
    # 12% baseline, +5% relative, alpha 0.05 two-sided, 80% power
    z = norm.ppf(0.975) + norm.ppf(0.8)
    expected = math.ceil(z**2 * (0.12 * 0.88 + 0.126 * 0.874) / 0.006**2)
    assert ab.sample_size_proportion(0.12, 0.05) == (expected, expected)


def test_variance_reduction_shrinks_sample_size():
    full = ab.sample_size(sd=1, mde_abs=0.1)[0]
    reduced = ab.sample_size(sd=1, mde_abs=0.1, variance_reduction=0.3)[0]
    assert reduced == pytest.approx(full * 0.7, rel=0.01)


def test_unequal_allocation():
    n_c, n_t = ab.sample_size(sd=1, mde_abs=0.1, ratio=2)
    assert n_t == pytest.approx(2 * n_c, abs=2)


# ---------- lift ----------
def test_compare_matches_sufficient_stats():
    c, t = RNG.normal(10, 3, 5000), RNG.normal(10.2, 3, 5200)
    a = ab.compare(c, t)
    b = ab.compare_from_stats(c.size, c.mean(), c.var(ddof=1), t.size, t.mean(), t.var(ddof=1))
    assert a == b


def test_ci_coverage_under_null():
    misses = 0
    for _ in range(2000):
        r = ab.compare(RNG.binomial(1, 0.1, 2000), RNG.binomial(1, 0.1, 2000))
        misses += r.significant
    assert 0.035 < misses / 2000 < 0.065


def test_relative_ci_coverage():
    covered = 0
    for _ in range(1000):
        r = ab.compare(RNG.exponential(10, 3000), RNG.exponential(11, 3000))
        covered += r.rel_ci[0] <= 0.1 <= r.rel_ci[1]
    assert 0.93 < covered / 1000 < 0.97


# ---------- CUPED ----------
def test_cuped_unbiased_and_reduces_variance():
    n, rho = 20_000, 0.6
    x = RNG.normal(size=2 * n)
    y = rho * x + math.sqrt(1 - rho**2) * RNG.normal(size=2 * n)
    y[n:] += 0.05
    res = ab.cuped(y[:n], y[n:], x[:n], x[n:])
    assert res.variance_reduction == pytest.approx(rho**2, abs=0.03)
    assert abs(res.adjusted.abs_lift - 0.05) < 4 * res.adjusted.se


def test_cuped_multiple_covariates():
    n = 10_000
    x = RNG.normal(size=(2 * n, 2))
    y = x @ np.array([0.5, 0.5]) + RNG.normal(size=2 * n)
    res = ab.cuped(y[:n], y[n:], x[:n], x[n:])
    assert res.theta == pytest.approx([0.5, 0.5], abs=0.05)
    assert res.variance_reduction == pytest.approx(1 / 3, abs=0.03)


def test_cuped_type_one_error():
    hits = 0
    for _ in range(1000):
        x = RNG.normal(size=4000)
        y = 0.7 * x + RNG.normal(size=4000)
        hits += ab.cuped(y[:2000], y[2000:], x[:2000], x[2000:]).adjusted.significant
    assert 0.03 < hits / 1000 < 0.07


# ---------- sequential ----------
T5 = np.linspace(0.2, 1, 5)


def test_first_boundary_is_exact():
    b = ab.boundaries(T5)
    assert b[0] == pytest.approx(norm.ppf(0.975) / math.sqrt(0.2), abs=1e-6)


def test_pocock_matches_published_values():
    # Lan-DeMets Pocock-type, K=5 equally spaced, two-sided alpha 0.05
    b = ab.boundaries(T5, spending="pocock")
    assert b == pytest.approx([2.438, 2.427, 2.410, 2.397, 2.386], abs=2e-3)


def test_single_look_is_fixed_design():
    assert ab.boundaries([1.0])[0] == pytest.approx(1.959964, abs=1e-5)


@pytest.mark.parametrize("spending", ["obf", "pocock"])
def test_boundaries_spend_exactly_alpha(spending):
    b = ab.boundaries(T5, spending=spending)
    up, lo = ab.crossing_probabilities(b, T5)
    assert up.sum() + lo.sum() == pytest.approx(0.05, abs=1e-6)


@pytest.mark.parametrize("spending", ["obf", "pocock"])
def test_monte_carlo_type_one_error(spending):
    """Simulated Brownian motion under H0 crosses the boundaries ~5% of the time."""
    t = np.array([0.1, 0.25, 0.5, 0.8, 1.0])  # unequal spacing
    b = ab.boundaries(t, spending=spending)
    sims = 200_000
    inc = RNG.normal(size=(sims, t.size)) * np.sqrt(np.diff(np.concatenate([[0], t])))
    z = np.cumsum(inc, axis=1) / np.sqrt(t)
    rate = (np.abs(z) >= b).any(axis=1).mean()
    assert rate == pytest.approx(0.05, abs=0.0025)
    naive = (np.abs(z) >= 1.96).any(axis=1).mean()
    assert naive > 0.10  # peeking at 1.96 inflates false positives


def test_inflation_factor_known_ranges():
    assert 1.02 < ab.inflation_factor(T5) < 1.05
    assert 1.19 < ab.inflation_factor(T5, spending="pocock") < 1.23


def test_sequential_test_stops_on_crossing():
    d = ab.sequential_test([1.0, 3.5, 2.0], [0.2, 0.4, 0.6])
    assert d.stopped and d.stop_look == 2 and d.direction == "positive"
    d2 = ab.sequential_test([1.0, -1.0], [0.3, 0.6])
    assert not d2.stopped


def test_bad_information_fractions():
    with pytest.raises(ValueError):
        ab.boundaries([0.5, 0.4])
    with pytest.raises(ValueError):
        ab.boundaries([0.0, 1.0])


# ---------- checks ----------
def test_srm_flags_broken_split():
    assert not ab.srm_test([50_100, 49_900]).mismatch
    assert ab.srm_test([51_000, 49_000]).mismatch


def test_classify_labels():
    def res(lo, hi):
        mid = (lo + hi) / 2
        se = (hi - lo) / (2 * norm.ppf(0.975))
        return ab.LiftResult(1, 1, 0, mid, mid, (lo, hi), 0, (0, 0), se, 0, 1, 0.05)

    assert ab.classify(res(0.01, 0.03), 0.02).label == "positive"
    assert ab.classify(res(-0.03, -0.01), 0.02).label == "negative"
    assert ab.classify(res(-0.01, 0.01), 0.02).label == "flat"
    assert ab.classify(res(-0.05, 0.05), 0.02).label == "inconclusive"


def test_balance_passes_under_randomization():
    hits = 0
    for _ in range(300):
        x = RNG.normal(size=(4000, 5))
        hits += not ab.covariate_balance(x[:2000], x[2000:], alpha=0.05).ok
    assert hits / 300 < 0.09  # family-wise rate near 5%


def test_balance_flags_shifted_covariate():
    x = RNG.normal(size=(20000, 3))
    x[10000:, 1] += 0.1
    res = ab.covariate_balance(x[:10000], x[10000:], names=["a", "b", "c"])
    assert res.imbalanced == ("b",)


def test_balance_from_smd_matches_arrays():
    x = RNG.normal(size=(6000, 2))
    a = ab.covariate_balance(x[:2000], x[2000:])
    b = ab.balance_from_smd(a.smd, 2000, 4000)
    assert a.z == pytest.approx(b.z)
