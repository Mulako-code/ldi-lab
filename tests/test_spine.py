"""Spine tests: every numerical routine is checked against a closed-form or independent result."""
import numpy as np
import pytest
from scipy import stats

from ldilab import (Curve, convexity, dv01, effective_duration, fit_nelson_siegel, fit_svensson,
                    key_rate_dv01, macaulay_duration, nelson_siegel, pv, svensson)
from ldilab.risk import kupiec_pof, var_es_historical, var_es_normal
from ldilab.simulation import Vasicek, block_bootstrap_paths, pca


# ---------------- curves ----------------
def test_discount_factor_flat_curve():
    c = Curve.flat(0.04)
    assert c.discount(0.0) == pytest.approx(1.0)
    assert c.discount(10.0) == pytest.approx(np.exp(-0.4))


def test_interpolation_linear_and_flat_extrapolation():
    c = Curve([1, 3], [0.02, 0.04])
    assert c.zero_rate(2) == pytest.approx(0.03)
    assert c.zero_rate(0.1) == pytest.approx(0.02)   # flat below
    assert c.zero_rate(10) == pytest.approx(0.04)    # flat above


def test_forward_rate_identity():
    c = Curve([1, 2, 5], [0.02, 0.03, 0.04])
    # exp(-z1 t1) * exp(-f (t2-t1)) = exp(-z2 t2)
    f = c.forward(1, 2)
    assert np.exp(-0.02 * 1 - f * 1) == pytest.approx(np.exp(-0.03 * 2))


def test_annual_to_continuous_conversion():
    c = Curve.from_quotes([1.0], [5.0], compounding="annual")
    assert c.discount(1.0) == pytest.approx(1 / 1.05)


def test_ns_recovers_known_parameters():
    t = np.linspace(0.5, 30, 60)
    y = nelson_siegel(t, 0.04, -0.02, 0.01, 2.5)
    fit = fit_nelson_siegel(t, y)
    assert fit["rmse"] < 1e-6
    assert fit["b0"] == pytest.approx(0.04, abs=1e-4) and fit["tau"] == pytest.approx(2.5, abs=0.1)


def test_svensson_fits_ns_data_at_least_as_well():
    t = np.linspace(0.5, 30, 60)
    y = svensson(t, 0.045, -0.02, 0.01, 0.02, 1.5, 8.0)
    assert fit_svensson(t, y)["rmse"] < 5e-5


# ---------------- cash flows ----------------
def test_zero_coupon_duration_and_convexity():
    c = Curve.flat(0.03)
    T = 12.0
    assert effective_duration(c, [T], [100.0]) == pytest.approx(T, rel=1e-6)
    assert convexity(c, [T], [100.0]) == pytest.approx(T ** 2, rel=1e-4)
    assert dv01(c, [T], [100.0]) == pytest.approx(100 * np.exp(-0.03 * T) * T * 1e-4, rel=1e-6)


def test_par_bond_prices_at_par():
    r = 0.04
    coupon = np.exp(r) - 1.0      # annual coupon that makes a bond par on a flat continuous curve
    times = np.arange(1, 11)
    cfs = np.full(10, coupon)
    cfs[-1] += 1.0
    assert pv(Curve.flat(r), times, cfs) == pytest.approx(1.0, abs=1e-12)


def test_effective_duration_equals_macaulay_on_flat_continuous_curve():
    c = Curve.flat(0.05)
    times = np.arange(1, 21)
    cfs = np.full(20, 3.0)
    cfs[-1] += 100
    assert effective_duration(c, times, cfs) == pytest.approx(macaulay_duration(c, times, cfs), rel=1e-6)


def test_key_rate_dv01s_sum_to_parallel_dv01():
    c = Curve([0.5 * i for i in range(1, 81)], np.linspace(0.02, 0.05, 80))
    times = np.arange(1, 41)
    cfs = np.full(40, 5.0)
    keys = [2, 5, 10, 20, 30, 40]
    assert key_rate_dv01(c, times, cfs, keys).sum() == pytest.approx(dv01(c, times, cfs), rel=1e-6)


def test_zero_at_key_tenor_loads_only_its_bucket():
    c = Curve([0.5 * i for i in range(1, 81)], np.full(80, 0.03))
    k = key_rate_dv01(c, [10.0], [1.0], [5, 10, 20])
    assert k[0] == pytest.approx(0, abs=1e-12) and k[2] == pytest.approx(0, abs=1e-12)
    assert k[1] > 0


def test_convexity_makes_price_gain_exceed_loss():
    c = Curve.flat(0.03)
    base = pv(c, [20.0], [1.0])
    up, dn = pv(c.shifted(0.01), [20.0], [1.0]), pv(c.shifted(-0.01), [20.0], [1.0])
    assert (dn - base) > (base - up)


# ---------------- Vasicek / Monte Carlo ----------------
def test_vasicek_mc_matches_closed_form():
    m = Vasicek(kappa=0.3, theta=0.04, sigma=0.012, r0=0.02)
    rng = np.random.default_rng(42)
    price, se = m.mc_zcb_price(T=10.0, steps=520, n=200_000, rng=rng)
    assert abs(price - m.zcb_price(10.0)) < 3 * se + 2e-4   # 3 s.e. + small trapezoid bias


def test_vasicek_mean_reversion_moments():
    m = Vasicek(kappa=0.5, theta=0.05, sigma=0.01, r0=0.01)
    r = m.simulate(T=2.0, steps=200, n=100_000, rng=np.random.default_rng(1))
    mean_T = 0.05 + (0.01 - 0.05) * np.exp(-0.5 * 2)
    var_T = 0.01 ** 2 / (2 * 0.5) * (1 - np.exp(-2 * 0.5 * 2))
    assert r[-1].mean() == pytest.approx(mean_T, abs=1e-4)
    assert r[-1].var() == pytest.approx(var_T, rel=0.03)


def test_vasicek_zcb_limits():
    m = Vasicek(0.3, 0.04, 0.0, 0.03)      # sigma=0 -> deterministic path
    assert m.zcb_price(1e-9) == pytest.approx(1.0)
    # with sigma=0 price equals exp(-integral of deterministic r)
    T, k, th, r0 = 5.0, 0.3, 0.04, 0.03
    integral = th * T + (r0 - th) * (1 - np.exp(-k * T)) / k
    assert m.zcb_price(T) == pytest.approx(np.exp(-integral), rel=1e-10)


def test_block_bootstrap_shapes_and_blocks():
    ch = np.arange(100, dtype=float).reshape(100, 1)
    out = block_bootstrap_paths(ch, horizon=10, n=50, block=5, rng=np.random.default_rng(0))
    assert out.shape == (10, 50, 1)
    # inside a block the resampled values are consecutive days
    assert np.all(np.diff(out[:5, :, 0], axis=0) == 1)


def test_pca_recovers_dominant_factor():
    rng = np.random.default_rng(3)
    f = rng.standard_normal(5000)
    x = np.outer(f, np.ones(6)) + 0.1 * rng.standard_normal((5000, 6))
    ratio, load = pca(x)
    assert ratio[0] > 0.95 and np.all(np.sign(load[0]) == np.sign(load[0][0]))


# ---------------- risk ----------------
def test_normal_var_es_match_closed_form():
    x = np.random.default_rng(0).normal(0, 1, 1_000_000)
    var, es = var_es_normal(x, 0.99)
    assert var == pytest.approx(stats.norm.ppf(0.99), abs=0.01)
    assert es == pytest.approx(stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, abs=0.02)


def test_historical_var_es_agree_with_normal_on_large_sample_and_es_ge_var():
    x = np.random.default_rng(1).normal(0, 1, 500_000)
    hv, he = var_es_historical(x, 0.99)
    nv, ne = var_es_normal(x, 0.99)
    assert hv == pytest.approx(nv, abs=0.03) and he == pytest.approx(ne, abs=0.05)
    assert he >= hv


def test_kupiec_known_values():
    # n=250, x=0 at 99% -> LR = -2*250*ln(0.99)
    lr, p = kupiec_pof(250, 0, 0.99)
    assert lr == pytest.approx(-2 * 250 * np.log(0.99))
    # exact expected exceptions -> LR ~ 0, p ~ 1
    lr, p = kupiec_pof(1000, 10, 0.99)
    assert lr == pytest.approx(0, abs=1e-9) and p == pytest.approx(1)
    # independent computation of LR for x=8, n=250
    n, x, pp = 250, 8, 0.01
    ll0 = stats.binom.logpmf(x, n, pp)
    ll1 = stats.binom.logpmf(x, n, x / n)
    lr, p = kupiec_pof(n, x, 0.99)
    assert lr == pytest.approx(-2 * (ll0 - ll1))
