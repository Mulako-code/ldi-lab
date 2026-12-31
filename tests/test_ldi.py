"""LDI engine tests: hedge matching, accounting identities, waterfall behaviour, and real-data checks."""
from pathlib import Path

import numpy as np
import pytest

from ldilab.ldi import (LDIParams, Scheme, build_liabilities, gompertz_survival, initial_state,
                        min_buffer_bp, simulate_ldi, survived)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HAVE_DATA = (RAW / "nominal").exists() and any((RAW / "nominal").glob("*.xlsx"))

NT = np.arange(0.5, 40.5, 0.5)
RT = np.arange(5.0, 40.5, 0.5)


def flat_scheme(rn=0.04, rr=0.00):
    zn0, zr0 = np.full(len(NT), rn), np.full(len(RT), rr)
    liab = build_liabilities()
    return Scheme.calibrated(liab, NT, RT, zn0, zr0, 1e9), zn0, zr0


def path(zn0, zr0, shifts_bp):
    """Parallel-shift path: day t has curves shifted by shifts_bp[t] basis points."""
    s = np.asarray(shifts_bp, float)[:, None, None] * 1e-4
    return zn0[None, None, :] + s, zr0[None, None, :] + s


def test_gompertz_basic_properties():
    assert gompertz_survival(65, 0) == pytest.approx(1.0)
    t = np.arange(0, 50)
    s = gompertz_survival(65, t)
    assert np.all(np.diff(s) < 0) and s[-1] < 0.01
    assert gompertz_survival(65, 1) == pytest.approx(1 - 0.0118, abs=0.002)   # mu(65) ~ 1.2%


def test_liability_calibration_hits_target_value():
    sch, zn0, zr0 = flat_scheme()
    assert sch.liab_value(zn0[None], zr0[None])[0] == pytest.approx(1e9)


def test_hedge_matches_liability_dv01_by_bucket_and_in_total():
    sch, zn0, zr0 = flat_scheme(0.045, 0.005)
    h = sch.design_hedge(zn0, zr0, 1.0)
    dn, dr = sch.liab_key_dv01(zn0, zr0)
    # bucket DV01 of the hedge = F * DF * T * 1bp
    hn = h.face_nom * np.exp(-0.045 * h.keys_nom) * h.keys_nom * 1e-4
    hr = h.face_real * np.exp(-0.005 * h.keys_real) * h.keys_real * 1e-4
    np.testing.assert_allclose(hn, dn, rtol=1e-6)
    np.testing.assert_allclose(hr, dr, rtol=1e-6)
    liab_dv01 = -(sch.liab_value((zn0 + 1e-4)[None], (zr0 + 1e-4)[None])[0]
                  - sch.liab_value((zn0 - 1e-4)[None], (zr0 - 1e-4)[None])[0]) / 2
    assert sch.hedge_dv01(h, zn0[None], zr0[None])[0] == pytest.approx(liab_dv01, rel=1e-5)


def test_fully_hedged_funding_ratio_barely_moves_for_parallel_shocks():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 25])           # +25bp, buffer large -> no waterfall effects
    res = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=300))
    assert abs(res["FR"][1, 0] - res["FR"][0, 0]) < 0.002     # only convexity mismatch remains


def test_unhedged_scheme_funding_ratio_moves_with_liability_duration():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 25])
    res = simulate_ldi(sch, zn, zr, LDIParams(hedge_ratio=0.0, buffer_bp=0))
    assert res["FR"][1, 0] > res["FR"][0, 0]     # rates up -> liabilities fall -> FR rises
    assert res["FR"][1, 0] / res["FR"][0, 0] - 1 > 0.03


def test_no_shock_means_no_calls_and_constant_values():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, np.zeros(11))
    res = simulate_ldi(sch, zn, zr, LDIParams())
    assert res["call"].sum() == 0 and res["forced"].sum() == 0
    np.testing.assert_allclose(res["A"], np.broadcast_to(res["A"][0], res["A"].shape))
    np.testing.assert_allclose(res["FR"], 1.0)


def test_initial_assets_add_up():
    sch, zn0, zr0 = flat_scheme()
    st = initial_state(sch, zn0, zr0, LDIParams())
    assert st["g0"] + st["c0"] + st["nav0"] == pytest.approx(st["a0"])
    assert st["H0"] / st["nav0"] == pytest.approx(3.0)


def test_large_buffer_pays_calls_from_cash_without_forced_sales():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 40, 80, 120, 160])
    res = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=400))
    assert res["call"].sum() > 0
    assert res["forced"].sum() == 0
    assert res["paid_cash"].sum() == pytest.approx(res["call"].sum())
    assert survived(res)[0]


def test_no_buffer_forces_gilt_sales_and_cuts_hedge():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 40, 80, 120, 160])
    res = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=0, growth_settle_days=5))
    assert res["forced"].sum() > 0
    assert res["s"][-1, 0] < 1.0
    assert not survived(res)[0]


def test_growth_sales_cover_calls_when_liquid_but_not_when_delayed():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 150, 300])
    liquid = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=0, growth_settle_days=0))
    slow = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=0, growth_settle_days=5))
    assert liquid["forced"].sum() < slow["forced"].sum()


def test_asset_accounting_conserved_when_cash_pays_calls():
    """Cash paid into the fund must equal the fall in cash buffer; total assets change only by market P&L."""
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 50, 100])
    res = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=400))
    dC = res["C"][0] - res["C"][-1]
    assert dC == pytest.approx(res["paid_cash"].sum())
    # assets fall by (hedge MV loss); liabilities move opposite -> FR roughly constant
    hedge_loss = res["H"][0, 0] - res["H"][-1, 0]
    assert res["A"][0, 0] - res["A"][-1, 0] == pytest.approx(hedge_loss, rel=1e-9)


def test_price_impact_amplifies_stress():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 100, 200, 300, 300, 300, 300])
    base = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=60, growth_settle_days=5))
    fb = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=60, growth_settle_days=5, impact_bp_per_bn=40))
    assert fb["shift_bp"].max() > 0 and base["shift_bp"].max() == 0
    assert fb["forced"].sum() >= base["forced"].sum()


def test_min_buffer_is_monotone_threshold():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 40, 80, 120, 160])
    p = LDIParams()
    b = min_buffer_bp(sch, zn, zr, p, tol=0.5)
    assert np.isfinite(b)
    from dataclasses import replace
    assert survived(simulate_ldi(sch, zn, zr, replace(p, buffer_bp=b + 1)))[0]
    assert not survived(simulate_ldi(sch, zn, zr, replace(p, buffer_bp=max(b - 2, 0))))[0] or b < 2


@pytest.mark.skipif(not HAVE_DATA, reason="BoE data not downloaded (run scripts/fetch_data.py)")
def test_boe_data_reproduces_28_sept_2022_move():
    from ldilab.data import load_spot
    n = load_spot("nominal", "2022-09-26", "2022-09-29", RAW)
    d = (n.loc["2022-09-28", 30.0] - n.loc["2022-09-27", 30.0]) * 100   # bp
    assert d < -100   # BoE letter: >100bp fall in 30y gilt yields on 28 Sept 2022


@pytest.mark.skipif(not HAVE_DATA, reason="BoE data not downloaded (run scripts/fetch_data.py)")
def test_ns_fit_to_real_boe_curve_is_accurate():
    from ldilab import fit_svensson
    from ldilab.data import load_spot
    n = load_spot("nominal", "2022-09-20", "2022-09-20", RAW).iloc[0]
    fit = fit_svensson(n.index.values, n.values / 100)
    assert fit["rmse"] < 0.0005     # < 5bp RMSE across 0.5-40y


def test_zero_hedge_ratio_is_not_flagged_as_fund_failure():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 100, 200])
    res = simulate_ldi(sch, zn, zr, LDIParams(hedge_ratio=0.0, buffer_bp=0))
    assert survived(res)[0] and res["call"].sum() == 0


@pytest.mark.skipif(not HAVE_DATA, reason="BoE data not downloaded (run scripts/fetch_data.py)")
def test_joint_curve_history_has_near_full_coverage():
    """Guards against silently losing history to gaps: 2016-2024 has ~2,350 weekdays."""
    from ldilab.data import load_joint
    dates, nt, rt, zn, zr = load_joint("2016-01-01", "2024-12-31", RAW)
    assert len(dates) > 2200
    assert nt[0] == 1.0 and nt[-1] == 40.0 and rt[0] == 5.0
    assert np.isfinite(zn).all() and np.isfinite(zr).all()


# ---------------- haircut step-up ----------------
def test_haircut_stepup_off_by_default_and_multiplier_is_one():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 100, 200, 300])
    res = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=300))
    assert np.all(res["hc_mult"] == 1.0)


def test_haircut_stepup_does_nothing_on_a_flat_market():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, np.zeros(8))
    res = simulate_ldi(sch, zn, zr, LDIParams(haircut_vol_ref=0.009))
    assert np.all(res["hc_mult"] == 1.0) and res["call"].sum() == 0


def test_haircut_stepup_raises_multiplier_and_calls_after_a_volatility_jump():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 60, 120])          # two sharp days
    off = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=300))
    on = simulate_ldi(sch, zn, zr, LDIParams(buffer_bp=300, haircut_vol_ref=0.009))
    assert on["hc_mult"].max() > 1.0 and on["hc_mult"].max() <= 2.0
    assert on["call"].sum() > off["call"].sum()    # same price moves, more cash demanded


def test_haircut_stepup_can_force_a_failure_the_fixed_haircut_survives():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 40, 80, 120, 160])
    base = LDIParams(buffer_bp=60, growth_settle_days=5)   # between the 22bp and 125bp thresholds
    assert survived(simulate_ldi(sch, zn, zr, base))[0]
    from dataclasses import replace
    assert not survived(simulate_ldi(sch, zn, zr, replace(base, haircut_vol_ref=0.009)))[0]


def test_required_buffer_is_never_lower_with_haircut_stepup():
    sch, zn0, zr0 = flat_scheme()
    zn, zr = path(zn0, zr0, [0, 40, 80, 120, 160])
    from dataclasses import replace
    p = LDIParams(growth_settle_days=5)
    assert min_buffer_bp(sch, zn, zr, replace(p, haircut_vol_ref=0.009)) >= min_buffer_bp(sch, zn, zr, p) - 1.0
