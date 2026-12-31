"""Portfolio app: replay the September 2022 gilt shock through a stylised pension LDI fund.

Run locally:   streamlit run app/streamlit_app.py
The Bank of England data is downloaded on first start (it is not stored in the repo).
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))          # works on Streamlit Cloud without `pip install -e .`

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ldilab.data import fetch_boe, load_joint
from ldilab.theme import CORAL, GRID, MUTED, SIZE_WIDE, apply_theme
from ldilab.ldi import (LDIParams, Scheme, build_liabilities, initial_state, min_buffer_bp, simulate_ldi,
                        survived)

GITHUB_URL = "https://github.com/Mulako-code/ldi-lab"          # paste your repository link here, e.g. "https://github.com/<you>/ldi-lab"
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
RES = json.loads((OUT / "results.json").read_text())

apply_theme()

st.set_page_config(page_title="Pension LDI collateral-stress lab", layout="wide")
st.markdown("""<style>
.lab-h {font-size: 1.2rem; font-weight: 700; color: #eb6263; letter-spacing: .01em;
        border-left: 4px solid #eb6263; padding-left: .65rem; margin: 1.6rem 0 .5rem 0;}
</style>""", unsafe_allow_html=True)


def heading(text):
    st.markdown(f'<div class="lab-h">{text}</div>', unsafe_allow_html=True)



@st.cache_resource(show_spinner="First start: downloading Bank of England gilt curves (about a minute)...")
def load_scheme():
    if not (RAW / "nominal").exists() or not (RAW / "real").exists():
        fetch_boe(RAW, kinds=("nominal", "real"))
    dates, nt, rt, zn, zr = load_joint("2022-08-31", "2022-10-31", RAW)
    sch = Scheme.calibrated(build_liabilities(), nt, rt, zn[0], zr[0], 1e9)
    return sch, dates, zn[:, None, :], zr[:, None, :]


st.title("Could a pension fund's hedge survive September 2022?")
st.caption("A stylised pension scheme with a leveraged gilt hedge, run through the Bank of England's actual "
           "gilt curves. Illustrative model, not calibrated to any real scheme or fund.")

tab_over, tab_try, tab_method = st.tabs(["Overview", "Try the simulator", "Method and limits"])

# ------------------------------------------------------------------ Overview
with tab_over:
    r50, r100 = RES["replay"]["50"], RES["replay"]["100"]
    grid = RES["min_buffer_grid_bp"]
    heading("The question")
    st.markdown(
        "A pension scheme hedges its interest-rate risk with leveraged gilt positions. The hedge keeps the funding "
        "ratio steady, but lenders ask for cash when yields rise. How much cash must the fund hold to keep the "
        "hedge alive? In late September 2022 many funds ran out, sold gilts into a falling market, and pushed "
        "yields up further.")
    heading("What this project does")
    st.markdown(
        "It replays the Bank of England's daily gilt curves through a scheme with £1bn of liabilities, a hedge "
        "matched bucket by bucket, and a repo-funded fund with a daily collateral-call waterfall (cash buffer, "
        "then growth-asset sales, then forced gilt sales).")
    heading("Key results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Buffer needed at 4x leverage", f"{grid['lev4x']['settle5d']:.0f} bp",
              help="Smallest cash buffer, in bp of yield rise, that avoids forced gilt sales in the replay "
                   "when growth assets take 5 days to sell.")
    c2.metric("With a 50bp buffer: forced gilt sales", f"£{r50['forced_gilt_sales_gbp_m']:.0f}m")
    c3.metric("... hedge left in place", f"{r50['min_hedge_remaining']:.0%}")
    c4.metric("With a 100bp buffer: forced sales", f"£{r100['forced_gilt_sales_gbp_m']:.0f}m")
    st.image(str(OUT / "fig3_replay_buffers.png"), caption="Same scheme, same gilt moves: only the cash buffer differs.")
    with st.expander("More charts"):
        for f, cap in (("fig7_curve_shock.png", "The curves before and after the shock"),
                       ("fig9_who_pays_the_calls.png", "How each margin call is met"),
                       ("fig4_min_buffer_heatmap.png", "Buffer needed by leverage and asset-sale speed"),
                       ("fig5_mc_buffer_sweep.png", "Model risk: calm-period versus full-sample calibration")):
            st.image(str(OUT / f), caption=cap)

# ------------------------------------------------------------------ Simulator
with tab_try:
    heading("Try it yourself")
    st.markdown("Change the fund's settings and replay 31 Aug to 31 Oct 2022 on real Bank of England curves.")
    a, b, c, d = st.columns(4)
    lev = a.slider("Fund leverage (hedge / equity)", 2.0, 6.0, 4.0, 0.5)
    buf = b.slider("Cash buffer (bp of yield rise)", 0, 200, 50, 5)
    settle = c.selectbox("Days to sell growth assets", [0, 2, 5, 10], index=2)
    stepup = d.checkbox("Lender raises haircut when volatile", value=False,
                        help="Required cushion scales with recent hedge volatility, capped at 2x.")
    sch, dates, ZN, ZR = load_scheme()
    p = LDIParams(hedge_ratio=1.0, lev_target=lev, lev_trigger=lev * 5 / 3, lev_release=lev * 2 / 3,
                  buffer_bp=float(buf), growth_haircut=0.02, growth_settle_days=int(settle))
    if stepup:
        p = replace(p, haircut_vol_ref=RES["haircut_stepup"]["vol_ref_daily_pct"] / 100)
    r = simulate_ldi(sch, ZN, ZR, p)
    ok = bool(survived(r)[0])
    forced = float(r["forced"].sum() / 1e6)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Result", "Survived" if ok else "Forced gilt sales")
    m2.metric("Forced gilt sales", f"£{forced:,.0f}m")
    m3.metric("Hedge left in place (min)", f"{r['s'].min():.0%}")
    m4.metric("Funding ratio (min)", f"{r['FR'].min():.1%}")
    fig, axes = plt.subplots(1, 3, figsize=SIZE_WIDE)
    for ax, key, scale, ttl in ((axes[0], "C", 1e-6, "Cash buffer left (£m)"),
                                (axes[1], "s", 100, "Hedge in place (% of target)"),
                                (axes[2], "FR", 100, "Funding ratio (%)")):
        y = r[key][:, 0] * scale
        ax.plot(dates, y, color=CORAL, lw=2)
        ax.fill_between(dates, y, ax.get_ylim()[0] if key != "C" else 0, color=CORAL, alpha=0.14, lw=0)
        ax.axvline(pd.Timestamp("2022-09-28"), color=MUTED, lw=1, ls="--")
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_title(ttl)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Dashed line: 28 Sept 2022, the day the Bank of England announced its gilt purchases.")
    if st.button("Find the smallest buffer that survives with these settings"):
        with st.spinner("Searching..."):
            need = min_buffer_bp(sch, ZN, ZR, p, tol=1.0)
        if not np.isfinite(need):
            st.success("No buffer is enough with these settings.")
        else:
            cash = initial_state(sch, ZN[0, 0], ZR[0, 0], replace(p, buffer_bp=float(need)))["c0"] / 1e6
            st.success(f"About {need:.0f} bp of yield rise, which is £{cash:,.0f}m of cash for the £1bn scheme.")

# ------------------------------------------------------------------ Method and limits
with tab_method:
    heading("Assumptions and limits")
    st.markdown((ROOT / "docs" / "assumptions.md").read_text())
    st.markdown("---")
    st.markdown("Data: Bank of England fitted gilt curves (nominal and real), downloaded on start-up and not "
                "redistributed here.")
    if GITHUB_URL:
        st.markdown(f"Code, tests and notebook: [{GITHUB_URL}]({GITHUB_URL})")
    st.caption("Built by Mulako Mufalo, MSc Investment Management and Financial Analysis, Lancaster University.")
