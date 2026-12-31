"""Four explanatory charts that sit alongside the six in run_analysis.py.

Usage:  python scripts/fetch_data.py && python scripts/make_visuals.py
Outputs go to outputs/ (fig7-fig10). Deterministic: no random numbers are used.

  fig7  the gilt curves on 20, 27 and 28 Sep 2022 (what the shock did to the curve)
  fig8  day-0 balance sheet: where the scheme's GBP 1bn of assets sits, and how the hedge is financed
  fig9  who pays the margin calls each day (cash buffer, growth-asset sales, forced gilt sales)
  fig10 the liability cash flows the hedge is built to match
"""
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ldilab.data import load_joint
from ldilab.ldi import LDIParams, Scheme, build_liabilities, initial_state, simulate_ldi

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---- chart style: identical to run_analysis.py so the figures read as one set ----
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def datefmt(ax):
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


# ---------------------------------------------------------------- inputs (same as run_analysis.py)
dates, nt, rt, zn, zr = load_joint("2022-08-31", "2022-10-31", RAW)
ZN, ZR = zn[:, None, :], zr[:, None, :]
sch = Scheme.calibrated(build_liabilities(), nt, rt, zn[0], zr[0], 1e9)
BASE = LDIParams(hedge_ratio=1.0, lev_target=4.0, lev_trigger=20 / 3, lev_release=8 / 3,
                 buffer_bp=50.0, growth_haircut=0.02, growth_settle_days=5)
row = {pd.Timestamp(d): i for i, d in enumerate(dates)}

# ---------------------------------------------------------------- Fig 7: the curves before and after the shock
snap = [("20 Sep", "2022-09-20", BLUE), ("27 Sep", "2022-09-27", ORANGE), ("28 Sep", "2022-09-28", AQUA)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, tenors, z, ttl in ((axes[0], nt, zn, "Nominal gilts (fixed payments)"),
                           (axes[1], rt, zr, "Index-linked gilts (inflation-linked payments)")):
    for lab, d, c in snap:
        ax.plot(tenors, z[row[pd.Timestamp(d)]] * 100, color=c, lw=2)
        y_end = z[row[pd.Timestamp(d)]][-1] * 100
        ax.text(tenors[-1], y_end, f" {lab}", color=c, va="center", fontweight="bold", fontsize=9)
    ax.set_title(ttl)
    ax.set_xlabel("Maturity (years)")
    ax.set_xlim(tenors[0], tenors[-1] + 5)
axes[0].set_ylabel("Spot rate (%)")
fig.suptitle("The whole curve jumped about 120bp by 27 Sep; the BoE intervention then pulled back mostly the long end",
             y=1.03, fontsize=11, fontweight="bold")
save(fig, "fig7_curve_shock.png")

# ---------------------------------------------------------------- Fig 8: day-0 balance sheet
st = initial_state(sch, zn[0], zr[0], BASE)
m = {k: float(v) / 1e6 for k, v in st.items() if k != "hedge"}
repo = m["H0"] - m["nav0"]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
bars = [("Scheme assets", [("Fund equity", m["nav0"], BLUE), ("Cash buffer", m["c0"], VIOLET),
                           ("Growth assets", m["g0"], AQUA)]),
        ("LDI fund (the hedge)", [("Equity", m["nav0"], BLUE), ("Repo debt", repo, ORANGE)]),
        ("Liabilities", [("Pension promises", m["L0"], MUTED)])]
for x, (name, parts) in enumerate(bars):
    bottom = 0.0
    for lab, v, c in parts:
        ax.bar(x, v, 0.55, bottom=bottom, color=c, edgecolor="white", linewidth=2)
        if v > 100:
            ax.text(x, bottom + v / 2, f"{lab}\n{v:,.0f}", ha="center", va="center", color="white",
                    fontweight="bold", fontsize=9)
        else:   # too thin for an inside label: write it beside the bar in the segment's colour
            ax.text(x + 0.3, bottom + v / 2, f"{lab}\n{v:,.0f}", ha="left", va="center", color=c,
                    fontweight="bold", fontsize=9)
        bottom += v
    ax.text(x, bottom + 15, f"{bottom:,.0f}", ha="center", va="bottom", color=INK, fontweight="bold")
ax.set_xticks(range(3), [b[0] for b in bars])
ax.set_ylabel("GBP m")
ax.set_ylim(0, 1150)
ax.grid(axis="x", visible=False)
ax.set_title(f"Day 0 at 4x leverage: GBP {m['nav0']:,.0f}m of equity controls a GBP {m['H0']:,.0f}m gilt hedge")
save(fig, "fig8_balance_sheet.png")

# ---------------------------------------------------------------- Fig 9: how each margin call is met
# Waterfall in simulate_ldi: the call is paid from the cash buffer first; the rest is raised by selling
# growth assets, but with a 5-day settlement that cash arrives too late; if leverage is still above the
# trigger the fund force-sells gilts (X) back to target leverage.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
lo, hi = pd.Timestamp("2022-09-19"), pd.Timestamp("2022-10-14")
for ax, b in zip(axes, (50, 100)):
    r = simulate_ldi(sch, ZN, ZR, replace(BASE, buffer_bp=b))
    call, cash, grow, forced = (r[k][:, 0] / 1e6 for k in ("call", "paid_cash", "paid_growth", "forced"))
    late = np.maximum(call - cash - grow, 0.0)        # growth assets ordered, cash arrives after the settlement delay
    ax.bar(dates, cash, 0.7, color=VIOLET, edgecolor="white", linewidth=0.8, label="Met from cash buffer")
    ax.bar(dates, late, 0.7, bottom=cash, color=AQUA, edgecolor="white", linewidth=0.8,
           label="Growth assets sold (cash arrives 5 days later)")
    for i in np.flatnonzero(call > 0):
        ax.text(dates[i], call[i] + 6, f"{call[i]:,.0f}", ha="center", va="bottom", color=INK, fontsize=9, fontweight="bold")
    for i in np.flatnonzero(forced > 1e-6):
        ax.annotate(f"Leverage still too high:\nGBP {forced[i]:,.0f}m of gilts force-sold", (dates[i], call[i] + 30),
                    xytext=(dates[i] + pd.Timedelta(days=2.5), call[i] + 70), color=ORANGE, fontweight="bold",
                    fontsize=9, arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))
    c0 = initial_state(sch, zn[0], zr[0], replace(BASE, buffer_bp=b))["c0"] / 1e6
    ax.set_title(f"{b}bp buffer (GBP {c0:,.0f}m of cash)")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[19, 26, 3, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
axes[0].set_ylim(0, 260)
axes[0].set_ylabel("Cash called by lenders (GBP m per day)")
axes[1].legend(loc="upper right")
fig.suptitle("How each margin call is met: when the cash buffer is too small, the fund has to sell the hedge itself",
             y=1.03, fontsize=11, fontweight="bold")
save(fig, "fig9_who_pays_the_calls.png")

# ---------------------------------------------------------------- Fig 10: what the hedge is matching
L = sch.liab
pv_nom = np.exp(-(zn[0] @ sch.Wn.T) * L.times) * L.nominal
pv_real = np.exp(-(zr[0] @ sch.Wr.T) * L.times) * L.real
real_share = pv_real.sum() / (pv_nom + pv_real).sum()
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.bar(L.times, L.nominal / 1e6, 0.8, color=BLUE, edgecolor="white", linewidth=0.6, label="Fixed (nominal) payments")
ax.bar(L.times, L.real / 1e6, 0.8, bottom=L.nominal / 1e6, color=ORANGE, edgecolor="white", linewidth=0.6,
       label="Inflation-linked payments (today's money)")
ax.set_xlabel("Years from today")
ax.set_ylabel("Pension payments (GBP m per year)")
ax.set_title(f"What the scheme must pay: 50 years of payments, {real_share:.0%} of the value inflation-linked")
ax.annotate("Youngest cohort\nretires (year 15)", (15, 41), xytext=(22, 40), color=MUTED, fontsize=9,
            arrowprops=dict(arrowstyle="->", color=MUTED))
ax.legend(loc="center right")
save(fig, "fig10_liability_cashflows.png")

print("wrote fig7-fig10 to", OUT)
