"""Reproduce every number and chart in the README.

Usage:  python scripts/fetch_data.py && python scripts/run_analysis.py
Outputs go to outputs/ (PNG charts, CSV tables, results.json). Seeds are fixed.
"""
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ldilab.data import load_joint
from ldilab.ldi import (LDIParams, Scheme, build_liabilities, initial_state, make_paths,
                        min_buffer_bp, simulate_ldi, survived)
from ldilab.risk import var_es_historical
from ldilab.simulation import pca
from ldilab.theme import (AQUA, BLUE, GRID, INK, MUTED, ORANGE, SEQ, SIZE_ONE, SIZE_WIDE, SURFACE, VIOLET,
                          apply_theme, headline, title)

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---- chart style: shared dark theme (see src/ldilab/theme.py) ----
apply_theme()


def datefmt(ax):
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- inputs
BASE_DATE = "2022-08-31"
dates, nt, rt, zn, zr = load_joint(BASE_DATE, "2022-10-31", RAW)
ZN, ZR = zn[:, None, :], zr[:, None, :]
sch = Scheme.calibrated(build_liabilities(), nt, rt, zn[0], zr[0], 1e9)

# Illustrative base case (NOT calibrated to a real scheme or fund)
BASE = LDIParams(hedge_ratio=1.0, lev_target=4.0, lev_trigger=20 / 3, lev_release=8 / 3,
                 buffer_bp=50.0, growth_haircut=0.02, growth_settle_days=5)
res = {"base_params": BASE.__dict__.copy(), "base_date": BASE_DATE, "n_replay_days": len(dates) - 1}

st = initial_state(sch, zn[0], zr[0], BASE)
dn, dr = sch.liab_key_dv01(zn[0], zr[0])
res["scheme"] = {"liabilities_gbp_m": st["L0"] / 1e6, "dv01_gbp_m_per_bp": float((dn.sum() + dr.sum()) / 1e6),
                 "hedge_mv_gbp_m": st["H0"] / 1e6, "fund_nav_gbp_m": st["nav0"] / 1e6}

# ---------------------------------------------------------------- Fig 1: yields in the replay window
i30, i20 = list(nt).index(30.0), list(rt).index(20.0)
moves = pd.DataFrame({"30y nominal": (zn[:, i30] - zn[0, i30]) * 1e4,
                      "20y real": (zr[:, i20] - zr[0, i20]) * 1e4}, index=dates)
res["yield_moves_bp"] = {
    "n30_peak": float(moves["30y nominal"].max()), "r20_peak": float(moves["20y real"].max()),
    "n30_28sep_fall": float((zn[list(dates).index(pd.Timestamp("2022-09-28")), i30]
                             - zn[list(dates).index(pd.Timestamp("2022-09-27")), i30]) * 1e4)}
fig, ax = plt.subplots(figsize=SIZE_ONE)
ax.plot(moves.index, moves["30y nominal"], color=BLUE, lw=2)
ax.plot(moves.index, moves["20y real"], color=ORANGE, lw=2)
ax.axvline(pd.Timestamp("2022-09-28"), color=MUTED, lw=1, ls="--")
ax.text(pd.Timestamp("2022-09-28"), moves.values.max() * 1.02, " BoE intervention\n 28 Sep", color=MUTED, va="top", fontsize=9)
ax.text(moves.index[-1], moves["30y nominal"].iloc[-1] - 12, "30y nominal", color=BLUE, ha="right", va="top", fontweight="bold")
ax.text(moves.index[-1], moves["20y real"].iloc[-1] + 6, "20y real", color=ORANGE, ha="right", va="bottom", fontweight="bold")
ax.set_ylabel("Change in spot yield since 31 Aug 2022 (bp)")
title(ax, "The yield move the scheme has to survive (BoE fitted gilt curves)")
datefmt(ax)
save(fig, "fig1_yield_moves_2022.png")

# ---------------------------------------------------------------- Fig 2: hedge matches liabilities by bucket
h = sch.design_hedge(zn[0], zr[0], 1.0)
hn = h.face_nom * np.exp(-zn[0][sch.idx_n] * h.keys_nom) * h.keys_nom * 1e-4
hr_ = h.face_real * np.exp(-zr[0][sch.idx_r] * h.keys_real) * h.keys_real * 1e-4
fig, axes = plt.subplots(1, 2, figsize=SIZE_WIDE, sharey=False)
for ax, keys, L, H, ttl in ((axes[0], h.keys_nom, dn, hn, "Fixed (nominal) liabilities"),
                            (axes[1], h.keys_real, dr, hr_, "Inflation-linked liabilities")):
    x = np.arange(len(keys))
    ax.bar(x - 0.2, L / 1e3, 0.38, color=BLUE, label="Liabilities")
    ax.bar(x + 0.2, H / 1e3, 0.38, color=ORANGE, label="Hedge (100%)")
    ax.set_xticks(x, [f"{k:g}y" for k in keys])
    ax.set_title(ttl)
axes[0].set_ylabel("Key-rate DV01 (GBP thousand per bp)")
axes[0].legend(loc="upper left")
headline(fig, "Hedge is built bucket-by-bucket to match the liabilities' interest-rate exposure", y=1.02, fontsize=11, fontweight="bold")
save(fig, "fig2_key_rate_matching.png")

# ---------------------------------------------------------------- Replay: buffer comparison
scen = {}
for b in (50, 100, 150):
    r = simulate_ldi(sch, ZN, ZR, replace(BASE, buffer_bp=b))
    scen[b] = r
    pd.DataFrame({k: r[k][:, 0] for k in ["L", "A", "FR", "H", "NAV", "lev", "C", "G", "call",
                                           "paid_cash", "paid_growth", "forced", "s"]},
                 index=dates).to_csv(OUT / f"replay_buffer_{b}bp.csv")
res["replay"] = {str(b): {"survived": bool(survived(r)[0]), "total_calls_gbp_m": float(r["call"].sum() / 1e6),
                          "forced_gilt_sales_gbp_m": float(r["forced"].sum() / 1e6),
                          "min_hedge_remaining": float(r["s"].min()), "min_funding_ratio": float(r["FR"].min()),
                          "max_funding_ratio": float(r["FR"].max())} for b, r in scen.items()}
cols = {50: ORANGE, 100: AQUA, 150: BLUE}
fig, axes = plt.subplots(1, 3, figsize=SIZE_WIDE)
for b in (150, 100, 50):                      # draw 150bp first so the 100bp line stays visible on top of it
    r = scen[b]
    thin = b == 100
    axes[0].plot(dates, r["C"][:, 0] / 1e6, color=cols[b], lw=2)
    axes[1].plot(dates, r["s"][:, 0] * 100, color=cols[b], lw=2)
    lab = f"{b}bp buffer" + (" (same as 150bp)" if thin else "")
    axes[2].plot(dates, r["FR"][:, 0] * 100, color=cols[b], lw=1.6 if thin else 3.2 if b == 150 else 2, label=lab)
    axes[0].annotate(f"{b}bp", (dates[-1], r["C"][-1, 0] / 1e6), xytext=(6, 0), textcoords="offset points",
                     color=cols[b], va="center", fontweight="bold", fontsize=9, annotation_clip=False,
                     bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))   # surface box hides the gridline behind the label
axes[0].set_title("Cash buffer left (GBP m)")
axes[1].set_title("Hedge still in place (% of target)")
axes[2].set_title("Funding ratio (%)")
fig.subplots_adjust(wspace=0.34)
h, l = axes[2].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
for ax in axes:
    ax.axvline(pd.Timestamp("2022-09-28"), color=MUTED, lw=1, ls="--")
    datefmt(ax)
headline(fig, "Same scheme, same gilt moves: only the cash buffer differs (4x leverage, 5-day asset sale)",
             y=1.03, fontsize=11, fontweight="bold")
save(fig, "fig3_replay_buffers.png")

# ---------------------------------------------------------------- Heat map: minimum buffer
levs, settles = [2, 3, 4, 5, 6], [0, 2, 5, 10]
grid = np.zeros((len(levs), len(settles)))
for i, lev in enumerate(levs):
    for j, d in enumerate(settles):
        p = replace(BASE, lev_target=lev, lev_trigger=lev * 5 / 3, lev_release=lev * 2 / 3, growth_settle_days=d)
        grid[i, j] = min_buffer_bp(sch, ZN, ZR, p, tol=1.0)
pd.DataFrame(grid, index=[f"{l}x" for l in levs], columns=[f"{d}d" for d in settles]).to_csv(OUT / "min_buffer_grid.csv")
res["min_buffer_grid_bp"] = {f"lev{l}x": {f"settle{d}d": float(grid[i, j]) for j, d in enumerate(settles)}
                             for i, l in enumerate(levs)}
fig, ax = plt.subplots(figsize=SIZE_ONE)
ax.grid(False)
im = ax.imshow(grid, cmap=SEQ, vmin=0, vmax=max(grid.max(), 1) * 1.15, aspect="auto")
ax.set_xticks(range(len(settles)), [f"{d} days" for d in settles])
ax.set_yticks(range(len(levs)), [f"{l}x" for l in levs])
for i in range(len(levs)):
    for j in range(len(settles)):
        ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                color=SURFACE if grid[i, j] > grid.max() * 0.55 else INK, fontweight="bold")
ax.set_xlabel("Days to turn growth assets into cash")
ax.set_ylabel("Fund leverage (hedge MV / NAV)")
title(ax, "Cash buffer needed to avoid forced gilt sales\nin the Sept-Oct 2022 replay (bp of yield rise)")
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "fig4_min_buffer_heatmap.png")

# ---------------------------------------------------------------- Monte Carlo
d_all, nt_all, rt_all, zn_all, zr_all = load_joint("2016-01-01", "2024-12-31", RAW)
X = np.hstack([zn_all, zr_all])
dX = np.diff(X, axis=0)
dd = d_all[1:]
calm, full = dX[dd < pd.Timestamp("2022-01-01")], dX
ratio, _ = pca(dX[:, :len(nt_all)], 3)
res["pca_nominal_explained_var"] = [float(v) for v in ratio]
res["history"] = {"days_calm": int(len(calm)), "days_full": int(len(full)),
                  "daily_vol_30y_bp_calm": float(calm[:, list(nt_all).index(30.0)].std() * 1e4),
                  "daily_vol_30y_bp_full": float(full[:, list(nt_all).index(30.0)].std() * 1e4)}
N, H_DAYS, BLOCK = 10_000, 10, 5
buffers = [0, 25, 50, 75, 100, 150, 200, 300]
mc = {}
for name, ch in (("calm", calm), ("full", full)):
    zN, zR = make_paths(zn[0], zr[0], ch, H_DAYS, N, BLOCK, np.random.default_rng(2026))
    sweep = []
    for b in buffers:
        r = simulate_ldi(sch, zN, zR, replace(BASE, buffer_bp=b))
        sweep.append(float(np.mean(~survived(r))))
    mc[name] = sweep
    # hedge-ratio trade-off at 50bp buffer
    tab = []
    for hr in (0.0, 0.5, 1.0):
        r = simulate_ldi(sch, zN, zR, replace(BASE, hedge_ratio=hr))
        dfr = r["FR"][-1] - r["FR"][0]
        v, e = var_es_historical(dfr, 0.99)
        tab.append({"hedge_ratio": hr, "FR_10d_VaR99_pp": v * 100, "FR_10d_ES99_pp": e * 100,
                    "P_any_call_pct": float(np.mean(r["call"].sum(axis=0) > 0) * 100),
                    "P_forced_sale_pct": float(np.mean(~survived(r)) * 100)})
    mc[name + "_hedge_table"] = tab
res["monte_carlo"] = {"n_paths": N, "horizon_days": H_DAYS, "block": BLOCK, "buffers_bp": buffers,
                      "p_forced_calm": mc["calm"], "p_forced_full": mc["full"],
                      "hedge_table_calm": mc["calm_hedge_table"], "hedge_table_full": mc["full_hedge_table"]}
pd.DataFrame({"buffer_bp": buffers, "P_forced_calm_2016_21": mc["calm"], "P_forced_full_2016_24": mc["full"]}
             ).to_csv(OUT / "mc_buffer_sweep.csv", index=False)

fig, ax = plt.subplots(figsize=SIZE_ONE)
ax.plot(buffers, np.array(mc["calm"]) * 100, color=BLUE, lw=2, marker="o", ms=5)
ax.plot(buffers, np.array(mc["full"]) * 100, color=ORANGE, lw=2, marker="o", ms=5)
ax.text(buffers[-1], 0.15, "Calibrated to 2016-21 only", color=BLUE, ha="right", va="bottom", fontweight="bold")
ax.text(25, np.array(mc["full"])[1] * 100 + 0.08, "  Calibrated to 2016-24\n  (includes 2022)", color=ORANGE, va="bottom", fontweight="bold")
ax.set_xlabel("Cash buffer (bp of yield rise)")
ax.set_ylabel("Probability of forced gilt sales within 10 days (%)")
title(ax, "Calibrating the buffer on calm history says 'no buffer needed'")
save(fig, "fig5_mc_buffer_sweep.png")


# ---------------------------------------------------------------- Haircut step-up (lender raises the cushion in stress)
hedge0 = sch.design_hedge(zn[0], zr[0], 1.0)
hist_ret = pd.Series(sch.hedge_value(hedge0, zn_all, zr_all), index=d_all).pct_change().dropna()
VOL_REF = float(hist_ret[hist_ret.index < pd.Timestamp("2022-01-01")].std())   # calm-market daily hedge vol
STEP = replace(BASE, haircut_vol_ref=VOL_REF)
res["haircut_stepup"] = {"vol_ref_daily_pct": VOL_REF * 100, "max_multiplier": BASE.haircut_max_mult,
                         "worst_hedge_day_pct": float(hist_ret.min() * 100)}

# (a) replay: same scheme, fixed vs stepping-up cushion (lev 4x, 100bp buffer)
cmp_rows, cum = {}, {}
for name, pp in (("fixed", replace(BASE, buffer_bp=100)), ("step-up", replace(STEP, buffer_bp=100))):
    r = simulate_ldi(sch, ZN, ZR, pp)
    cum[name] = np.cumsum(r["call"][:, 0]) / 1e6
    first = np.nonzero(r["call"][:, 0] > 0)[0]
    cmp_rows[name] = {"total_cash_called_gbp_m": float(r["call"].sum() / 1e6),
                      "first_call": str(dates[first[0]].date()) if len(first) else None,
                      "forced_gilt_sales_gbp_m": float(r["forced"].sum() / 1e6),
                      "peak_cushion_pct": float(r["cushion"].max() * 100)}
res["haircut_stepup"]["replay_lev4_buffer100"] = cmp_rows

# (b) minimum buffer, fixed vs step-up, by leverage
mb = {}
for lev in (3, 4, 5, 6):
    pp = replace(BASE, lev_target=lev, lev_trigger=lev * 5 / 3, lev_release=lev * 2 / 3)
    mb[f"lev{lev}x"] = {"fixed_bp": float(min_buffer_bp(sch, ZN, ZR, pp, tol=1.0)),
                        "stepup_bp": float(min_buffer_bp(sch, ZN, ZR, replace(pp, haircut_vol_ref=VOL_REF), tol=1.0))}
res["haircut_stepup"]["min_buffer_replay_bp"] = mb

# (c) Monte Carlo that starts calm and is then shocked (full 2016-24 resampling)
zN, zR = make_paths(zn[0], zr[0], full, H_DAYS, N, BLOCK, np.random.default_rng(2026))
mc_step = []
for b in buffers:
    r = simulate_ldi(sch, zN, zR, replace(STEP, buffer_bp=b))
    mc_step.append(float(np.mean(~survived(r))))
res["haircut_stepup"]["mc_p_forced_fixed"] = mc["full"]
res["haircut_stepup"]["mc_p_forced_stepup"] = mc_step

fig, axes = plt.subplots(1, 2, figsize=SIZE_WIDE)
ax = axes[0]
ax.plot(dates, cum["fixed"], color=BLUE, lw=2)
ax.plot(dates, cum["step-up"], color=ORANGE, lw=2)
ax.text(dates[-1], cum["fixed"][-1], " fixed cushion", color=BLUE, va="center", fontweight="bold", fontsize=9)
ax.text(dates[-1], cum["step-up"][-1], " cushion steps up", color=ORANGE, va="center", fontweight="bold", fontsize=9)
ax.set_title("Cash called by the lender, cumulative (GBP m)")
ax.axvline(pd.Timestamp("2022-09-28"), color=MUTED, lw=1, ls="--")
datefmt(ax)
ax.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=22))
ax = axes[1]
ax.plot(buffers, np.array(mc["full"]) * 100, color=BLUE, lw=2, marker="o", ms=5)
ax.plot(buffers, np.array(mc_step) * 100, color=ORANGE, lw=2, marker="o", ms=5)
ax.text(buffers[-1], 0.25, "fixed cushion", color=BLUE, ha="right", fontweight="bold")
ax.text(buffers[-1], np.array(mc_step)[1] * 100 * 0.6 + 0.9, "cushion steps up", color=ORANGE, ha="right", fontweight="bold")
ax.set_title("Monte Carlo: P(forced gilt sales within 10 days), %")
ax.set_xlabel("Cash buffer (bp of yield rise)")
headline(fig, "A lender that raises the cushion in stress front-loads the cash demand (4x leverage, 5-day asset sale)",
             y=1.03, fontsize=11, fontweight="bold")
save(fig, "fig6_haircut_stepup.png")
print(json.dumps(res["haircut_stepup"], indent=2))

with open(OUT / "results.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
