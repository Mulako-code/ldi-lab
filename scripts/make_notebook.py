"""Build and execute notebooks/ldi_walkthrough.ipynb (needs nbformat, nbconvert, ipykernel)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# LDI walkthrough: from one yield curve to a collateral squeeze\n\n"
       "Every step uses the `ldilab` package, and every number can be reproduced from the Bank of England "
       "curve files (`python scripts/fetch_data.py`). Read the cells top to bottom; each one answers a question "
       "you should be able to explain in an interview."),
    code("from pathlib import Path\nfrom dataclasses import replace\nimport numpy as np, pandas as pd\n"
         "import matplotlib.pyplot as plt\n"
         "from ldilab import Curve, fit_nelson_siegel, fit_svensson, nelson_siegel, svensson, pv, effective_duration, convexity, dv01, key_rate_dv01\n"
         "from ldilab.data import load_spot, load_joint\n"
         "from ldilab.ldi import *\n"
         "RAW = Path.cwd().parent / 'data' / 'raw'\n"
         "plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})"),
    md("## 1. What is a yield curve, and what is a discount factor?\n"
       "The Bank of England publishes a fitted *spot* (zero-coupon) rate for each maturity. A rate `z(t)` "
       "converts to a discount factor `DF(t) = exp(-z t)`: today's value of £1 paid in `t` years. "
       "Below: the curve on 20 Sept 2022 (just before the gilt shock) and a Svensson fit."),
    code("n = load_spot('nominal', '2022-09-20', '2022-09-20', RAW).iloc[0]\n"
         "t, z = n.index.values, n.values / 100\n"
         "fit = fit_svensson(t, z)\n"
         "print('Svensson fit RMSE (bp):', round(fit['rmse'] * 1e4, 2))\n"
         "c = Curve.from_quotes(t, n.values)\n"
         "print('DF(30y) =', round(float(c.discount(30)), 4), ' => £1 in 30y is worth', round(float(c.discount(30)), 3), 'today')\n"
         "plt.plot(t, z * 100, label='BoE spot curve'); plt.plot(t, svensson(t, *[fit[k] for k in ('b0','b1','b2','b3','tau1','tau2')]) * 100, '--', label='Svensson fit')\n"
         "plt.xlabel('Maturity (years)'); plt.ylabel('Spot rate (%)'); plt.legend(); plt.show()"),
    md("## 2. Duration, convexity, key-rate DV01\n"
       "*Check against theory first:* a zero-coupon bond has duration equal to its maturity and convexity equal to maturity squared."),
    code("flat = Curve.flat(0.03)\n"
         "print('zero 12y: duration', round(effective_duration(flat, [12], [1]), 4), '| convexity', round(convexity(flat, [12], [1]), 2), '(theory: 12 and 144)')\n"
         "times = np.arange(1, 41); cfs = np.full(40, 5.0)\n"
         "keys = [2, 5, 10, 20, 30, 40]\n"
         "k = key_rate_dv01(c, times, cfs, keys)\n"
         "print('key-rate DV01s:', {kk: round(float(v), 4) for kk, v in zip(keys, k)}, '\\nsum =', round(k.sum(), 5), ' parallel DV01 =', round(dv01(c, times, cfs), 5))"),
    md("## 3. The scheme, its liabilities and the hedge\n"
       "Liabilities come from three stylised member cohorts with Gompertz survival; 70% are inflation-linked (valued on the real curve). "
       "The hedge matches the liabilities' DV01 **bucket by bucket**, using zero-coupon gilts and linkers."),
    code("dates, nt, rt, zn, zr = load_joint('2022-08-31', '2022-10-31', RAW)\n"
         "sch = Scheme.calibrated(build_liabilities(), nt, rt, zn[0], zr[0], 1e9)\n"
         "BASE = LDIParams(lev_target=4, lev_trigger=20/3, lev_release=8/3, buffer_bp=50, growth_settle_days=5)\n"
         "st = initial_state(sch, zn[0], zr[0], BASE)\n"
         "print({k: round(v / 1e6, 1) for k, v in st.items() if k != 'hedge'}, '(GBP m)')\n"
         "dn, dr = sch.liab_key_dv01(zn[0], zr[0])\n"
         "print('Liability DV01: GBP', round((dn.sum() + dr.sum()) / 1e6, 3), 'm per bp')"),
    md("## 4. What does hedging buy you? (parallel +100bp shock)\n"
       "An unhedged scheme's funding ratio *rises* when yields rise (liabilities shrink) and falls when they drop. The hedge removes that."),
    code("rows = []\n"
         "for hr in (0.0, 0.5, 1.0):\n"
         "    for bp in (-100, 100):\n"
         "        s = np.array([0, bp])[:, None, None] * 1e-4\n"
         "        r = simulate_ldi(sch, zn[0][None, None, :] + s, zr[0][None, None, :] + s, replace(BASE, hedge_ratio=hr, buffer_bp=300))\n"
         "        rows.append({'hedge ratio': hr, 'shock (bp)': bp, 'funding ratio after (%)': round(r['FR'][1, 0] * 100, 2)})\n"
         "pd.DataFrame(rows).pivot(index='hedge ratio', columns='shock (bp)', values='funding ratio after (%)')"),
    md("## 5. The cost of hedging: liquidity. Replay Sept-Oct 2022 on the real curves\n"
       "Same scheme, same gilt moves, only the **cash buffer** differs. Watch the hedge ratio and funding ratio."),
    code("ZN, ZR = zn[:, None, :], zr[:, None, :]\n"
         "out = []\n"
         "for b in (50, 100, 150):\n"
         "    r = simulate_ldi(sch, ZN, ZR, replace(BASE, buffer_bp=b))\n"
         "    out.append({'buffer (bp)': b, 'survived': bool(survived(r)[0]), 'forced gilt sales (GBP m)': round(r['forced'].sum() / 1e6),\n"
         "                'hedge left (%)': round(r['s'].min() * 100), 'lowest funding ratio (%)': round(r['FR'].min() * 100, 1)})\n"
         "pd.DataFrame(out)"),
    md("## 6. How big a buffer is enough? And does the answer depend on history?\n"
       "`min_buffer_bp` bisects for the smallest buffer that avoids forced sales. Then a 10-day Monte Carlo that resamples "
       "real daily curve changes in 5-day blocks, once from calm years (2016-21) and once including 2022."),
    code("print('Min buffer for the 2022 replay (bp):', round(min_buffer_bp(sch, ZN, ZR, BASE), 1))\n"
         "d_all, nt_a, rt_a, zn_a, zr_a = load_joint('2016-01-01', '2024-12-31', RAW)\n"
         "dX = np.diff(np.hstack([zn_a, zr_a]), axis=0); dd = d_all[1:]\n"
         "res = {}\n"
         "for name, ch in (('2016-21', dX[dd < '2022-01-01']), ('2016-24', dX)):\n"
         "    zN, zR = make_paths(zn[0], zr[0], ch, 10, 5000, 5, np.random.default_rng(7))\n"
         "    res[name] = [round(float(np.mean(~survived(simulate_ldi(sch, zN, zR, replace(BASE, buffer_bp=b))))) * 100, 2) for b in (0, 25, 50, 100)]\n"
         "pd.DataFrame(res, index=['0bp', '25bp', '50bp', '100bp']).rename_axis('P(forced sale), %')"),
    md("## 7. The lender raises the cushion in stress (haircut step-up)\n"
       "With `haircut_vol_ref` set, the lender demands a bigger cushion when recent volatility is high. "
       "Compare the cash called in the 2022 replay with a fixed and a stepping-up cushion."),
    code("h0 = sch.design_hedge(zn[0], zr[0], 1.0)\n"
         "hist = pd.Series(sch.hedge_value(h0, zn_a, zr_a), index=d_all).pct_change().dropna()\n"
         "ref = float(hist[hist.index < '2022-01-01'].std())\n"
         "print('calm daily hedge volatility (%):', round(ref * 100, 3))\n"
         "rows = []\n"
         "for name, pp in (('fixed cushion', replace(BASE, buffer_bp=100)), ('cushion steps up', replace(BASE, buffer_bp=100, haircut_vol_ref=ref))):\n"
         "    r = simulate_ldi(sch, ZN, ZR, pp)\n"
         "    rows.append({'case': name, 'cash called (GBP m)': round(r['call'].sum() / 1e6), 'first call': str(dates[np.nonzero(r['call'][:, 0] > 0)[0][0]].date()),\n"
         "                 'max cushion (% of gilt MV)': round(r['cushion'].max() * 100)})\n"
         "pd.DataFrame(rows)"),
    md("## What you must be able to explain\n"
       "1. Why does a falling yield *hurt* a pension scheme, and how does the hedge fix it?\n"
       "2. Why does a hedge that is perfect on funding ratio still need cash?\n"
       "3. What is the doom loop, and which line of `simulate_ldi` turns forced sales into higher yields?\n"
       "4. Why is the buffer needed larger when growth assets take longer to sell?\n"
       "5. Why did calibrating on 2016-21 give a different buffer from 2016-24, and what does that say about model risk?\n"
       "6. Why can a lender raising the cushion cause calls even when yields have stopped moving?\n"
       "7. What does this model *not* capture? (see `docs/assumptions.md`)"),
]

ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
nbf.write(nb, ROOT / "notebooks" / "ldi_walkthrough.ipynb")
print("notebook executed and saved")
