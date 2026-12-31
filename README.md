# ldi-lab: a fixed-income spine and a pension LDI collateral-stress simulator

https://github.com/Mulako-code/ldi-lab

**[Try the live app](https://ldi-lab-d9lng2rdftbtkum3ck9xfn.streamlit.app/)** | Bank of England gilt data, September 2022 replay | 43 tests

## The question

A pension scheme hedges its interest-rate risk with leveraged gilt positions. The hedge works, so the funding ratio stays flat. How much *cash* does it need to keep the hedge alive when yields spike, as they did in September 2022?

## What this project does

I replay the Bank of England's actual gilt curves through a stylised scheme and a repo-funded LDI fund, with a daily collateral-call waterfall.

![Replay](outputs/fig3_replay_buffers.png)

## Headline results (illustrative scheme, GBP 1bn liabilities, 100% hedge, 4x fund leverage, 5-day growth-asset sale)

| Finding | Number |
|---|---|
| Real curve moves, 31 Aug to 31 Oct 2022 | 30y nominal peaked **+183bp**; 20y real **+226bp**; 30y nominal fell **113bp on 28 Sept** (Bank of England intervention day) |
| Hedging works on funding ratio | 10-day 99% expected shortfall of funding ratio: **11.7pp unhedged vs 0.4pp hedged** (2016-24 resampling) |
| ...but creates a liquidity tail | With a 50bp buffer, **0.12%** of 10-day paths force gilt sales; **0.9%** trigger at least one collateral call |
| 50bp buffer in the replay | Forced sales of **GBP 446m**, hedge cut to **37%**, funding ratio falls to **88.8%** after the rebound |
| 100bp buffer in the replay | No forced sales; funding ratio never below **99.8%** |
| Buffer needed rises with leverage | 3x: **48bp**, 4x: **77bp**, 5x: **100bp**, 6x: **107bp** (growth assets need 2+ days to sell) |
| Liquid growth assets remove the need | If growth assets can be sold instantly, the replay needs no extra buffer at any leverage tested; the binding constraint is *liquidity*, not the size of the loss |
| Model risk | Resampling only 2016-21 gives **0.03%** forced-sale probability at zero buffer; including 2022 gives **0.9%** (about 30x higher) |

![Buffer needed](outputs/fig4_min_buffer_heatmap.png)
![Model risk](outputs/fig5_mc_buffer_sweep.png)

## How the mechanism works

1. **What is being hedged.** The scheme owes pensions for 50 years; most of the value is inflation-linked.
2. **How the hedge is financed.** At 4x leverage, GBP 240m of equity controls a GBP 959m gilt position; the rest is repo debt. The cash buffer is carved out of growth assets on day 0.
3. **The shock.** The whole gilt curve jumped about 120bp by 27 Sept; the BoE intervention then pulled back mostly the long end.
4. **Who pays the calls.** The buffer pays first; growth-asset sales arrive too late (5-day settlement); if leverage is still above the trigger, gilts are force-sold.

![Liabilities](outputs/fig10_liability_cashflows.png)
![Balance sheet](outputs/fig8_balance_sheet.png)
![Curve shock](outputs/fig7_curve_shock.png)
![Who pays the calls](outputs/fig9_who_pays_the_calls.png)

### Extension: the lender raises the cushion in stress (haircut step-up)

Repo lenders and derivative clearing houses demand more collateral when markets get volatile. I model this by scaling the required cushion with recent volatility (up to 2x, off by default; `haircut_vol_ref` in `LDIParams`).

| Finding (4x leverage, 5-day growth-asset sale) | Fixed cushion | Cushion steps up |
|---|---|---|
| Cash called in the 2022 replay (100bp buffer) | GBP 186m, first call 23 Sept | **GBP 552m, first call 1 Sept** |
| Monte Carlo: P(forced gilt sales), 50bp buffer, calm start then shock | 0.12% | **3.1%** |
| Monte Carlo: same, zero buffer | 0.9% | **18%** |
| Buffer needed to survive the replay, 4x / 5x | 77bp / 100bp | 35bp / 152bp |

The last row is not a mistake. In 2022 the market was already volatile by 1 September, so the step-up forced the fund to pre-fund early. That helped at 3-4x leverage, where the cash could be raised in the weeks of warning. It hurt at 5-6x, where the bigger calls exceeded what could be raised. Step-up does not simply "add risk": it moves the cash demand earlier and makes it larger, and what matters is whether the scheme can raise the cash in time.

![Haircut step-up](outputs/fig6_haircut_stepup.png)

These numbers describe a stylised scheme. They are not predictions for any real scheme and omit margin step-ups, which made the real episode worse (see `docs/assumptions.md`).

## Live app

An interactive version (change leverage, cash buffer and asset-sale speed, and replay September 2022 on the real Bank of England curves) is in `app/streamlit_app.py`.

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

The app downloads the Bank of England data on first start; the data is not stored in this repository.

## Reproduce everything

```bash
pip install -e ".[dev]"
python scripts/fetch_data.py      # downloads Bank of England daily curves into data/raw/
pytest                            # 42 tests
python scripts/run_analysis.py    # charts, tables, results.json -> outputs/ (fixed seeds)
python scripts/make_visuals.py    # the four explanatory charts (fig7-fig10)
python scripts/make_notebook.py   # executes notebooks/ldi_walkthrough.ipynb
```

## Layout

```
src/ldilab/
  curves.py      Curve (linear zero interpolation), Nelson-Siegel / Svensson fitting
  cashflows.py   PV, Macaulay/effective duration, convexity, DV01, key-rate DV01
  simulation.py  Vasicek (closed-form checked), historical block bootstrap, PCA
  risk.py        historical / normal VaR and ES, Kupiec test
  data.py        Bank of England curve downloader and loader
  ldi.py         liabilities, hedge design, collateral-waterfall simulator
tests/           42 tests, each against a closed form or independent calculation
notebooks/       executed walkthrough
docs/assumptions.md   what is and is not modelled
```

## How it works (short)

1. **Curve -> discount factors.** `DF(t) = exp(-z(t) t)` from the BoE zero curve.
2. **Liabilities** = survival-weighted pension payments, valued on the nominal curve (fixed part) and the real curve (inflation-linked part).
3. **Hedge** = zero-coupon gilts and linkers sized so each *key-rate bucket's* DV01 matches the liabilities'.
4. **Fund** = hedge held with repo. NAV = market value minus debt. If leverage breaches the trigger, the fund calls for cash.
5. **Waterfall**: cash buffer, then growth-asset sales (haircut, delay), then forced gilt sales. Optional price-impact feedback closes the doom loop.
6. **Replay** the real 2022 curves day by day, or **Monte Carlo** with block-bootstrapped curve changes.

## Reading

- Bank of England, [Financial stability buy/sell tools: a gilt market case study](https://www.bankofengland.co.uk/quarterly-bulletin/2023/2023/financial-stability-buy-sell-tools-a-gilt-market-case-study)
- Breeden, [Risks from leverage](https://www.bankofengland.co.uk/-/media/boe/files/speech/2022/november/sarah-breeden-speech-at-isda-aima.pdf); Hauser, [Thirteen days in October](https://www.bankofengland.co.uk/-/media/boe/files/speech/2022/november/thirteen-days-in-october-speech-by-andrew-hauser.pdf)
- Cunliffe letters, [5 Oct](https://www.bankofengland.co.uk/-/media/boe/files/letter/2022/october/letter-from-jon-cunliffe-ldi-5-october-2022) and [18 Oct 2022](https://www.bankofengland.co.uk/-/media/boe/files/letter/2022/october/letter-from-jon-cunliffe-ldi-18-october-2022.pdf)
- BIS Papers 25, [Zero-coupon yield curves: technical documentation](https://www.bis.org/publ/bispap25.htm); Anderson & Sleath (2001), BoE Working Paper 126
- Nelson & Siegel (1987); Svensson (1994); Vasicek (1977); Tuckman & Serrat, *Fixed Income Securities*

Data: Bank of England, [yield curves](https://www.bankofengland.co.uk/statistics/yield-curves). Not redistributed here.

