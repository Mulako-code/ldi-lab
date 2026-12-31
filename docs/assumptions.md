# Assumptions and limitations (one page)

This is a teaching / portfolio model. It shows mechanisms and orders of magnitude; it is **not** calibrated to any real scheme, LDI manager or fund, and must not be used to size real buffers.

## Data
| Item | Treatment | Status |
|---|---|---|
| Bank of England fitted gilt curves (spot, daily) | Used as published, 1y-40y nominal, 5y-40y real | Public data; check BoE terms before redistributing (not included in repo) |
| Compounding of BoE spot rates | Assumed **continuously compounded**. `Curve.from_quotes(compounding="annual")` tests the alternative | **To verify** against BoE documentation; affects levels slightly, not the mechanics |
| Real curve index | Treated as a real zero curve; indexation lag and accrued index ignored | Simplification |
| Nominal 0.5y point | Dropped (published on only ~60% of days); flat extrapolation below 1y | Liabilities start at year 1 |
| Beyond 40y | Flat extrapolation | Liabilities run to 60y |

## Scheme
- Three member cohorts with **Gompertz** survival (`a=1.8e-5`, `g=0.10`): plausible hazard (~1.2% at 65, ~8.9% at 85) but **not a mortality table**. No longevity improvement, no member options, no commutation.
- 70% of pension payments inflation-linked (valued on the real curve), 30% fixed. Payments at year-end.
- Liability cash flows scaled so present value = GBP 1,000m on the base date. Funding ratio starts at 100%.

## Hedge and fund
- Hedge = **zero-coupon** gilts and linkers at key tenors, sized so bucket DV01s equal `hedge_ratio` x the liabilities' (first-order match; convexity mismatch remains). Real instruments are coupon bonds and swaps: same value, different liquidity.
- Repo debt is constant; **no financing cost**, no coupon/carry, no swap collateral eligibility rules.
- Recapitalisation rule: call when leverage (MV/NAV) exceeds `lev_trigger`; restores `lev_target`; cash released when leverage falls below `lev_release`. A partial cure is accepted if leverage is back under the trigger. Real funds have more complex, manager-specific rules.
- **Haircut step-up (optional, off by default):** required cushion multiplied by `m = clip(vol / vol_ref, 1, 2)`, where `vol` is an EWMA (lambda 0.8, about 5 days) of the hedge's daily return and `vol_ref` is calm-market (2016-21) volatility, 0.67% a day. Trigger, target and release leverage are all divided by `m`. The 2x cap and the EWMA memory are illustrative, not calibrated to any lender. Initial and variation margin are not modelled separately: both are folded into one cushion.
- **Not modelled:** counterparty behaviour, intraday moves, market-wide illiquidity, LDI fund rebalancing frequency, re-hedging after forced sales, tax, inflation accrual.

## Collateral waterfall
1. Cash buffer pays first. 2. Growth assets sold next (haircut 2%, settlement delay `growth_settle_days`). 3. Unmet calls cured by forced gilt sales. 4. If NAV <= 0 the fund is wiped out and the scheme loses its equity (limited recourse assumed).
- Growth assets earn 0% in the replay (no equity data used).
- Price-impact feedback (`impact_bp_per_bn`) is off by default and **uncalibrated**. It must stay at zero in the historical replay, because the realised 2022 path already contains the real-world feedback.

## Monte Carlo
- 10-day horizon, block bootstrap (5-day blocks) of historical daily changes in the whole nominal and real zero curve: preserves the cross-tenor correlation and volatility clustering in the sample, but cannot produce moves bigger than ones that happened.
- "Calm" sample = 2016-2021; "full" = 2016-2024. The gap between them is a deliberate demonstration of **model risk**.
- 10,000 paths; fixed seed. Probabilities below ~0.1% have material sampling error.

## Validation performed (see `tests/`)
- Zero-coupon duration = T, convexity = T^2; par bond prices at par; Macaulay = effective duration on a flat continuous curve; key-rate DV01s sum to parallel DV01.
- Nelson-Siegel/Svensson recover known parameters; Svensson fits a real BoE curve to <5bp RMSE (about 1.8bp on 20 Sept 2022).
- Vasicek Monte Carlo vs closed-form bond price (within 3 standard errors); mean and variance vs analytic moments.
- VaR/ES vs normal closed forms; Kupiec statistic vs independent binomial likelihood.
- Haircut step-up: multiplier is 1 when off or on a flat market, rises after a volatility jump, raises cash called for identical price moves, and never lowers the required buffer on a no-warning shock.
- Hedge DV01 equals liability DV01 by bucket; hedged funding ratio ~constant under parallel shocks; unhedged moves with duration; no shock -> no calls; asset-accounting identity; waterfall ordering; monotone minimum buffer; BoE data reproduces the >100bp fall in 30y yields on 28 Sept 2022.
