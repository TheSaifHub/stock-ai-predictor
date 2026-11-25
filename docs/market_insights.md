# SENSEX Market Insights — Phase 1 Exploratory Analysis

Source notebook: `notebooks/01_eda.ipynb`. Charts: `results/eda/`. Data: `data/SENSEX_01012000_02092026.csv` (6,631 daily rows, 2000-01-03 to 2026-09-01). All numbers below were computed by running the notebook end-to-end, not estimated.

## Top insights (most significant first)

### 1. P/E valuation has real, meaningful predictive power for forward returns
Correlation between P/E and forward 1-year return: **-0.456** (P/B: -0.336), computed over 6,379 usable rows. Cheapest P/E quintile averaged **+39.6%** mean forward 1-year return vs. **+2.6%** for the priciest quintile — a ~15x spread. This matches prior exploration exactly and is the strongest single signal found in Phase 1.
**Chart:** `results/eda/05_valuation_vs_forward_returns.png`
**Implication:** P/E percentile is a strong Phase 3 feature candidate; P/B a secondary one.
**Leakage flag:** the quintile cutoffs used here are computed on the *full historical sample*, which is valid for this descriptive analysis but must **not** be reused as-is for a live feature — Phase 3 needs an expanding/rolling percentile so a live prediction never uses future P/E values to define "cheap."

### 2. Popular technical indicators (MA crossovers, RSI) show no reliable, unconditional edge here
- MA50/MA200 crossovers: only 16 golden-cross and 16 death-cross events in 26 years. Mean forward 20-day return after golden cross (0.89%) was *below* the unconditional baseline (1.01%); after death cross (2.74%) it was *above* baseline — the opposite of conventional interpretation, though the sample (n=16 each) is too small to trust either direction.
- RSI is regime-dependent, not simply "backward." "Oversold" (RSI<30, 594 days) had a *lower* mean forward 5-day/10-day return than baseline overall — but **69% of oversold days occur inside the 7 bear-market windows** from the regime analysis, and it's specifically inside those crash windows that forward returns stay negative (-0.06% fwd 10-day; worst days followed by -25% to -31%). **Outside bear markets, oversold's forward 10-day return is +0.71%, above the +0.50% baseline — the classic bounce does hold in ordinary pullbacks.** RSI<30 mostly measures "we're in a severe crash," not "healthy dip, buy the bounce." "Overbought" (RSI>70) is more robustly a momentum-continuation signal: forward 10-day return is above baseline both inside (0.67%) and outside (0.89%) bear windows, and holds under the median as well as the mean.
**Charts:** `results/eda/06_ma_crossover_check.png`
**Implication:** MA crossover does not go into Phase 3 as a feature on this evidence. RSI oversold only makes sense as a regime-conditional feature (interacted with a bear-market indicator, not standalone); RSI overbought would need framing as a momentum signal, not a reversal signal, if used at all.

### 3. Seven bear markets since 2000, all of which recovered — but recovery time varies by 7x
7 of 203 total drawdown episodes reached ≥20% drawdown from all-time high. All 7 fully recovered to a new ATH. Recovery time ranged from ~120 days (2006 correction) to 832 days (dot-com-era decline, peak 2000-02-11) and 604 days (2008 financial crisis, peak 2008-01-08). Deepest drawdown in the series: **-60.91% on 2009-03-09**.
**Charts:** `results/eda/03_drawdown_from_ath.png`, `results/eda/04_bear_market_regimes.png`
**Implication:** a raw "days since ATH" or drawdown-magnitude feature carries very different implied risk depending on regime — worth encoding regime context explicitly rather than assuming a constant relationship.

### 4. Volatility clusters sharply around known shocks
20-day and 60-day annualized rolling volatility spike several times above baseline during 2008 and 2020, then decay back down — classic volatility clustering.
**Chart:** `results/eda/02_rolling_volatility.png`
**Implication:** rolling-volatility features at multiple windows are worth including in Phase 3, not just a single overall std.

### 5. Mild seasonal tilt: Jan–Mar weak, Nov–Dec strong; Wednesday stands out
Average daily `Change(%)` by month is negative only in Jan (-0.010%), Feb (-0.026%), Mar (-0.037%), and strongest in Nov (+0.127%) and Dec (+0.111%). By day of week, Wednesday averages +0.102% — roughly 4–8x every other weekday.
**Chart:** `results/eda/07_seasonality.png`
**Implication:** each group is built from only ~520–1,330 days, so this is a mild tilt rather than a strong effect and could be dominated by a handful of outsized years (e.g., crash months landing disproportionately in one calendar bucket). `month` and `day_of_week` are reasonable calendar features for Phase 3, but the model — not a hard-coded assumption — should decide how much weight they deserve.

### 6. Baseline: SENSEX up-day rate is 53.6%, barely above a coin flip
Target defined as `Close[t+1] > Close[t]`. Base rates: unconditional "always predict up" = **53.60%** accuracy; "repeat yesterday's direction" naive baseline = **53.73%** accuracy (6,630 labeled days). Zero mismatches found when cross-checking the target's shift direction against next-day `Change(%)` sign.
**Implication:** these are the two baselines every Phase 4 model must beat. Given how close both already sit to 50%, any model claiming much more than ~55–60% accuracy should be treated as a leakage suspect first, a result second — consistent with the accuracy-expectations framing at the top of CLAUDE.md.

## Data quality (confirmed, not re-discovered from scratch)
- `Volume(Cr.)`: 1,484 rows (22.38%) are `-` placeholders, concentrated 2000–2005 but with a long scattered tail through 2023 (1–37 rows/year) not previously called out — a pure "pre-2005 flag" won't cover every gap.
- `Turnover (Rs.Cr.)`: 200 rows (~3.0%) missing (107 `-` placeholders + 93 true NaN), scattered.
- 0 duplicate rows, 0 duplicate dates.
- No obviously corrupt values; `Change(%)` extremes (+17.34% / -13.15%) are large but plausible one-day shocks, not data errors — consistent with "expect real shocks, don't scrub them."

## Leakage flags for Phase 2/3
1. P/E and P/B quintile cutoffs used above are full-sample — must become expanding/rolling percentiles for any live feature (see insight #1).
2. Forward-return columns (`fwd_return_1y`, `fwd_20d`, `fwd_5d`, `fwd_10d`) used throughout this notebook are for **evaluation only** and must never be carried into the Phase 3 feature set.
3. `Points Change` / `Change(%)` at row `t` describe **today's** move (verified: row 1's Points Change of 115.90 = `Close[1] - Close[0]`) — safe as a *lagged* feature, not usable to build the target without an explicit shift.
