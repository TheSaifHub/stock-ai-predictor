"""
Phase 3 technical feature engineering for the SENSEX Market Direction Predictor.

Every feature here is computed using only data available up to and including
the row's own date -- no forward-looking windows, no full-sample statistics.
See DECISIONS.md for the rationale behind which features made the cut.

Run: venv/Scripts/python.exe src/feature_engineering.py
"""

import bisect

import numpy as np
import pandas as pd

CLEAN_DATA_PATH = "data/clean_sensex_data.csv"
OUTPUT_PATH = "data/technical_features.csv"


def add_pe_percentile_expanding(df: pd.DataFrame, col: str = "PE", out_col: str = "PE_percentile") -> pd.DataFrame:
    """
    Expanding-window percentile rank of `col` at each row: the fraction of all
    `col` values seen up to and including that row that are <= today's value.

    This replaces the Phase 1 EDA's full-sample quintile cutoffs, which used
    the entire history (including future values relative to any given row) --
    a lookahead that would have been invalid as a live feature. Implemented
    with an incrementally-maintained sorted list (bisect) so each row's
    percentile only ever reads values from rows at or before it: O(n log n)
    instead of a naive O(n^2) expanding().apply().
    """
    sorted_vals: list[float] = []
    percentiles = np.empty(len(df))
    for i, val in enumerate(df[col].to_numpy()):
        pos = bisect.bisect_left(sorted_vals, val)
        percentiles[i] = (pos + 1) / (i + 1)
        bisect.insort(sorted_vals, val)
    df[out_col] = percentiles
    return df


def add_rsi(df: pd.DataFrame, price_col: str = "Close", window: int = 14, out_col: str = "RSI") -> pd.DataFrame:
    """
    Standard RSI (simple rolling-mean gain/loss variant), identical to the
    formula validated in the Phase 1 EDA notebook -- only ever looks backward
    via `.rolling()`, no lookahead.
    """
    delta = df[price_col].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss
    df[out_col] = 100 - 100 / (1 + rs)
    return df


def add_bear_market_flag(df: pd.DataFrame, price_col: str = "Close", threshold_pct: float = -20.0,
                          out_col: str = "bear_market_flag") -> pd.DataFrame:
    """
    1 if today's drawdown from the running (expanding) all-time high is at or
    beyond `threshold_pct`, else 0.

    NOTE: this is deliberately NOT the same definition used in the Phase 1 EDA's
    regime table. That table marked a row as "inside a bear market" for the
    entire peak-to-recovery window, including the recovery leg -- but knowing
    when the recovery will complete (the window's end date) is future
    information relative to any date before the recovery actually happens, so
    reusing that table directly as a feature would leak. This version only
    ever asks "as of today, using only past-and-current closes, are we
    currently >=20% below the highest close seen so far?" -- answerable in
    real time, no knowledge of the eventual recovery date required.
    """
    running_max = df[price_col].cummax()
    drawdown = (df[price_col] - running_max) / running_max * 100
    df[out_col] = (drawdown <= threshold_pct).astype(int)
    return df


def add_rsi_overbought(df: pd.DataFrame, rsi_col: str = "RSI", threshold: float = 70.0,
                        out_col: str = "RSI_overbought") -> pd.DataFrame:
    """
    1 if RSI > 70, else 0. Kept as a standalone (non-interacted) feature: Phase 1
    found this holds as a momentum-continuation signal in BOTH bear and non-bear
    regimes (forward 10-day return above baseline: +0.67% inside bear windows,
    +0.89% outside), and under the median as well as the mean -- the most
    regime-independent finding of the technical-indicator checks.
    """
    df[out_col] = (df[rsi_col] > threshold).astype(int)
    return df


def add_rsi_oversold_bear_interaction(df: pd.DataFrame, rsi_col: str = "RSI", threshold: float = 30.0,
                                       bear_col: str = "bear_market_flag",
                                       out_col: str = "RSI_oversold_in_bear") -> pd.DataFrame:
    """
    1 only when RSI < 30 AND the real-time bear-market flag is also 1.

    Phase 1 found "oversold" (RSI<30) is not a reliable standalone bounce signal:
    69% of oversold days occurred inside bear-market windows, and specifically
    those days kept falling further (crash continuation), while oversold days
    OUTSIDE a bear market showed the classic bounce (above-baseline forward
    return). A standalone RSI<30 feature would blend both behaviors and wash
    out the signal; interacting it with the bear-market flag lets the model
    treat "oversold in a crash" and "oversold in a normal dip" as distinct
    conditions instead of averaging them together.
    """
    df[out_col] = ((df[rsi_col] < threshold) & (df[bear_col] == 1)).astype(int)
    return df


def add_calendar_features(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """
    Month name and day-of-week name, purely a function of the date itself --
    no data dependency, so there's no lookahead question here at all. Kept as
    string categories (not ordinal ints) so a linear model doesn't assume a
    false numeric ordering (e.g. December=12 wrapping awkwardly next to
    January=1); one-hot encoding happens at model-fitting time.
    """
    dates = pd.to_datetime(df[date_col])
    df["month"] = dates.dt.month_name()
    df["day_of_week"] = dates.dt.day_name()
    return df


def add_rolling_volatility(df: pd.DataFrame, price_col: str = "Close",
                            windows: tuple[int, ...] = (20, 60)) -> pd.DataFrame:
    """
    Annualized rolling volatility (daily-return std * sqrt(252) * 100) at each
    window, identical to the Phase 1 EDA's calculation -- only ever looks
    backward via `.rolling()`.
    """
    daily_return = df[price_col].pct_change()
    for w in windows:
        df[f"volatility_{w}d"] = daily_return.rolling(w).std() * (252 ** 0.5) * 100
    return df


def _verify_no_lookahead(df: pd.DataFrame, out_col: str, add_fn, **fn_kwargs) -> None:
    """
    Re-runs add_fn on a truncated prefix of the ORIGINAL raw columns and checks
    the overlapping rows match the full-dataset run exactly. A feature that
    secretly depends on future rows will fail this the moment the truncation
    cuts off data it was quietly using.
    """
    n = len(df)
    cut = n // 3
    input_cols = [c for c in df.columns if c not in {out_col}]
    truncated = add_fn(df.iloc[:cut][input_cols].copy(), out_col=out_col, **fn_kwargs)
    a = truncated[out_col].to_numpy(dtype=float)
    b = df.iloc[:cut][out_col].to_numpy(dtype=float)
    mismatches = (~np.isclose(a, b, equal_nan=True)).sum()
    print(f"  no-lookahead check ({out_col}): {mismatches} mismatches out of {cut} rows "
          f"comparing full-run vs truncated-run values")
    assert mismatches == 0, f"{out_col} depends on future rows -- lookahead bug"


def main() -> None:
    df = pd.read_csv(CLEAN_DATA_PATH)
    print(f"Loaded {len(df)} rows from {CLEAN_DATA_PATH}")

    df = add_pe_percentile_expanding(df)
    print(df[["Date", "PE", "PE_percentile"]].head(5))
    print(df[["Date", "PE", "PE_percentile"]].tail(5))
    print(df["PE_percentile"].describe())
    _verify_no_lookahead(df, "PE_percentile", add_pe_percentile_expanding, col="PE")

    df = add_rsi(df)
    print()
    print(df["RSI"].describe())
    print("RSI NaN count:", df["RSI"].isna().sum())
    _verify_no_lookahead(df, "RSI", add_rsi)

    df = add_bear_market_flag(df)
    print()
    print(f"bear_market_flag=1 days: {df['bear_market_flag'].sum()} of {len(df)} "
          f"({df['bear_market_flag'].mean()*100:.2f}%)")
    # sanity: flag should be on during the known 2008 and 2020 crash bottoms, off in calm 2017
    for check_date in ["2009-03-09", "2020-03-23", "2017-06-15"]:
        row = df[df["Date"] == check_date]
        print(f"  {check_date}: bear_market_flag={row['bear_market_flag'].values[0]}")
    _verify_no_lookahead(df, "bear_market_flag", add_bear_market_flag)

    df = add_rsi_overbought(df)
    df = add_rsi_oversold_bear_interaction(df)
    print()
    print(f"RSI_overbought=1 days: {df['RSI_overbought'].sum()} of {len(df)} "
          f"({df['RSI_overbought'].mean()*100:.2f}%)")
    print(f"RSI_oversold_in_bear=1 days: {df['RSI_oversold_in_bear'].sum()} of {len(df)} "
          f"({df['RSI_oversold_in_bear'].mean()*100:.2f}%)")
    oversold_total = (df['RSI'] < 30).sum()
    print(f"  (of {oversold_total} total RSI<30 days, "
          f"{df['RSI_oversold_in_bear'].sum()} are inside a bear market "
          f"= {df['RSI_oversold_in_bear'].sum()/oversold_total*100:.1f}%)")

    df = add_calendar_features(df)
    print()
    print(df[["Date", "month", "day_of_week"]].head(3))
    print("month categories:", sorted(df["month"].unique()))
    print("day_of_week categories:", sorted(df["day_of_week"].unique()))

    df = add_rolling_volatility(df)
    print()
    print(df[["volatility_20d", "volatility_60d"]].describe())
    for w in (20, 60):
        n = len(df)
        cut = n // 3
        truncated = add_rolling_volatility(df.iloc[:cut][["Close"]].copy(), windows=(w,))
        a = truncated[f"volatility_{w}d"].to_numpy(dtype=float)
        b = df.iloc[:cut][f"volatility_{w}d"].to_numpy(dtype=float)
        mismatches = (~np.isclose(a, b, equal_nan=True)).sum()
        print(f"  no-lookahead check (volatility_{w}d): {mismatches} mismatches out of {cut} rows")
        assert mismatches == 0, f"volatility_{w}d depends on future rows -- lookahead bug"

    print()
    print("Final technical feature columns:",
          ["PE_percentile", "RSI_overbought", "RSI_oversold_in_bear",
           "month", "day_of_week", "volatility_20d", "volatility_60d"])
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
