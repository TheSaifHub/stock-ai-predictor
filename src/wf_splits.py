"""
Phase 4, M1: dataset loading + walk-forward splitter + final holdout.

WHY this module exists
----------------------
A market time series must be evaluated the way it would have been *used*: train on the
past, test on the future, then roll forward. A random shuffle split lets the model see
tomorrow's regime while learning about yesterday, which inflates every metric. This module
produces expanding-window folds split by DATE (never by random index) and keeps a final
holdout that is evaluated exactly once.

Design decisions (all logged to DECISIONS.md, D21):
  * Target  = next-day direction: y_t = 1 if Close_{t+1} > Close_t else 0. Features at row t
              use data up to close of day t only. The last row has no next day -> dropped.
  * Holdout = HOLDOUT_START onward (last ~12 months). Walk-forward folds never touch it.
  * Folds   = expanding train window, 12-month test blocks, anchored BACKWARD from the
              holdout boundary so every test block is a full 12 months. First fold needs
              >= MIN_TRAIN_YEARS of training data.
  * Purge   = the last PURGE_DAYS training rows before each test block are dropped. The
              label of training row t uses Close_{t+1}; for the last training day that is
              the first test day's price. Dropping 1 row removes that one-day overlap.
  * Warm-up NaNs (rolling windows such as RSI-14, volatility-60, or a future MA200) are
    DROPPED, counted and logged -- never imputed. Imputing would invent history.
  * Feature input is just "a DataFrame keyed by Date + a list of column names". News
    columns can be merged on Date later (extra_features=) with no change to the splitter.

Run self-test: venv/Scripts/python.exe src/wf_splits.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42  # global seed for everything stochastic downstream (models, bootstrap). The splitter itself is deterministic.
FEATURES_PATH = "data/technical_features.csv"
OUT_DIR = Path("results/phase4")

MIN_TRAIN_YEARS = 5
TEST_MONTHS = 12
PURGE_DAYS = 1
HOLDOUT_START = pd.Timestamp("2025-09-01")  # last ~12 months of data (data ends 2026-09-01)

# Default technical feature set (the 5 evidence-backed Phase 3 features + volatility + calendar).
NUMERIC_FEATURES = [
    "PE_percentile", "RSI", "bear_market_flag", "RSI_overbought", "RSI_oversold_in_bear",
    "volatility_20d", "volatility_60d",
]
CATEGORICAL_FEATURES = ["month", "day_of_week"]  # one-hot encoded inside each fold by M3, not here
DEFAULT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _log(msg: str) -> None:
    print(msg, flush=True)


@dataclass(frozen=True)
class Fold:
    fold: int
    train_start: str
    train_end: str   # last date actually used for training (after purge)
    test_start: str
    test_end: str
    n_train: int
    n_test: int


def make_target(df: pd.DataFrame) -> pd.Series:
    """y_t = 1 if Close_{t+1} > Close_t. NaN on the last row (no next day known)."""
    nxt = df["Close"].shift(-1)
    y = (nxt > df["Close"]).astype(float)
    y[nxt.isna()] = np.nan
    return y


def load_dataset(
    path: str = FEATURES_PATH,
    features: list[str] | None = None,
    extra_features: pd.DataFrame | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load features, attach the target, merge optional extra (e.g. news) columns on Date, and
    drop rows that cannot be used: warm-up NaNs in the chosen features, and the final row
    (no target). Returns a Date-sorted frame with columns: Date, Close, y, <features>.
    """
    features = list(features or DEFAULT_FEATURES)
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    if df["Date"].duplicated().any():
        raise ValueError("duplicate dates in feature file")

    df["y"] = make_target(df)
    # direction of day t's own move (Close_t > Close_{t-1}); known at close of t. Only used by the
    # "yesterday repeats" baseline, never as a model feature. Computed BEFORE warm-up rows are dropped.
    df["last_dir"] = (df["Close"] > df["Close"].shift(1)).astype(float)
    df.loc[df["Close"].shift(1).isna(), "last_dir"] = np.nan

    if extra_features is not None:
        ef = extra_features.copy()
        ef["Date"] = pd.to_datetime(ef["Date"])
        df = df.merge(ef, on="Date", how="left", validate="one_to_one")

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"feature columns not found: {missing}")

    n0 = len(df)
    no_target = df["y"].isna()
    warmup = df[features].isna().any(axis=1) & ~no_target
    if verbose:
        per_col = df.loc[warmup, features].isna().sum()
        per_col = per_col[per_col > 0].to_dict()
        wd = df.loc[warmup, "Date"]
        _log(f"[load] {n0} rows read. Dropping {int(no_target.sum())} row(s) with no next-day target "
             f"and {int(warmup.sum())} warm-up/NaN row(s) "
             f"({wd.min().date() if len(wd) else '-'} .. {wd.max().date() if len(wd) else '-'}); "
             f"NaN counts by feature among dropped rows: {per_col}. No imputation.")
    df = df[~(no_target | warmup)].reset_index(drop=True)
    df["y"] = df["y"].astype(int)
    df["last_dir"] = df["last_dir"].fillna(0).astype(int)
    return df[["Date", "Close", "y", "last_dir"] + features]


def split_holdout(df: pd.DataFrame, confirm_final_evaluation: bool = False):
    """
    Returns (development_df, holdout_df). development_df is everything before HOLDOUT_START
    with the last PURGE_DAYS rows removed (their labels reach into the holdout).

    The holdout is returned EMPTY unless confirm_final_evaluation=True, so no module can use
    it by accident during development. It must be evaluated exactly once, at the very end.
    """
    dev = df[df["Date"] < HOLDOUT_START]
    dev = dev.iloc[: len(dev) - PURGE_DAYS] if PURGE_DAYS else dev
    hold = df[df["Date"] >= HOLDOUT_START] if confirm_final_evaluation else df.iloc[0:0]
    return dev.reset_index(drop=True), hold.reset_index(drop=True)


def walk_forward_folds(df: pd.DataFrame) -> list[tuple[Fold, np.ndarray, np.ndarray]]:
    """
    Expanding-window folds on the DEVELOPMENT region (everything before HOLDOUT_START).
    Returns [(Fold, train_idx, test_idx)], indices into `df`.
    """
    dates = df["Date"]
    first = dates.min()
    earliest_test_start = first + pd.DateOffset(years=MIN_TRAIN_YEARS)

    # anchor test blocks backward from the holdout boundary so each block is a full 12 months
    starts = []
    s = HOLDOUT_START - pd.DateOffset(months=TEST_MONTHS)
    while s >= earliest_test_start:
        starts.append(s)
        s = s - pd.DateOffset(months=TEST_MONTHS)
    starts = sorted(starts)

    out = []
    for k, ts in enumerate(starts, start=1):
        te = ts + pd.DateOffset(months=TEST_MONTHS)
        test_mask = (dates >= ts) & (dates < te)
        train_all = np.flatnonzero((dates < ts).to_numpy())
        train_idx = train_all[: len(train_all) - PURGE_DAYS] if PURGE_DAYS else train_all
        test_idx = np.flatnonzero(test_mask.to_numpy())
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        f = Fold(
            fold=k,
            train_start=str(dates.iloc[train_idx[0]].date()),
            train_end=str(dates.iloc[train_idx[-1]].date()),
            test_start=str(dates.iloc[test_idx[0]].date()),
            test_end=str(dates.iloc[test_idx[-1]].date()),
            n_train=len(train_idx),
            n_test=len(test_idx),
        )
        out.append((f, train_idx, test_idx))
    return out


def fold_table(folds) -> pd.DataFrame:
    return pd.DataFrame([asdict(f) for f, _, _ in folds])


def save_fold_log(folds, dev_rows: int, path: Path = OUT_DIR / "folds.json") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": SEED, "min_train_years": MIN_TRAIN_YEARS, "test_months": TEST_MONTHS,
        "purge_days": PURGE_DAYS, "holdout_start": str(HOLDOUT_START.date()),
        "development_rows": dev_rows, "folds": [asdict(f) for f, _, _ in folds],
    }
    path.write_text(json.dumps(payload, indent=2))


# --------------------------------------------------------------------------- self-test
def _self_test() -> None:
    _log(f"SEED={SEED}  MIN_TRAIN_YEARS={MIN_TRAIN_YEARS}  TEST_MONTHS={TEST_MONTHS}  "
         f"PURGE_DAYS={PURGE_DAYS}  HOLDOUT_START={HOLDOUT_START.date()}\n")
    df = load_dataset()
    dev, hold_locked = split_holdout(df)
    folds = walk_forward_folds(dev)
    tbl = fold_table(folds)
    _log("\nFold table:")
    _log(tbl.to_string(index=False))
    _log(f"\ndevelopment rows={len(dev)} ({dev.Date.min().date()}..{dev.Date.max().date()}), "
         f"locked holdout rows (hidden)={int((df.Date >= HOLDOUT_START).sum())}")
    save_fold_log(folds, len(dev))

    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append(ok)
        _log(f"  [{'PASS' if ok else 'FAIL'}] {name}")

    _log("\nSelf-test:")
    check("at least one fold produced", len(folds) > 0)
    check("holdout returned empty unless explicitly confirmed", len(hold_locked) == 0)
    _, hold_open = split_holdout(df, confirm_final_evaluation=True)
    check("holdout returned when confirmed, all dates >= HOLDOUT_START",
          len(hold_open) > 0 and (hold_open.Date >= HOLDOUT_START).all())
    check("development region has no date >= HOLDOUT_START", (dev.Date < HOLDOUT_START).all())

    ok_order = ok_gap = ok_purge = ok_exp = ok_full = True
    prev_test_end = None
    prev_train_n = 0
    for f, tr, te in folds:
        d_tr, d_te = dev.Date.iloc[tr], dev.Date.iloc[te]
        ok_order &= d_tr.max() < d_te.min()
        ok_gap &= len(set(tr) & set(te)) == 0
        # purge: the row just before the test block must NOT be in train
        first_test_pos = te[0]
        ok_purge &= (first_test_pos - 1) not in set(tr) if PURGE_DAYS else True
        ok_exp &= len(tr) > prev_train_n and tr[0] == 0
        prev_train_n = len(tr)
        if prev_test_end is not None:
            ok_full &= d_te.min() > prev_test_end  # test blocks are disjoint, in time order
        prev_test_end = d_te.max()
    check("every fold: all train dates strictly before all test dates", ok_order)
    check("every fold: train/test indices disjoint", ok_gap)
    check(f"every fold: last {PURGE_DAYS} pre-test row(s) purged from train", ok_purge)
    check("train window expands each fold and always starts at the first usable row", ok_exp)
    check("test blocks are disjoint and strictly increasing in time", ok_full)

    first_train_years = (pd.Timestamp(folds[0][0].test_start) - pd.Timestamp(folds[0][0].train_start)).days / 365.25
    check(f"first fold has >= {MIN_TRAIN_YEARS}y of training history ({first_train_years:.2f}y)",
          first_train_years >= MIN_TRAIN_YEARS - 0.01)
    check("last test block ends before the holdout", pd.Timestamp(folds[-1][0].test_end) < HOLDOUT_START)

    # target alignment recomputed independently from raw Close
    raw = pd.read_csv("data/clean_sensex_data.csv", parse_dates=["Date"]).set_index("Date")["Close"]
    nxt = raw.shift(-1)
    sample = dev.sample(500, random_state=SEED)
    expect = (nxt.loc[sample.Date].to_numpy() > raw.loc[sample.Date].to_numpy()).astype(int)
    check("target matches independent recomputation from raw Close (500 random rows)",
          bool((sample.y.to_numpy() == expect).all()))
    check("no NaN left in any feature column", not dev.isna().any().any())
    base = dev.y.mean()
    _log(f"\n  (info) development-region up-rate = {base:.4f}")

    # proves the 'news columns can be joined later' path works without touching the splitter
    news = pd.DataFrame({"Date": dev.Date.iloc[300:], "news_sentiment_score": 0.0})
    df_n = load_dataset(features=DEFAULT_FEATURES + ["news_sentiment_score"], extra_features=news, verbose=False)
    dev_n, _ = split_holdout(df_n)
    folds_n = walk_forward_folds(dev_n)
    check("joining an extra feature column works; rows without it are dropped, folds still valid "
          f"({len(folds_n)} folds vs {len(folds)})", 0 < len(folds_n) and len(dev_n) < len(dev))

    _log(f"\n{sum(checks)}/{len(checks)} checks passed")
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    _self_test()
