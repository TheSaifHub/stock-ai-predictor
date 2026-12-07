import logging
import os
from datetime import time
from pathlib import Path
from threading import Lock
from time import monotonic

import numpy as np
import pandas as pd
import yfinance as yf


ROOT = Path(__file__).resolve().parents[1]
CSV = Path(os.getenv("SENSEX_CSV_PATH", ROOT / "data/clean_sensex_data.csv"))
CACHE_SECONDS = int(os.getenv("SENSEX_CACHE_SECONDS", "1800"))
OHLC = ["Open", "High", "Low", "Close"]
_cache = {}
_locks = {period: Lock() for period in ("3mo", "5y")}


def market_data(period, *, fresh=False):
    with _locks[period]:
        cached = _cache.get(period)
        if not fresh and cached and monotonic() < cached[0]:
            return cached[1]
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        try:
            data = yf.Ticker("^BSESN").history(
                period=period, interval="1d", auto_adjust=False, timeout=10, raise_errors=True
            )[OHLC].copy()
            if data.index.tz is not None:
                data.index = data.index.tz_convert("Asia/Kolkata").tz_localize(None)
            today = now.tz_localize(None).normalize()
            data = data.loc[data.index <= today]
            if now.time() < time(15, 30):
                data = data.loc[data.index < today]
            data = data.sort_index()
            if (len(data) < 21 or not data.index.is_unique
                    or not np.isfinite(data).all().all() or (data <= 0).any().any()):
                raise ValueError("Incomplete OHLC history")
            stale = False
        except Exception as exc:
            logging.getLogger(__name__).warning("SENSEX fetch failed: %s", exc)
            data = pd.read_csv(CSV, usecols=["Date", *OHLC], parse_dates=["Date"],
                               index_col="Date").sort_index()
            stale = True
        if period == "3mo":
            data = data.tail(60)
        else:
            data = data.loc[data.index >= data.index.max() - pd.DateOffset(years=5)]
        result = data, stale
        _cache[period] = monotonic() + CACHE_SECONDS, result
        return result
