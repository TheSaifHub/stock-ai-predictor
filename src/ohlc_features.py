import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class LatestPriceFeatures(TransformerMixin, BaseEstimator):
    def fit(self, frame, target=None):
        return self

    def transform(self, frame):
        if len(frame) < 21:
            raise ValueError("Provide at least 21 consecutive daily OHLC rows, oldest first")
        if "Date" in frame:
            dates = pd.to_datetime(frame.Date)
            if not dates.is_monotonic_increasing or not dates.is_unique:
                raise ValueError("Dates must be strictly increasing")
        columns = ["Close"] if list(frame.columns) == ["Close"] else ["Open", "High", "Low", "Close"]
        prices = frame[columns].tail(21).astype(float)
        if not np.isfinite(prices).all().all() or (prices <= 0).any().any():
            raise ValueError("OHLC prices must be finite and positive")
        changes = prices.Close.pct_change().dropna()
        return pd.DataFrame({"ret_1d": [round(float(changes.iloc[-1] * 100), 2)],
                             "volatility_20d": [changes.std() * np.sqrt(252) * 100]})
