from pathlib import Path
from functools import lru_cache
import sys

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def load_model():
    if __package__:
        from . import ohlc_features
        sys.modules.setdefault("ohlc_features", ohlc_features)
    return joblib.load(ROOT / "models/sensex_model.joblib")


def predict(frame):
    model = load_model()
    probability = model.predict_proba(frame)[0, 1]
    values = model[:-1].transform(frame)[0]
    labels = ["Latest daily price return", "Volatility over the last 20 daily returns"]
    effects = values * model.named_steps["clf"].coef_[0]
    factors = [{"factor": labels[index], "log_odds_contribution": float(effects[index]),
                "effect": "raises" if effects[index] > 0 else "lowers" if effects[index] < 0 else "unchanged"}
               for index in np.argsort(-abs(effects))]
    return {"probability_up": float(probability), "top_factors": factors, **model.display_metrics}


def self_test():
    fixture = np.load(ROOT / "results/phase4/d37_replay.npz", allow_pickle=False)
    actual = [predict(pd.DataFrame(window, columns=["Open", "High", "Low", "Close"]))["probability_up"]
              for window in fixture["windows"]]
    np.testing.assert_array_equal(actual, fixture["probabilities"])
    print(f"PASS: {len(actual)} saved holdout probabilities reproduced exactly from 21 OHLC rows each.")


if __name__ == "__main__":
    self_test()
