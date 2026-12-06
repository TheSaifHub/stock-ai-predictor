import argparse
import csv
from datetime import datetime, timezone
from itertools import takewhile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

import d35_freeze as freeze
import wf_ci as bootstrap
import wf_splits as splits
from ohlc_features import LatestPriceFeatures


OUT = splits.OUT_DIR
MODEL = Path("models/sensex_model.joblib")
BOUNDARY = splits.HOLDOUT_START.date().isoformat()


def prices(dev_only):
    with open(splits.FEATURES_PATH, encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        if dev_only:
            rows = takewhile(lambda row: row["Date"] < BOUNDARY, rows)
        columns = ["Date", "Open", "High", "Low", "Close", "Change", "volatility_20d"]
        frame = pd.DataFrame(({key: row[key] for key in columns} for row in rows))
    return frame.set_index(pd.to_datetime(frame.pop("Date"))).apply(pd.to_numeric)


def economic_check(scores, prices, prefix):
    intervals = pd.DataFrame({"entry": prices.Open.shift(-1), "exit": prices.Open.shift(-2),
                              "start": prices.index.to_series().shift(-1),
                              "end": prices.index.to_series().shift(-2)}).loc[scores.index].dropna()
    returns = (intervals.exit / intervals.entry - 1).to_numpy()
    invested = scores.loc[intervals.index].to_numpy(dtype=float)
    exposure = invested.mean()
    years = (intervals.end.iloc[-1] - intervals.start.iloc[0]).days / 365.2425
    rows = []
    for label, weight in [("LR", invested), ("Hold", np.ones_like(invested)),
                          ("Matched", np.full_like(invested, exposure))]:
        gross = 1 + weight * returns
        drift = weight * (1 + returns) / gross
        prior = np.r_[0, drift[:-1]]
        trades = np.abs(weight - prior)
        for cost in [0, 5, 10]:
            rate = cost / 10000
            factor = 1 - rate * trades / (1 + np.sign(weight - prior) * rate * weight)
            net = gross * factor
            net[-1] *= 1 - rate * drift[-1]
            equity = np.r_[1, net.cumprod()]
            vol = net.std(ddof=1) * np.sqrt(252)
            rows.append(dict(strategy=label, bps=cost, intervals=len(net), exposure=weight.mean(),
                             invested=(weight > 0).mean(), cagr=equity[-1]**(1/years)-1,
                             vol=vol, sharpe=(net-1).mean()*252/vol,
                             drawdown=(equity/np.maximum.accumulate(equity)-1).min()))
    sides = np.abs(np.diff(invested, prepend=0)).sum() + invested[-1]
    excess = np.log1p(invested * returns).sum() - np.log1p(returns).sum()
    # Self-financing all-in entries cost 1/(1+r), exits pay (1-r).
    breakeven = 10000 * np.tanh(excess / (sides-2)) if sides != 2 else np.nan
    table = pd.DataFrame(rows)
    table["break_even_bps_lr_vs_hold"] = breakeven
    table.to_csv(OUT / f"{prefix}_economic.csv", index=False)
    print(table.round(6).to_string(index=False))


def develop():
    frame = freeze.development()
    oof = freeze.evaluation(frame).set_index("Date")
    raw = prices(True)
    economic_check(oof.price > oof.base_rate, raw, "d36")
    model = joblib.load(MODEL)
    if "ohlc" not in model.named_steps:
        model = Pipeline([("ohlc", LatestPriceFeatures()), *model.steps])
    metrics = pd.read_csv(OUT / "d35_dev_comparison.csv").set_index("model").loc["price"]
    model.display_metrics = dict(training_base_rate=frame.y.mean(), dev_auc=metrics.pooled_auc,
                                 dev_accuracy=metrics.accuracy)
    assert np.isfinite(model.predict_proba(raw.tail(21))).all()
    joblib.dump(model, MODEL)


def open_once():
    opened = datetime.now(timezone.utc).isoformat()
    with (OUT / "d37_opened.txt").open("x") as log:
        log.write(opened)
    model = joblib.load(MODEL)
    raw = prices(False)
    target = splits.make_target(raw)
    days = raw.index[(raw.index >= BOUNDARY) & target.notna()]
    windows = np.stack([raw.iloc[index-20:index+1][["Open", "High", "Low", "Close"]].values
                        for index in raw.index.get_indexer(days)])
    probabilities = np.array([model.predict_proba(pd.DataFrame(window, columns=["Open","High","Low","Close"]))[0,1]
                              for window in windows])
    np.savez_compressed(OUT / "d37_replay.npz", windows=windows, probabilities=probabilities)
    reference = raw.loc[days, ["Change", "volatility_20d"]].rename(columns={"Change":"ret_1d"})
    discrepancy = np.max(abs(model[1:].predict_proba(reference)[:,1] - probabilities))
    print("Maximum difference from frozen CSV-feature probabilities:", discrepancy)
    outcomes = target.loc[days].to_numpy()
    rate = model.display_metrics["training_base_rate"]
    rng = np.random.default_rng(bootstrap.SEED)
    aucs = []
    for _ in range(bootstrap.B):
        indices = bootstrap.block_indices(len(days), bootstrap.BLOCK, rng)
        if np.unique(outcomes[indices]).size == 2:
            aucs.append(roc_auc_score(outcomes[indices], probabilities[indices]))
    print(opened, len(days), days.min(), days.max(), "AUC, CI, BSS, accuracy, majority accuracy",
          roc_auc_score(outcomes, probabilities), np.percentile(aucs, [2.5,97.5]),
          1-np.mean((probabilities-outcomes)**2)/np.mean((rate-outcomes)**2),
          ((probabilities >= .5)==outcomes).mean(), (outcomes==(rate>=.5)).mean())
    audit = pd.DataFrame({"p": probabilities, "y": outcomes}, index=days)
    audit.to_csv(OUT / "d37_predictions.csv")
    bins = np.minimum((probabilities*10).astype(int), 9)
    reliability = audit.groupby(bins).agg(count=("y","size"), mean_p=("p","mean"), up=("y","mean")).reindex(range(10))
    reliability["count"] = reliability["count"].fillna(0).astype(int)
    reliability.to_csv(OUT / "d37_reliability.csv")
    print(reliability)
    economic_check(audit.p > rate, raw, "d37")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["development", "open-once"])
    if parser.parse_args().phase == "development":
        develop()
    else:
        open_once()
