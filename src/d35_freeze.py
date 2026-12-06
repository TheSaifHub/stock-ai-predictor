import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

import wf_models as models
import wf_splits as splits

matplotlib.use("Agg")
from matplotlib import pyplot as plt


PRICE = ["ret_1d", "volatility_20d"]
REDUCED = PRICE + ["PE_percentile"]


def development():
    boundary = splits.HOLDOUT_START.date().isoformat()
    with open(splits.FEATURES_PATH, encoding="utf-8-sig") as source:
        header = source.readline()
        rows = []
        for line in source:
            day = line.partition(",")[0]
            if day >= boundary:
                break
            if day >= "2000-03-30":
                rows.append(line)
    from io import StringIO
    frame = pd.read_csv(StringIO(header + "".join(rows)), parse_dates=["Date"])
    assert frame.Date.is_monotonic_increasing and frame.Date.is_unique
    frame = frame.rename(columns={"Change": "ret_1d"})
    frame["next_date"] = frame.Date.shift(-1)
    frame["return_next"] = frame.Close.shift(-1) / frame.Close - 1
    frame["y"] = splits.make_target(frame)
    frame = frame.iloc[:-1].copy()
    assert frame[REDUCED + ["y", "return_next"]].notna().all().all()
    return frame


def evaluation(frame):
    folds = splits.walk_forward_folds(frame)
    original = json.loads((splits.OUT_DIR / "folds.json").read_text())
    assert splits.fold_table(folds).to_dict("records") == original["folds"]
    parts = []
    for fold, train, test in folds:
        training, testing = frame.iloc[train], frame.iloc[test]
        part = testing[["Date", "next_date", "return_next", "y"]].copy()
        part["fold"] = fold.fold
        part["base_rate"] = training.y.mean()
        for name, features in [("price", PRICE), ("reduced", REDUCED)]:
            model = models._make_model("logistic_regression", features)
            model.fit(training[features], training.y)
            part[name] = model.predict_proba(testing[features])[:, 1]
        parts.append(part)
    pooled = pd.concat(parts, ignore_index=True)
    previous = pd.read_csv(splits.OUT_DIR / "oof_probabilities_all_models.csv", parse_dates=["Date"])
    assert pooled.Date.equals(previous.Date)
    np.testing.assert_allclose(pooled.reduced, previous.LR_reduced, atol=1e-8)
    np.testing.assert_allclose(pooled.base_rate, previous.base_rate)
    return pooled


def economics(pooled):
    assert np.array_equal(pooled.next_date.iloc[:-1].values, pooled.Date.iloc[1:].values)
    dates = pd.DatetimeIndex([pooled.Date.iloc[0], *pooled.next_date])
    years = (dates[-1] - dates[0]).days / 365.2425
    figure, axis = plt.subplots(figsize=(8, 4))
    rows = []
    for name, position in [("Price-only LR", (pooled.price > pooled.base_rate).to_numpy(int)),
                           ("Buy and hold", np.ones(len(pooled), dtype=int))]:
        sides = np.abs(np.diff(position, prepend=0))
        sides[-1] += position[-1]
        for bps in (0, 5, 10):
            gross = (1 + position * pooled.return_next.to_numpy()) * (1 - bps / 10000) ** sides
            equity = np.r_[1, np.cumprod(gross)]
            returns = gross - 1
            volatility = np.std(returns, ddof=1) * np.sqrt(252)
            rows.append(dict(strategy=name, bps_per_side=bps, cagr=equity[-1] ** (1 / years) - 1,
                             volatility=volatility, sharpe=returns.mean() * 252 / volatility,
                             max_drawdown=(equity / np.maximum.accumulate(equity) - 1).min(),
                             trades=sides.sum()))
            if bps == 5:
                axis.plot(dates, equity, label=name, linewidth=1)
    axis.set(title="Development equity at 5 bps per side | Educational sanity check",
             xlabel="Realization date", ylabel="Wealth from 1 unit (log scale)", yscale="log")
    axis.legend()
    figure.tight_layout()
    figure.savefig(splits.OUT_DIR / "economic_check.png", dpi=150)
    plt.close(figure)
    return pd.DataFrame(rows)


def main():
    frame = development()
    pooled = evaluation(frame)
    base_loss = brier_score_loss(pooled.y, pooled.base_rate)
    metrics = []
    for name in ["base_rate", "price", "reduced"]:
        score = pooled[name]
        loss = brier_score_loss(pooled.y, score)
        metrics.append(dict(model=name, pooled_auc=roc_auc_score(pooled.y, score),
                            mean_fold_auc=np.mean([roc_auc_score(group.y, group[name])
                                                   for _, group in pooled.groupby("fold")]),
                            brier=loss, brier_skill=1-loss/base_loss,
                            accuracy=accuracy_score(pooled.y, score >= 0.5)))
    for filename, table in [("d35_dev_comparison", pd.DataFrame(metrics)),
                            ("economic_check", economics(pooled))]:
        table.to_csv(splits.OUT_DIR / (filename + ".csv"), index=False)
        print(table.round(6).to_string(index=False))
    model = models._make_model("logistic_regression", PRICE)
    model.fit(frame[PRICE], frame.y)
    joblib.dump(model, Path("models") / "sensex_model.joblib")
    print(len(frame), frame.Date.min(), frame.Date.max(), frame.next_date.max(), frame.y.mean())


if __name__ == "__main__":
    main()
