import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import FunctionTransformer

import wf_ci as ci
import wf_models as models
import wf_splits as splits


NEWS = ["mean_sentiment", "headline_share", "has_news"]
MODELS = {"LR": "logistic_regression", "RF": "random_forest"}


def fill_sentiment(frame):
    assert frame.mean_sentiment.isna().equals(frame.has_news.eq(0))
    return frame.assign(mean_sentiment=frame.mean_sentiment.fillna(0))


def compare():
    raw = splits.load_dataset(features=["Change", *ci.REDUCED[1:]], verbose=False)
    development, locked = splits.split_holdout(raw)
    assert locked.empty
    frame = development.set_index("Date").sort_index().loc["2008-01-01":"2021-08-31"]
    frame = frame.rename(columns={"Change": "ret_1d"})
    news = pd.read_csv("data/news_features.csv", parse_dates=["Date"]).set_index("Date")
    frame = frame.join(news[NEWS], validate="one_to_one")
    assert frame.has_news.isin([0, 1]).all() and frame.headline_share.notna().all()
    folds = splits.walk_forward_folds(frame.reset_index())
    assert len(folds) == 8
    metrics, coefficients, predictions = [], [], []
    for fold, train, test in folds:
        first = pd.Timestamp(year=2012 + fold.fold, month=9, day=1)
        expected = development.Date.between(first, first + pd.DateOffset(years=1), inclusive="left")
        assert frame.index[test].equals(pd.Index(development.loc[expected, "Date"]))
        training, testing = frame.iloc[train], frame.iloc[test]
        result = testing[["y"]].assign(base=training.y.mean())
        for label, model_name in MODELS.items():
            record = dict(fold=fold.fold, start=fold.test_start, end=fold.test_end,
                          n=len(test), news_pct=100 * testing.has_news.mean(), model=label)
            for arm, features in [("A", ci.REDUCED), ("B", ci.REDUCED + NEWS)]:
                fit_data, test_data = training[features], testing[features]
                assert fit_data.index.equals(training.y.index) and test_data.index.equals(result.index)
                model = models._make_model(model_name, features)
                if arm == "B":
                    model.steps.insert(0, ("fill", FunctionTransformer(fill_sentiment)))
                model.fit(fit_data, training.y)
                scores = model.predict_proba(test_data)[:, 1]
                result[label + arm] = scores
                record["auc_" + arm] = roc_auc_score(testing.y, scores)
                record["brier_" + arm] = brier_score_loss(testing.y, scores)
                if label == "LR" and arm == "B":
                    weights = dict(zip(features, model.named_steps["clf"].coef_[0]))
                    coefficients.append({"fold": fold.fold, **{key: weights[key] for key in NEWS}})
            record["delta_auc"] = record["auc_B"] - record["auc_A"]
            metrics.append(record)
        predictions.append(result)
    return pd.concat(predictions), pd.DataFrame(metrics), pd.DataFrame(coefficients)


def pooled(predictions):
    assert predictions.index.is_unique and predictions.index.is_monotonic_increasing
    outcomes = predictions.y.to_numpy()
    baseline = predictions.base.to_numpy()
    scores = {label + arm: predictions[label + arm].to_numpy() for label in MODELS for arm in "AB"}

    def differences(indices):
        stats = ci.stats(outcomes[indices], {key: values[indices] for key, values in scores.items()},
                         baseline[indices])
        return [[stats[label + "B", metric] - stats[label + "A", metric]
                 for metric in ("auc", "bss")] for label in MODELS]

    rng = np.random.default_rng(ci.SEED)
    observed = differences(slice(None))
    draws = [differences(ci.block_indices(len(outcomes), ci.BLOCK, rng)) for _ in range(ci.B)]
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    rows = []
    for index, label in enumerate(MODELS):
        rows.append(dict(model=label, auc=observed[index][0], auc_lo=low[index, 0],
                         auc_hi=high[index, 0], skill=observed[index][1], skill_lo=low[index, 1],
                         skill_hi=high[index, 1], helps=low[index, 0] > 0 and observed[index][1] >= 0))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    predictions, metrics, coefficients = compare()
    for name, table in [("folds", metrics), ("coefficients", coefficients), ("pooled", pooled(predictions))]:
        table.to_csv(splits.OUT_DIR / f"d34_{name}.csv", index=False)
        print(table.round(5).to_string(index=False))
