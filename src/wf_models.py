"""
Phase 4, M2 + M3: naive baselines and three models, evaluated fold by fold.

WHY
---
A model only means something relative to the dumbest strategies that need no learning.
Both naive baselines are therefore computed in EVERY fold with exactly the same rows:
  * base_rate        : always predict the majority class of that fold's TRAINING data
                       (constant score, so its ROC-AUC is 0.5 by construction)
  * yesterday_repeats: predict that tomorrow moves the same way as today (score = 0/1)
Train AND test accuracy are reported for everything so overfitting is visible: a big
train-minus-test gap is the Session 1 Random Forest failure signature (100% train, ~52% test).

NO hyperparameter tuning in v1. Every model uses the fixed, documented defaults below.
(If tuning is ever added it must happen inside each fold's training data only.)

Feature input: any DataFrame from wf_splits.load_dataset(features=[...]). Numeric columns are
passed through (scaled for LR only); string columns are one-hot encoded, with encoders fit on
each fold's training rows only. News columns can be added later with no change here.

Run: venv/Scripts/python.exe src/wf_models.py
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import wf_splits as ws

SEED = ws.SEED

# ---- fixed defaults (documented in DECISIONS.md D24) ------------------------------------------
MODEL_CONFIG = {
    "logistic_regression": dict(C=1.0, penalty="l2", solver="lbfgs", max_iter=2000, random_state=SEED),
    "random_forest": dict(n_estimators=300, max_depth=4, min_samples_leaf=50, max_features="sqrt",
                          random_state=SEED, n_jobs=1),
    "lightgbm": dict(n_estimators=200, learning_rate=0.03, max_depth=3, num_leaves=8,
                     min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                     reg_lambda=1.0, random_state=SEED, n_jobs=1, verbose=-1),
}
MODELS = ["base_rate", "yesterday_repeats"] + list(MODEL_CONFIG)


def _preprocessor(features: list[str], scale: bool) -> ColumnTransformer:
    cat = [c for c in features if c in ws.CATEGORICAL_FEATURES or c not in ws.NUMERIC_FEATURES and False]
    num = [c for c in features if c not in cat]
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("num", num_step, num), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
        remainder="drop",
    )


def _make_model(name: str, features: list[str]) -> Pipeline:
    cfg = MODEL_CONFIG[name]
    if name == "logistic_regression":
        clf, scale = LogisticRegression(**cfg), True
    elif name == "random_forest":
        clf, scale = RandomForestClassifier(**cfg), False
    else:
        clf, scale = LGBMClassifier(**cfg), False
    return Pipeline([("prep", _preprocessor(features, scale)), ("clf", clf)])


def _metrics(y, pred, score, prefix_extra=None) -> dict:
    """accuracy, ROC-AUC, per-class P/R/F1 (class 0 = down, class 1 = up)."""
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    auc = roc_auc_score(y, score) if len(set(y)) == 2 else np.nan
    return dict(acc=accuracy_score(y, pred), auc=auc,
                p_down=p[0], r_down=r[0], f1_down=f[0], p_up=p[1], r_up=r[1], f1_up=f[1])


def evaluate_fold(dev: pd.DataFrame, train_idx, test_idx, features: list[str]) -> list[dict]:
    tr, te = dev.iloc[train_idx], dev.iloc[test_idx]
    ytr, yte = tr["y"].to_numpy(), te["y"].to_numpy()
    rows = []

    def add(model, split, y, pred, score):
        rows.append(dict(model=model, split=split, **_metrics(y, pred, score)))

    # baselines -- same rows as the models
    maj = int(ytr.mean() >= 0.5)
    for split, d, y in (("train", tr, ytr), ("test", te, yte)):
        add("base_rate", split, y, np.full(len(y), maj), np.full(len(y), 0.5))
        ld = d["last_dir"].to_numpy()
        add("yesterday_repeats", split, y, ld, ld.astype(float))

    for name in MODEL_CONFIG:
        m = _make_model(name, features)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(tr[features], ytr)
            for split, d, y in (("train", tr, ytr), ("test", te, yte)):
                s = m.predict_proba(d[features])[:, 1]
                add(name, split, y, (s >= 0.5).astype(int), s)
    return rows


def run_walk_forward(features: list[str] | None = None, extra_features=None) -> tuple[pd.DataFrame, list]:
    features = list(features or ws.DEFAULT_FEATURES)
    df = ws.load_dataset(features=features, extra_features=extra_features)
    dev, _holdout_locked = ws.split_holdout(df)  # holdout intentionally NOT requested
    folds = ws.walk_forward_folds(dev)
    out = []
    for f, tr, te in folds:
        for r in evaluate_fold(dev, tr, te, features):
            out.append(dict(fold=f.fold, test_start=f.test_start, test_end=f.test_end,
                            n_train=f.n_train, n_test=f.n_test, up_rate_test=float(dev.iloc[te]["y"].mean()), **r))
    return pd.DataFrame(out), folds


def summarize(res: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    te = res[res.split == "test"]
    tr = res[res.split == "train"]
    acc = te.pivot(index="fold", columns="model", values="acc")[MODELS]
    auc = te.pivot(index="fold", columns="model", values="auc")[MODELS]
    tracc = tr.pivot(index="fold", columns="model", values="acc")[MODELS]
    return acc, auc, tracc


def _table(acc, auc, meta) -> pd.DataFrame:
    short = {"base_rate": "BASE", "yesterday_repeats": "YDAY", "logistic_regression": "LR",
             "random_forest": "RF", "lightgbm": "LGBM"}
    t = pd.DataFrame({"fold": acc.index, "test_period": meta.loc[acc.index, "period"].to_numpy()})
    for m in MODELS:
        t[f"{short[m]}_acc"] = (acc[m].to_numpy() * 100).round(1)
    for m in MODELS[1:]:
        t[f"{short[m]}_auc"] = auc[m].to_numpy().round(3)
    base = acc["base_rate"].to_numpy()
    summ = {"fold": "mean", "test_period": ""}
    summ2 = {"fold": "std", "test_period": ""}
    summ3 = {"fold": "beats BASE", "test_period": ""}
    summ4 = {"fold": "AUC>0.5", "test_period": ""}
    for m in MODELS:
        summ[f"{short[m]}_acc"] = round(acc[m].mean() * 100, 1)
        summ2[f"{short[m]}_acc"] = round(acc[m].std() * 100, 1)
        summ3[f"{short[m]}_acc"] = "-" if m == "base_rate" else f"{int((acc[m].to_numpy() > base).sum())}/{len(acc)}"
    for m in MODELS[1:]:
        summ[f"{short[m]}_auc"] = round(auc[m].mean(), 3)
        summ2[f"{short[m]}_auc"] = round(auc[m].std(), 3)
        summ4[f"{short[m]}_auc"] = f"{int((auc[m] > 0.5).sum())}/{len(auc)}"
    return pd.concat([t, pd.DataFrame([summ, summ2, summ3, summ4])], ignore_index=True).fillna("")


def main() -> None:
    ws.OUT_DIR.mkdir(parents=True, exist_ok=True)
    res, folds = run_walk_forward()
    meta = pd.DataFrame([dict(fold=f.fold, period=f"{f.test_start[:7]}..{f.test_end[:7]}") for f, _, _ in folds]).set_index("fold")
    acc, auc, tracc = summarize(res)

    res.to_csv(ws.OUT_DIR / "fold_metrics_long.csv", index=False)
    res[res.split == "test"][["fold", "model", "acc", "auc", "p_down", "r_down", "f1_down", "p_up", "r_up", "f1_up"]] \
        .to_csv(ws.OUT_DIR / "per_class_prf_test.csv", index=False)
    (ws.OUT_DIR / "model_config.json").write_text(json.dumps(
        {"seed": SEED, "features": ws.DEFAULT_FEATURES, "models": MODEL_CONFIG}, indent=2))

    t = _table(acc, auc, meta)
    t.to_csv(ws.OUT_DIR / "fold_table_test.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n=== TEST accuracy (%) and ROC-AUC per fold (walk-forward, holdout untouched) ===")
    print(t.to_string(index=False))

    gap = pd.DataFrame({m: (tracc[m] - acc[m]) * 100 for m in MODELS})
    tr_tab = pd.DataFrame({"fold": tracc.index})
    for m in MODELS:
        tr_tab[f"{m[:6]}_train"] = (tracc[m].to_numpy() * 100).round(1)
    mean_row = {"fold": "mean"} | {f"{m[:6]}_train": round(tracc[m].mean() * 100, 1) for m in MODELS}
    tr_tab = pd.concat([tr_tab, pd.DataFrame([mean_row])], ignore_index=True)
    tr_tab.to_csv(ws.OUT_DIR / "fold_table_train_acc.csv", index=False)
    print("\n=== TRAIN accuracy (%) per fold ===")
    print(tr_tab.to_string(index=False))
    print("\nmean (train - test) accuracy gap, percentage points:")
    print(gap.mean().round(2).to_string())


if __name__ == "__main__":
    main()
