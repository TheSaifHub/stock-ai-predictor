"""
Phase 4, M4: calibration + sharpness of out-of-fold probabilities.

WHY
---
The app will show a probability. Two separate questions decide whether it is honest and useful:
  * CALIBRATION - when the model says 60%, does "up" happen ~60% of the time?  (reliability curve,
    Brier score, expected calibration error)
  * SHARPNESS   - does the model ever say anything other than ~54%? A model that always outputs the
    base rate is perfectly "calibrated" and useless. The histogram of predicted probabilities and
    the Brier SKILL score (vs. always predicting the training up-rate) expose that.

Probabilities are pooled across all 20 walk-forward test blocks (each prediction made by a model
trained only on earlier data). Holdout untouched. Fixed defaults from wf_models (no tuning).

Run: PYTHONPATH=src venv/Scripts/python.exe src/wf_calibration.py
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss

import wf_splits as ws
import wf_models as wm

N_BINS = 10  # equal-FREQUENCY bins: predictions cluster near 0.5, equal-width bins would be nearly empty
COLORS = {"logistic_regression": "#257de0", "random_forest": "#f47230", "lightgbm": "#00b894"}  # validated slots 1-3
LABEL = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "lightgbm": "LightGBM"}


def collect_oof(features=None) -> pd.DataFrame:
    features = list(features or ws.DEFAULT_FEATURES)
    df = ws.load_dataset(features=features, verbose=False)
    dev, _ = ws.split_holdout(df)  # holdout intentionally not requested
    rows = []
    for f, tr_i, te_i in ws.walk_forward_folds(dev):
        tr, te = dev.iloc[tr_i], dev.iloc[te_i]
        base_p = float(tr["y"].mean())  # base-rate "probability model": the training up-rate
        part = pd.DataFrame({"fold": f.fold, "Date": te["Date"].to_numpy(), "y": te["y"].to_numpy(), "base_rate": base_p})
        for name in wm.MODEL_CONFIG:
            m = wm._make_model(name, features)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(tr[features], tr["y"])
                part[name] = m.predict_proba(te[features])[:, 1]
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins=N_BINS) -> pd.DataFrame:
    b = pd.qcut(pd.Series(p), q=n_bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "bin": b}).groupby("bin", observed=True)
    t = g.agg(n=("y", "size"), mean_pred=("p", "mean"), observed_up=("y", "mean")).reset_index(drop=True)
    t["se"] = np.sqrt(t.observed_up * (1 - t.observed_up) / t.n)  # binomial sampling noise of each bin
    return t


def ece(t: pd.DataFrame) -> float:
    return float((t.n * (t.mean_pred - t.observed_up).abs()).sum() / t.n.sum())


def main() -> None:
    oof = collect_oof()
    y = oof["y"].to_numpy()
    n = len(oof)
    oof.to_csv(ws.OUT_DIR / "oof_probabilities.csv", index=False)
    brier_base = brier_score_loss(y, oof["base_rate"])

    rows, tables = [], {}
    for name in ["base_rate"] + list(wm.MODEL_CONFIG):
        p = oof[name].to_numpy()
        t = reliability_table(y, p) if name != "base_rate" else None
        br = brier_score_loss(y, p)
        per_fold_brier = oof.groupby("fold").apply(lambda g: brier_score_loss(g.y, g[name]), include_groups=False)
        rows.append(dict(
            model=name, n=n, brier=round(br, 5), brier_skill_vs_base=round(1 - br / brier_base, 5),
            ece=round(ece(t), 4) if t is not None else np.nan,
            pred_mean=round(p.mean(), 4), pred_std=round(p.std(), 4),
            pred_p05=round(np.percentile(p, 5), 3), pred_p95=round(np.percentile(p, 95), 3),
            pct_outside_45_65=round(float(((p < .45) | (p > .65)).mean() * 100), 1),
            pct_ge_60_or_le_40=round(float(((p >= .60) | (p <= .40)).mean() * 100), 1),
            brier_better_than_base_folds=f"{int((per_fold_brier < oof.groupby('fold').apply(lambda g: brier_score_loss(g.y, g['base_rate']), include_groups=False)).sum())}/20" if name != "base_rate" else "-",
        ))
        if t is not None:
            tables[name] = t
            t.assign(model=name).to_csv(ws.OUT_DIR / f"reliability_{name}.csv", index=False)
    summ = pd.DataFrame(rows)
    summ.to_csv(ws.OUT_DIR / "calibration_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"Pooled out-of-fold predictions: n={n} (20 test blocks); realised up-rate={y.mean():.4f}")
    print(summ.to_string(index=False))
    for name, t in tables.items():
        print(f"\nReliability ({LABEL[name]}), equal-frequency bins:")
        print(t.round(4).to_string(index=False))

    # ---------------- figure: reliability (top) + sharpness (bottom) ----------------
    ink, grid = "#1a1a1a", "#d9d9d9"
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6), facecolor="white")
    for j, name in enumerate(wm.MODEL_CONFIG):
        t, c, p = tables[name], COLORS[name], oof[name].to_numpy()
        ax = axes[0, j]
        lo, hi = 0.30, 0.75
        ax.plot([lo, hi], [lo, hi], color="#8a8a8a", lw=1, ls="--")
        ax.text(0.665, 0.700, "perfect", color="#6b6b6b", fontsize=8, rotation=38, ha="center")
        ax.errorbar(t.mean_pred, t.observed_up, yerr=1.96 * t.se, fmt="none", ecolor=c, elinewidth=1.2, capsize=2, alpha=.6)
        ax.plot(t.mean_pred, t.observed_up, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.axhline(y.mean(), color="#8a8a8a", lw=.8, ls=":")
        ax.text(hi - .005, lo + .012, f"dotted: realised up-rate {y.mean():.3f}", color="#6b6b6b", fontsize=8, ha="right")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(f"{LABEL[name]}\nBrier {summ.set_index('model').loc[name,'brier']:.4f} · ECE {summ.set_index('model').loc[name,'ece']:.3f}",
                     fontsize=10, color=ink, loc="left")
        ax.set_xlabel("mean predicted P(up) in bin", fontsize=9, color=ink)
        if j == 0: ax.set_ylabel("observed share of up days (bars: 95% sampling noise)", fontsize=9, color=ink)
        ax = axes[1, j]
        ax.hist(p, bins=np.linspace(0.25, 0.80, 56), color=c, edgecolor="white", linewidth=.6)
        ax.axvline(y.mean(), color="#6b6b6b", lw=1, ls=":")
        ax.set_xlim(0.25, 0.80)
        s = summ.set_index("model").loc[name]
        ax.set_title(f"Spread: std {s.pred_std:.3f}; 5–95% range {s.pred_p05:.2f}–{s.pred_p95:.2f}", fontsize=9.5, color=ink, loc="left")
        ax.set_xlabel("predicted P(up)  (dotted line = realised up-rate)", fontsize=9, color=ink)
        if j == 0: ax.set_ylabel("number of test days", fontsize=9, color=ink)
    for ax in axes.ravel():
        ax.grid(color=grid, lw=.5); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#9a9a9a")
        ax.tick_params(colors=ink, labelsize=8)
    fig.suptitle("Calibration and sharpness of walk-forward predictions, pooled over 20 test blocks (2005-09 to 2025-08, holdout excluded)",
                 fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(ws.OUT_DIR / "calibration_reliability_sharpness.png", dpi=140, facecolor="white")
    print("\nsaved results/phase4/calibration_reliability_sharpness.png")


if __name__ == "__main__":
    main()
