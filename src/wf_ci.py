"""
Phase 4, M5 (+ reduced set from D28): pooled out-of-fold predictions for 8 models, bootstrap CIs.

WHY a BLOCK bootstrap
---------------------
Daily market outcomes are not independent: volatility clusters, so neighbouring days share risk
and loss levels. An ordinary (iid) bootstrap treats 4,956 days as 4,956 independent draws and so
gives intervals that are too narrow. A moving-block bootstrap resamples runs of consecutive days,
which keeps that short-range dependence inside each block.

BLOCK LENGTH = 20 trading days (about one month). Reasons, checked in the printout below:
  * n^(1/3) rule of thumb for n = 4,956 is ~17 days; 20 is the nearest round figure above it.
  * |daily return| stays autocorrelated for weeks (volatility clustering), and volatility_20d is
    itself a 20-day window, so a month is the natural dependence horizon for this data.
  * the up/down outcome itself is nearly uncorrelated day to day, so longer blocks are not needed
    for it. We also show 1, 10 and 40-day blocks as a sensitivity check.
Pairing: every resample uses the SAME day indices for every model, so model comparisons are paired.

Run: PYTHONPATH=src venv/Scripts/python.exe src/wf_ci.py
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss, roc_auc_score

import wf_splits as ws
import wf_models as wm
import wf_calibration as wc

SEED = ws.SEED
B = 2000
BLOCK = 20
REDUCED = ["ret_1d", "volatility_20d", "PE_percentile"]  # pre-registered in D28 BEFORE running
ALL_FEATS = ws.DEFAULT_FEATURES + ["ret_1d"]

# label -> (feature list, model name or None for the YDAY rule)
SPECS = {
    "YDAY":        (None, None),
    "LR_last_dir": (["last_dir"], "logistic_regression"),
    "LR_ret_1d":   (["ret_1d"], "logistic_regression"),
    "LR_full":     (ws.DEFAULT_FEATURES, "logistic_regression"),
    "RF_full":     (ws.DEFAULT_FEATURES, "random_forest"),
    "LGBM_full":   (ws.DEFAULT_FEATURES, "lightgbm"),
    "LR_reduced":  (REDUCED, "logistic_regression"),
    "RF_reduced":  (REDUCED, "random_forest"),
}


def build_oof() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (oof, train_acc). oof columns: fold, Date, y, last_dir, ret_1d, base_rate, one column per model."""
    df = ws.load_dataset(features=ws.DEFAULT_FEATURES + ["Change"], verbose=False).rename(columns={"Change": "ret_1d"})
    dev, _ = ws.split_holdout(df)  # holdout intentionally NOT requested
    parts, tr_rows = [], []
    for f, tr_i, te_i in ws.walk_forward_folds(dev):
        tr, te = dev.iloc[tr_i], dev.iloc[te_i]
        part = pd.DataFrame({"fold": f.fold, "Date": te["Date"].to_numpy(), "y": te["y"].to_numpy(),
                             "last_dir": te["last_dir"].to_numpy(), "ret_1d": te["ret_1d"].to_numpy(),
                             "base_rate": float(tr["y"].mean())})
        for label, (feats, mname) in SPECS.items():
            if mname is None:
                part[label] = te["last_dir"].to_numpy().astype(float)
                tr_rows.append(dict(fold=f.fold, model=label, train_acc=float((tr["last_dir"] == tr["y"]).mean())))
                continue
            m = wm._make_model(mname, feats)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(tr[feats], tr["y"])
                part[label] = m.predict_proba(te[feats])[:, 1]
                tr_rows.append(dict(fold=f.fold, model=label,
                                    train_acc=float((m.predict_proba(tr[feats])[:, 1].round() == tr["y"]).mean())))
        parts.append(part)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(tr_rows)


def block_indices(n: int, L: int, rng: np.random.Generator) -> np.ndarray:
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n - L + 1, size=nb)
    return (starts[:, None] + np.arange(L)[None, :]).ravel()[:n]


def stats(y, scores: dict, base) -> dict:
    bb = brier_score_loss(y, base)
    out = {}
    for k, s in scores.items():
        out[(k, "auc")] = roc_auc_score(y, s)
        out[(k, "bss")] = 1 - brier_score_loss(y, s) / bb
    return out


def bootstrap(oof: pd.DataFrame, labels: list[str], L: int, B: int = B, seed: int = SEED) -> pd.DataFrame:
    oof = oof.sort_values("Date").reset_index(drop=True)
    y = oof["y"].to_numpy(); base = oof["base_rate"].to_numpy()
    sc = {k: oof[k].to_numpy() for k in labels}
    obs = stats(y, sc, base)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in obs}
    for _ in range(B):
        idx = block_indices(len(y), L, rng)
        r = stats(y[idx], {k: v[idx] for k, v in sc.items()}, base[idx])
        for k, v in r.items():
            draws[k].append(v)
    rows = []
    for k in labels:
        a, s = np.array(draws[(k, "auc")]), np.array(draws[(k, "bss")])
        rows.append(dict(model=k, auc=obs[(k, "auc")], auc_lo=np.percentile(a, 2.5), auc_hi=np.percentile(a, 97.5),
                         share_auc_le_0_5=float((a <= 0.5).mean()),
                         bss=obs[(k, "bss")], bss_lo=np.percentile(s, 2.5), bss_hi=np.percentile(s, 97.5)))
    return pd.DataFrame(rows)


def acf(x, lags):
    x = np.asarray(x, float) - np.mean(x)
    d = (x ** 2).sum()
    return {l: float((x[:-l] * x[l:]).sum() / d) for l in lags}


def fold_table(oof: pd.DataFrame) -> pd.DataFrame:
    labs = ["YDAY", "LR_full", "RF_full", "LGBM_full", "LR_reduced", "RF_reduced"]
    rows = []
    for fo, g in oof.groupby("fold"):
        r = dict(fold=fo, period=f"{g.Date.min():%Y-%m}..{g.Date.max():%Y-%m}", BASE=(g.y == int(g.base_rate.iloc[0] >= .5)).mean())
        for k in labs:
            r[f"{k}_acc"] = ((g[k] >= .5).astype(int) == g.y).mean()
            r[f"{k}_auc"] = roc_auc_score(g.y, g[k])
        rows.append(r)
    t = pd.DataFrame(rows)
    accs = [c for c in t.columns if c.endswith("_acc")]
    aucs = [c for c in t.columns if c.endswith("_auc")]
    out = t.copy()
    for c in ["BASE"] + accs: out[c] = (out[c] * 100).round(1)
    for c in aucs: out[c] = out[c].round(3)
    summ = pd.DataFrame([
        {"fold": "mean", **{c: round(t[c].mean() * 100, 1) for c in ["BASE"] + accs}, **{c: round(t[c].mean(), 3) for c in aucs}},
        {"fold": "std", **{c: round(t[c].std() * 100, 1) for c in ["BASE"] + accs}, **{c: round(t[c].std(), 3) for c in aucs}},
        {"fold": "beats BASE", **{c: f"{int((t[c] > t['BASE']).sum())}/{len(t)}" for c in accs}},
        {"fold": "AUC>0.5", **{c: f"{int((t[c] > .5).sum())}/{len(t)}" for c in aucs}},
    ])
    return pd.concat([out, summ], ignore_index=True).fillna("")


def calibration_summary(oof: pd.DataFrame, labels) -> pd.DataFrame:
    y = oof["y"].to_numpy(); bb = brier_score_loss(y, oof["base_rate"])
    rows = []
    for k in labels:
        p = oof[k].to_numpy()
        t = wc.reliability_table(y, p) if len(np.unique(p)) > 10 else None
        rows.append(dict(model=k, brier=round(brier_score_loss(y, p), 5), brier_skill=round(1 - brier_score_loss(y, p) / bb, 5),
                         ece=round(wc.ece(t), 4) if t is not None else np.nan, pred_std=round(p.std(), 4),
                         pred_p05=round(np.percentile(p, 5), 3), pred_p95=round(np.percentile(p, 95), 3)))
    return pd.DataFrame(rows)


def plot_reduced(oof: pd.DataFrame) -> None:
    y = oof["y"].to_numpy(); ink, grid = "#1a1a1a", "#d9d9d9"
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.4), facecolor="white")
    for j, (k, c, nm) in enumerate([("LR_reduced", "#257de0", "Logistic Regression, reduced set"),
                                    ("RF_reduced", "#f47230", "Random Forest, reduced set")]):
        p = oof[k].to_numpy(); t = wc.reliability_table(y, p)
        ax = axes[0, j]; lo, hi = .30, .75
        ax.plot([lo, hi], [lo, hi], color="#8a8a8a", lw=1, ls="--"); ax.text(.665, .70, "perfect", color="#6b6b6b", fontsize=8, rotation=38, ha="center")
        ax.errorbar(t.mean_pred, t.observed_up, yerr=1.96 * t.se, fmt="none", ecolor=c, elinewidth=1.2, capsize=2, alpha=.6)
        ax.plot(t.mean_pred, t.observed_up, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.axhline(y.mean(), color="#8a8a8a", lw=.8, ls=":"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.text(hi - .005, lo + .012, f"dotted: realised up-rate {y.mean():.3f}", color="#6b6b6b", fontsize=8, ha="right")
        ax.set_title(f"{nm}\nBrier {brier_score_loss(y, p):.4f} · ECE {wc.ece(t):.3f}", fontsize=9.5, color=ink, loc="left")
        ax.set_xlabel("mean predicted P(up) in bin", fontsize=9, color=ink)
        if j == 0: ax.set_ylabel("observed share of up days (bars: 95% noise)", fontsize=9, color=ink)
        ax = axes[1, j]; ax.hist(p, bins=np.linspace(.25, .80, 56), color=c, edgecolor="white", linewidth=.6)
        ax.axvline(y.mean(), color="#6b6b6b", lw=1, ls=":"); ax.set_xlim(.25, .80)
        ax.set_title(f"Spread: std {p.std():.3f}; 5–95% range {np.percentile(p,5):.2f}–{np.percentile(p,95):.2f}", fontsize=9.5, color=ink, loc="left")
        ax.set_xlabel("predicted P(up)", fontsize=9, color=ink)
        if j == 0: ax.set_ylabel("number of test days", fontsize=9, color=ink)
    for ax in axes.ravel():
        ax.grid(color=grid, lw=.5); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color("#9a9a9a")
        ax.tick_params(colors=ink, labelsize=8)
    fig.suptitle("Reduced feature set (ret_1d, volatility_20d, PE_percentile): calibration and sharpness, 20 walk-forward blocks",
                 fontsize=10, color=ink, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(ws.OUT_DIR / "calibration_reduced.png", dpi=140, facecolor="white")


def main() -> None:
    oof, tr_acc = build_oof()
    oof.to_csv(ws.OUT_DIR / "oof_probabilities_all_models.csv", index=False)
    y = oof.sort_values("Date")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

    # consistency with the earlier M3/M4 outputs: full models must reproduce exactly
    prev = pd.read_csv(ws.OUT_DIR / "calibration_summary.csv").set_index("model")
    for new, old in (("LR_full", "logistic_regression"), ("RF_full", "random_forest"), ("LGBM_full", "lightgbm")):
        b = brier_score_loss(oof["y"], oof[new])
        assert abs(b - prev.loc[old, "brier"]) < 1e-4, (new, b, prev.loc[old, "brier"])
    print("[check] full-model out-of-fold Brier scores reproduce the earlier M4 numbers.\n")

    print(f"n = {len(oof)} pooled out-of-fold days; realised up-rate {oof.y.mean():.4f}; B = {B}; seed = {SEED}")
    print(f"n^(1/3) = {len(oof) ** (1/3):.1f}; chosen block length = {BLOCK}")
    d = y.sort_values("Date")
    a_y = acf(d["y"], [1, 5, 10, 20, 40]); a_r = acf(d["ret_1d"].abs(), [1, 5, 10, 20, 40])
    print("autocorrelation by lag (1, 5, 10, 20, 40):")
    print("  up/down outcome y :", {k: round(v, 3) for k, v in a_y.items()}, "(iid noise band ~ +/-%.3f)" % (1.96 / np.sqrt(len(d))))
    print("  |daily return|    :", {k: round(v, 3) for k, v in a_r.items()}, "(volatility clustering)")

    labels = list(SPECS)
    ci = bootstrap(oof, labels, BLOCK)
    ci["auc_ci_excludes_0.5"] = np.where(ci.auc_lo > 0.5, "YES (above)", np.where(ci.auc_hi < 0.5, "YES (below)", "no"))
    ci["bss_ci_excludes_0"] = np.where(ci.bss_lo > 0, "YES (positive)", np.where(ci.bss_hi < 0, "YES (negative)", "no"))
    ci.to_csv(ws.OUT_DIR / "bootstrap_ci_block20.csv", index=False)
    show = ci.copy()
    show["AUC [95% CI]"] = show.apply(lambda r: f"{r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}]", axis=1)
    show["Brier skill [95% CI]"] = show.apply(lambda r: f"{r.bss:+.4f} [{r.bss_lo:+.4f}, {r.bss_hi:+.4f}]", axis=1)
    show["P(AUC<=0.5)"] = show.share_auc_le_0_5.round(3)
    print(f"\n=== Block bootstrap (moving blocks of {BLOCK} days, {B} resamples, paired across models) ===")
    print(show[["model", "AUC [95% CI]", "auc_ci_excludes_0.5", "P(AUC<=0.5)", "Brier skill [95% CI]", "bss_ci_excludes_0"]].to_string(index=False))

    print("\n=== Sensitivity of the AUC CI to block length (YDAY, LR_ret_1d, LR_reduced) ===")
    sens = []
    for L in (1, 10, 20, 40):
        c = bootstrap(oof, ["YDAY", "LR_ret_1d", "LR_reduced"], L, B=1000)
        for _, r in c.iterrows():
            sens.append(dict(block=L, model=r.model, auc=round(r.auc, 3), lo=round(r.auc_lo, 3), hi=round(r.auc_hi, 3),
                             width=round(r.auc_hi - r.auc_lo, 3), excludes_0_5=bool(r.auc_lo > .5)))
    sens = pd.DataFrame(sens); sens.to_csv(ws.OUT_DIR / "bootstrap_block_sensitivity.csv", index=False)
    print(sens.to_string(index=False))

    ft = fold_table(oof); ft.to_csv(ws.OUT_DIR / "fold_table_with_reduced.csv", index=False)
    print("\n=== Per-fold TEST accuracy (%) and AUC, now with the reduced set (selection-biased, see D28) ===")
    print(ft.to_string(index=False))
    gap = tr_acc.groupby("model").train_acc.mean().mul(100).round(1)
    te_acc = pd.Series({k: ((oof[k] >= .5).astype(int) == oof.y).groupby(oof.fold).mean().mean() * 100 for k in labels}).round(1)
    print("\nmean TRAIN acc vs mean TEST acc (%):")
    print(pd.DataFrame({"train": gap, "test": te_acc, "gap": (gap - te_acc).round(1)}).loc[labels].to_string())

    cs = calibration_summary(oof, ["LR_reduced", "RF_reduced"])
    cs.to_csv(ws.OUT_DIR / "calibration_reduced_summary.csv", index=False)
    print("\n=== Calibration/sharpness, reduced set ==="); print(cs.to_string(index=False))
    for k in ("LR_reduced", "RF_reduced"):
        print(f"\nReliability ({k}):"); print(wc.reliability_table(oof.y.to_numpy(), oof[k].to_numpy()).round(4).to_string(index=False))
    plot_reduced(oof)
    (ws.OUT_DIR / "ci_config.json").write_text(json.dumps({"seed": SEED, "B": B, "block": BLOCK, "reduced_features": REDUCED}, indent=2))


if __name__ == "__main__":
    main()
