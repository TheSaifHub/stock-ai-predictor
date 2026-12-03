"""
Diagnostic (D25): is the weak 'yesterday repeats' AUC signal (~0.53) diluted inside the full
feature set? Fits Logistic Regression on ONLY last_dir, and separately ONLY ret_1d, through the
same 20 walk-forward folds, and compares per-fold AUC with the full-feature LR and with YDAY.
ret_1d = the file's `Change` column (today's % change, known at close of t). It is NOT in the
default model feature set, which is itself a finding. Holdout untouched.

Run: PYTHONPATH=src venv/Scripts/python.exe src/diag_single_feature.py
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
import wf_splits as ws
import wf_models as wm

print("Default model feature columns:", ws.DEFAULT_FEATURES)
print("Contains a 1-day return / last-day direction feature?",
      any(c in ws.DEFAULT_FEATURES for c in ("Change", "ret_1d", "last_dir")))
print("(Indirect 1-day information: RSI-14 and volatility_20d are built from daily changes, but diluted over 14/20 days.)\n")

df = ws.load_dataset(features=ws.DEFAULT_FEATURES + ["Change"], verbose=False)
df = df.rename(columns={"Change": "ret_1d"})
dev, _ = ws.split_holdout(df)
folds = ws.walk_forward_folds(dev)

rows = []
for f, tr_i, te_i in folds:
    tr, te = dev.iloc[tr_i], dev.iloc[te_i]
    for label, feats in (("LR_last_dir_only", ["last_dir"]), ("LR_ret_1d_only", ["ret_1d"])):
        m = wm._make_model("logistic_regression", feats)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(tr[feats], tr["y"])
            s = m.predict_proba(te[feats])[:, 1]
        coef = float(m.named_steps["clf"].coef_[0][0])
        rows.append(dict(fold=f.fold, model=label, auc=roc_auc_score(te["y"], s),
                         acc=accuracy_score(te["y"], (s >= .5).astype(int)), coef=coef))
d = pd.DataFrame(rows)
ref = pd.read_csv(ws.OUT_DIR / "fold_metrics_long.csv")
ref = ref[(ref.split == "test") & ref.model.isin(["yesterday_repeats", "logistic_regression", "base_rate"])]
ref = ref.assign(model=ref.model.map({"yesterday_repeats": "YDAY (baseline)", "logistic_regression": "LR full (9 feats)",
                                      "base_rate": "BASE"}))[["fold", "model", "auc", "acc"]]
allr = pd.concat([ref[ref.model != "BASE"], d[["fold", "model", "auc", "acc"]]])
base = ref[ref.model == "BASE"].set_index("fold")["acc"]
out = []
for m, g in allr.groupby("model"):
    g = g.set_index("fold")
    out.append(dict(model=m, mean_auc=round(g.auc.mean(), 3), std_auc=round(g.auc.std(), 3),
                    folds_auc_gt_0_5=f"{int((g.auc > .5).sum())}/{len(g)}",
                    mean_acc=round(g.acc.mean() * 100, 1), folds_acc_gt_base=f"{int((g.acc > base.loc[g.index]).sum())}/{len(g)}"))
summ = pd.DataFrame(out).set_index("model").loc[["YDAY (baseline)", "LR_last_dir_only", "LR_ret_1d_only", "LR full (9 feats)"]]
print(summ.to_string())
for lab in ("LR_last_dir_only", "LR_ret_1d_only"):
    c = d[d.model == lab].coef
    print(f"{lab}: coefficient > 0 (momentum) in {(c > 0).sum()}/{len(c)} folds, < 0 (reversal) in {(c < 0).sum()}/{len(c)}")
summ.to_csv(ws.OUT_DIR / "diag_single_feature.csv")
d.to_csv(ws.OUT_DIR / "diag_single_feature_per_fold.csv", index=False)
