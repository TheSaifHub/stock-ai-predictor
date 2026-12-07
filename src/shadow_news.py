"""Fixed log-odds sentiment adjustment and D32 paired forward evaluation."""
import json
from io import StringIO
from itertools import takewhile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from src.predict import ROOT, load_model

ARTIFACT = ROOT/"models/news_shadow.json"


def fit():
    if ARTIFACT.exists():
        raise FileExistsError("Shadow adjustment already frozen")
    with (ROOT/"data/technical_features.csv").open(encoding="utf-8-sig") as source:
        header=next(source)
        frame=pd.read_csv(StringIO(header+"".join(takewhile(lambda line: line[:10]<="2022-03-31",source))))
    nxt=frame.Close.shift(-1)
    frame["y"]=(nxt>frame.Close).astype(int)
    frame=frame[nxt.notna() & (frame.Date >= "2008-01-01")].merge(pd.read_csv(ROOT/"data/news_features.csv"),on="Date")
    frame=frame.dropna(subset=["mean_sentiment"]).rename(columns={"Change":"ret_1d"})
    offsets=load_model()[1:].decision_function(frame[["ret_1d","volatility_20d"]])
    sentiment=frame.mean_sentiment.to_numpy()
    beta=brentq(lambda b: b + np.dot(sentiment,expit(offsets+b*sentiment)-frame.y),-100,100)
    ARTIFACT.write_text(json.dumps(dict(beta=beta,rows=len(frame),start=frame.Date.min(),end=frame.Date.max(),
                                       penalty="L2, unit precision; fixed baseline offset"),indent=2)+"\n")


def shadow(probability, sentiment):
    if sentiment is None:
        return probability
    beta=json.loads(ARTIFACT.read_text())["beta"]
    return float(expit(logit(probability)+beta*sentiment))


def evaluate(rows):
    """Caller persists the first eligible result exactly once alongside its cohort IDs."""
    if len(rows)<250:
        return None
    rows=rows[:250]
    y,p,s,b=np.asarray([[r["up"],r["probability_up"],r["shadow_probability_up"],r["base_rate"]]
                         for r in rows],dtype=float).T
    def delta(idx):
        return roc_auc_score(y[idx],s[idx])-roc_auc_score(y[idx],p[idx])
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(2000):
        idx=(rng.integers(0,231,size=13)[:,None]+np.arange(20)).ravel()[:250]
        if np.unique(y[idx]).size==2:
            draws.append(delta(idx))
    interval=np.percentile(draws,[2.5,97.5]).tolist() if draws else None
    base_loss=np.mean((b-y)**2)
    tech=float(1-np.mean((p-y)**2)/base_loss)
    news=float(1-np.mean((s-y)**2)/base_loss)
    return dict(ids=[r["prediction_id"] for r in rows],auc_difference=float(delta(slice(None))) if draws else None,
                ci_95=interval,technical_brier_skill=tech,news_brier_skill=news,
                evidence_news_helps=bool(interval and interval[0]>0 and news>=tech))


if __name__=="__main__":
    fit()
