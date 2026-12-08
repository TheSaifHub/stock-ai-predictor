"""Read and evaluate the public forward-test ledger."""
from threading import Lock
from time import monotonic
from urllib.request import urlopen
from urllib.error import HTTPError

import numpy as np
from fastapi import APIRouter, HTTPException
from scipy.stats import rankdata

from src.live_ledger import read_events

URL = "https://raw.githubusercontent.com/TheSaifHub/stock-ai-predictor/ledger/ledger.csv"
router = APIRouter()
_lock = Lock()
_cached = None
_expires = 0.


def auc(labels, scores):
    up = labels.sum()
    down = len(labels) - up
    if not up or not down:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - up * (up + 1) / 2) / (up * down))


def metrics(samples):
    labels, scores, base = np.asarray(samples, dtype=float).T
    labels = labels.astype(bool)
    observed = auc(labels, scores)
    draws = []
    if observed is not None:
        rng = np.random.default_rng(42)
        n = len(labels)
        for _ in range(2000):
            starts = rng.integers(0, n - 20 + 1, size=(n + 19) // 20)
            indices = (starts[:, None] + np.arange(20)).ravel()[:n]
            value = auc(labels[indices], scores[indices])
            if value is not None:
                draws.append(value)
    baseline_loss = np.mean((base - labels) ** 2)
    return {"auc": observed, "auc_ci_95": np.percentile(draws, [2.5, 97.5]).tolist() if draws else None,
            "brier_skill": float(1 - np.mean((scores - labels) ** 2) / baseline_loss),
            "accuracy": float(np.mean((scores >= .5) == labels)),
            "baseline_accuracy": float(np.mean((base >= .5) == labels))}


def summarize(content, extension="", current=""):
    rows = []
    if extension or current:
        from src.forward_test import combined
        content, rows, _ = combined(content, extension, current)
    predictions, resolutions, voids = read_events(content)
    confirmed = {r["data_as_of"] for r in rows if r["event"]=="confirmed"} - voids.keys()
    samples = []
    for day in sorted(resolutions):
        prediction = predictions[day]
        samples.append((resolutions[day]["outcome"] == "up", float(prediction["probability_up"]),
                        float(prediction["base_rate"])))
    count = len(samples)
    live = metrics(samples) if count >= 60 else None
    headline = live if count == 250 else metrics(samples[:250]) if count > 250 else None
    return {"days_tracked": len(predictions), "resolved": count, "voided": len(voids),
            "provisional":len(predictions)-len(voids)-len(confirmed), "confirmed":len(confirmed),
            "metrics": live, "headline": headline}


@router.get("/api/ledger")
def ledger():
    global _cached, _expires
    with _lock:
        if monotonic() < _expires:
            return _cached
        try:
            segments = []
            for url in (URL, URL.replace("ledger.csv","ledger-v2.csv"), URL.replace("ledger.csv","ledger-v3.csv")):
                try:
                    with urlopen(url, timeout=8) as response:
                        segments.append(response.read().decode("utf-8"))
                except HTTPError as exc:
                    if exc.code != 404:
                        raise
                    segments.append("")
            if not any(segments):
                raise ValueError("No published ledger")
            result = summarize(*segments)
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(503, "Live ledger unavailable") from exc
        _cached = result
        _expires = monotonic() + 1800
        return result
