"""Append prospective predictions and resolutions to a private working copy of the ledger."""
import argparse
import csv
import hashlib
import io
import json
import logging
import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from decimal import Decimal
from time import sleep
from zoneinfo import ZoneInfo

import numpy as np

from api.market import market_data
from src.ohlc_features import LatestPriceFeatures
from src.predict import ROOT, predict

IST = ZoneInfo("Asia/Kolkata")
VERSION = "2f9ed90a70ef0d1dc7dafc1affac6cee2e9a12c9b02f10da15b53175e0358ef2"
TARGET = "next session after data_as_of"
FIELDS = ("event", "data_as_of", "created_at_utc", "prediction_date", "target_session",
          "probability_up", "base_rate", "model_version", "close_T", "ret_1d",
          "volatility_20d", "close_T+1", "return", "outcome")


def read_events(content):
    reader = csv.DictReader(io.StringIO(content))
    if reader.fieldnames != list(FIELDS):
        raise ValueError("Unexpected ledger header")
    predictions, resolutions, voids = {}, {}, {}
    for row in reader:
        day = row["data_as_of"]
        if None in row or None in row.values():
            raise ValueError("Incomplete ledger row")
        if row["event"] == "prediction" and day not in predictions:
            if row["model_version"] != VERSION:
                raise ValueError("Unexpected model version")
            predictions[day] = row
        elif row["event"] == "void" and day in predictions and day not in voids:
            details = json.loads(row["outcome"])
            if (not details["reason"] or not float(details["refetched_close_T"]) > 0
                    or float(row["close_T"]) != float(predictions[day]["close_T"])):
                raise ValueError("Invalid void")
            voids[day] = row
            resolutions.pop(day, None)
        elif row["event"] == "resolution" and day in predictions and day not in resolutions and day not in voids:
            if row["outcome"] not in ("up", "down") or row["target_session"] <= day:
                raise ValueError("Invalid resolution")
            resolutions[day] = row
        else:
            raise ValueError("Duplicate or unordered ledger event")
    return predictions, resolutions, voids


def next_open_cutoff(day):
    day += timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, time(9, 15), IST)


def void_event(anchor, stamp, stored, verified):
    # Void-specific information lives in outcome to preserve the deployed CSV header.
    return {"event": "void", "data_as_of": anchor, "created_at_utc": stamp, "close_T": stored,
            "outcome": json.dumps({"reason": "stale input close", "refetched_close_T": verified})}


def append_session(path, bars, now):
    local = now.astimezone(IST)
    dates = bars.index.date
    if (len(dates) < 21 or not bars.index.is_monotonic_increasing or not bars.index.is_unique
            or not np.isfinite(bars).all().all() or (bars <= 0).any().any()):
        raise ValueError("Invalid OHLC history")
    day = dates[-1]
    opening = next_open_cutoff(day)
    if hashlib.sha256((ROOT / "models/sensex_model.joblib").read_bytes()).hexdigest() != VERSION:
        raise ValueError("Frozen model checksum mismatch")
    content = path.read_text(encoding="utf-8") if path.exists() else None
    predictions, resolved, voids = read_events(content) if content is not None else ({}, {}, {})
    key = day.isoformat()
    stamp = now.astimezone(timezone.utc).isoformat()
    rows = []
    audited_day = "2026-12-07"
    audited = predictions.get(audited_day)
    if audited and audited_day not in voids and round(float(audited["close_T"]), 2) == 84199.85:
        rows.append(void_event(audited_day, stamp, audited["close_T"], 84478.13))
        voids[audited_day] = rows[-1]
    if not opening.replace(hour=6, minute=0) <= local < opening:
        logging.warning("Outside issuance window for latest bar %s", day)
        return append_events(path, content, rows)
    if predictions and key <= max(predictions):
        logging.info("No new bar since %s", max(predictions))
        return append_events(path, content, rows)
    for anchor, prediction in predictions.items():
        if anchor in resolved or anchor in voids:
            continue
        # Require overlap, so a truncated provider window cannot substitute a later session.
        location = bars.index.get_loc(anchor)
        successor = bars.iloc[location + 1]
        verified = Decimal(str(float(bars.Close.iloc[location])))
        stored = Decimal(prediction["close_T"])
        if abs(stored - verified) > verified * Decimal("0.0005"):
            rows.append(void_event(anchor, stamp, prediction["close_T"], float(verified)))
            continue
        realized = float(successor.Close) / float(prediction["close_T"]) - 1
        rows.append({"event": "resolution", "data_as_of": anchor, "created_at_utc": stamp,
                     "target_session": successor.name.date().isoformat(), "close_T+1": float(successor.Close),
                     "return": realized, "outcome": "up" if realized > 0 else "down"})
    result = predict(bars)
    features = LatestPriceFeatures().transform(bars).iloc[0]
    rows.append({"event": "prediction", "data_as_of": key, "created_at_utc": stamp,
                 "prediction_date": local.date().isoformat(), "target_session": TARGET,
                 "probability_up": result["probability_up"], "base_rate": result["training_base_rate"],
                 "model_version": VERSION, "close_T": float(bars.Close.iloc[-1]), **features.to_dict()})
    return append_events(path, content, rows)


def append_events(path, content, rows):
    if not rows:
        return []
    with path.open("a", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS, lineterminator="\n")
        if content is None:
            writer.writeheader()
        elif not content.endswith("\n"):
            destination.write("\n")
        writer.writerows(rows)
    return rows


def run(path):
    bars, stale = market_data("5y", fresh=True)
    if stale:
        logging.warning("Live fetch unavailable; skipping ledger write")
        return []
    sleep(120)
    confirmed, stale = market_data("5y", fresh=True)
    if (stale or bars.index[-1] != confirmed.index[-1]
            or bars.Close.iloc[-1] != confirmed.Close.iloc[-1]):
        logging.warning("Second fetch unavailable or latest bar changed; skipping ledger write")
        return []
    return append_session(path, confirmed, datetime.now(timezone.utc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    logging.basicConfig(level=logging.INFO)
    appended = run(parser.parse_args().path)
    if appended and "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            print("changed=true", file=output)
            if appended[-1]["event"] == "prediction":
                cutoff = next_open_cutoff(date.fromisoformat(appended[-1]["data_as_of"]))
                print(f"cutoff={int(cutoff.timestamp())}", file=output)
    print(f"Appended {len(appended)} events")
