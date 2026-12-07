"""Append prospective predictions and resolutions to a private working copy of the ledger."""
import argparse
import csv
import io
import json
import logging
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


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


def run(path):
    """Compatibility entry point for a branch working copy. Legacy rows are read only."""
    from src.forward_test import run as record
    if path.name != "ledger.csv":
        raise ValueError("Expected the legacy ledger.csv path inside a branch snapshot")
    return record(path.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    logging.basicConfig(level=logging.INFO)
    print(f"Appended {len(run(parser.parse_args().path))} events")
