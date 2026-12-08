"""D41 official closes and independently attributed fallback reports."""
import csv
import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass, asdict
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from statistics import median
from urllib.parse import urlparse

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data/verified_closes.csv"
FIELDS = ["Date", "Close", "previous_session", "sources", "evidence"]
IST = ZoneInfo("Asia/Kolkata")
YAHOO = "https://finance.yahoo.com/quote/%5EBSESN/history/"
PUBLISHERS = {
    "economictimes.indiatimes.com": "ET Markets",
    "www.moneycontrol.com": "Moneycontrol",
    "www.business-standard.com": "Business Standard",
    "www.livemint.com": "Livemint",
}
NUMBER = r"(?:[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{3,})(?:\.\d{1,2})?"
CLOSE = re.compile(r"\b(?:BSE\s+)?Sensex\b(?P<context>[^;!?]{0,110}?)\b(?:closed|settled|ended|finished|to close|to settle)\s+(?:(?:the day|the session|trading|higher|lower|flat)\s+)*at\s+(?P<value>"+NUMBER+r")(?![\d,.]\d|\s*%)", re.I)
AT_CLOSE = re.compile(r"\bat (?:the )?close,?\s+(?:the )?(?:BSE )?Sensex (?:was |stood )?"
                      r"(?:(?:up|down) [\d.,]+ points?(?: or [\d.]+ (?:percent|per cent))? )?"
                      r"at (?P<value>"+NUMBER+r")(?![\d,.]\d|\s*%)", re.I)
UNSAFE = re.compile(r"\b(?:nifty|previous|previously|prior|last|yesterday|high|low|expected|projected|would|could|might|may|will|if|futures|target|bankex|midcap|points away|ago|earlier|forecast|rupee|dollar|dow|nasdaq)\b", re.I)


def report_close(text, published, session):
    if published != session:
        return None
    values = set()
    for sentence in re.split(r"(?<!\d)[.!?]\s+|(?<=\d)\.(?=\s|$)|[;\n]", text):
        weekdays = re.findall(r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", sentence,re.I)
        if any(name.lower()!=session.strftime("%A").lower() for name in weekdays):
            continue
        if re.search(r"\b(?:yesterday|last week|last month|last year|previous session|a year ago)\b",sentence,re.I):
            continue
        # A sentence explicitly naming a calendar date is safe only for this session.
        explicit = re.findall(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:Jan\w*|Feb\w*|Mar\w*|Apr\w*|May|Jun\w*|Jul\w*|Aug\w*|Sep\w*|Oct\w*|Nov\w*|Dec\w*)|(?:Jan\w*|Feb\w*|Mar\w*|Apr\w*|May|Jun\w*|Jul\w*|Aug\w*|Sep\w*|Oct\w*|Nov\w*|Dec\w*)\s+\d{1,2})(?:,?\s+\d{4})?\b",sentence,re.I)
        def matches_date(raw):
            if not re.search(r"\b\d{4}\b",raw):
                raw += " "+str(session.year)
            try:
                return pd.Timestamp(raw).date()==session
            except ValueError:
                return False
        if any(not matches_date(raw) for raw in explicit):
            continue
        for match in [*CLOSE.finditer(sentence),*AT_CLOSE.finditer(sentence)]:
            tail = re.split(r"\b(?:while|whereas|and (?:the )?Nifty)\b",sentence[match.end():],maxsplit=1,flags=re.I)[0]
            if re.search(r"\b(?:or|respectively|instead|rather|not|ended at|closed at|settled at)\b",tail,re.I):
                continue
            if UNSAFE.search(sentence[:match.end()]) or re.search(r"\b(?:points?\s+(?:higher|lower)|(?:day|session|week|record)[’'s ]*(?:high|low))", sentence[match.end():], re.I):
                continue
            values.add(float(match["value"].replace(",", "")))
    return values.pop() if len(values) == 1 else None


@dataclass(frozen=True)
class Quote:
    day: date
    close: float
    source: str
    origin: str
    url: str
    previous: str = ""


def agree(a, b):
    x, y = Decimal(str(a)), Decimal(str(b))
    return abs(x-y) <= min(x,y) * Decimal("0.0005")


def verify(day, quotes):
    valid = [q for q in quotes if q.day == day and math.isfinite(q.close) and q.close > 0]
    yahoo = [q for q in valid if q.source == "Yahoo"]
    reports = sorted((q for q in valid if q.source in PUBLISHERS.values()), key=lambda q: (q.source, q.url))
    pairs = [pair for pair in combinations(reports, 2)
             if pair[0].source != pair[1].source and pair[0].origin != pair[1].origin
             and agree(pair[0].close, pair[1].close)]
    group = list(dict.fromkeys(q for pair in pairs for q in pair))
    if not group or not all(agree(a.close, b.close) for a, b in combinations(group, 2)):
        return None
    price = median({q.origin: q.close for q in group}.values())
    evidence = [asdict(q) for q in group]
    for q in yahoo:
        evidence.append(dict(asdict(q), flag="cross-check" if agree(q.close, price) else "disagrees"))
    predecessor = next((q.previous for q in [*group, *yahoo] if q.previous), "")
    return {"Date": day.isoformat(), "Close": price, "previous_session": predecessor,
            "sources": " + ".join(dict.fromkeys(q.source for q in group)),
            "evidence": json.dumps(evidence, default=str, separators=(",", ":"))}


def live_close(day, quotes):
    """Use the Yahoo close unless a dated published close vetoes it."""
    current = [q for q in quotes if q.day == day and math.isfinite(q.close) and q.close > 0]
    yahoo = [q for q in current if q.source == "Yahoo"]
    if len({q.close for q in yahoo}) != 1:
        return None
    anchor = yahoo[0]
    price = Decimal(str(anchor.close))
    reports = [q for q in current if q.source in PUBLISHERS.values()]
    if any(abs(Decimal(str(q.close)) - price) > price * Decimal("0.0005") for q in reports):
        return None
    evidence = list(dict.fromkeys([anchor, *reports]))
    return {"Date": day.isoformat(), "Close": anchor.close, "previous_session": anchor.previous,
            "sources": " + ".join(dict.fromkeys(q.source for q in evidence)),
            "evidence": json.dumps([asdict(q) for q in evidence], default=str, separators=(",", ":"))}


def yahoo_quotes(start, end):
    # Include prior sessions so a Monday or post-holiday row links to its actual predecessor.
    def epoch(day):
        return int(datetime.combine(day, time.min, IST).timestamp())
    response = requests.get("https://query1.finance.yahoo.com/v8/finance/chart/%5EBSESN",
                            params={"period1": epoch(start-timedelta(days=14)),
                                    "period2": epoch(end+timedelta(days=1)), "interval": "1d"},
                            headers={"User-Agent": "Mozilla/5.0", "Cache-Control": "no-cache"}, timeout=10)
    response.raise_for_status()
    chart = response.json()["chart"]["result"][0]
    if chart["meta"]["symbol"] != "^BSESN":
        raise ValueError("Unexpected Yahoo index")
    previous = ""
    rows = []
    for stamp, close in zip(chart["timestamp"], chart["indicators"]["quote"][0]["close"], strict=True):
        day = datetime.fromtimestamp(stamp, IST).date()
        if start <= day <= end and close is not None:
            rows.append(Quote(day, float(close), "Yahoo", "Yahoo", YAHOO, previous))
        previous = day.isoformat()
    return rows


def collect(start, end, reports=()):
    try:
        quotes = yahoo_quotes(start, end)
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
        logging.warning("Yahoo unavailable (%s)", type(exc).__name__)
        quotes = []
    return quotes + report_quotes(start, end, reports)


def report_quotes(start, end, reports):
    quotes = []
    for report in reports:
        domain = urlparse(report["url"]).hostname
        if domain not in PUBLISHERS or report.get("feed_host") != domain:
            continue
        stamp = report["published"].astimezone(IST)
        if not start <= stamp.date() <= end or stamp.time() < (time(15, 40) if stamp.date() >= date(2026,12,7) else time(15,30)):
            continue
        value = report_close(report["text"], stamp.date(), stamp.date())
        if value is None:
            continue
        wire_text = (report.get("credit", "") + " " + report["text"]).casefold()
        wire_text = wire_text.replace("press trust of india", "pti")
        origins = set(re.findall(r"\b(?:reuters|pti|ani|associated press|bloomberg)\b", wire_text))
        name = PUBLISHERS[domain]
        quotes.append(Quote(stamp.date(), value, name, " / ".join(sorted(origins)) or name, report["url"]))
    return quotes


OFFICIAL = "BSE official close"
HISTORICAL = "BSE historical CSV"


def merge_verified(base, external=None, published=None):
    """Preserve official rows and accept only two-report evidence from older snapshots."""
    frames = [base]
    if published is not None:
        frames.insert(0, published)
    all_rows = pd.concat(frames, ignore_index=True)
    official = all_rows[all_rows.sources.isin([OFFICIAL, HISTORICAL])].copy()
    report_rows = []
    for row in all_rows[~all_rows.sources.isin([OFFICIAL, HISTORICAL])].itertuples():
        quotes = [Quote(date.fromisoformat(q["day"]), q["close"], q["source"], q["origin"], q["url"])
                  for q in json.loads(row.evidence)]
        verifier = live_close if row.sources.split(" + ")[0] == "Yahoo" else verify
        checked = verifier(date.fromisoformat(row.Date), quotes)
        if checked:
            checked["previous_session"] = row.previous_session
            report_rows.append(checked)
    frame = ordered(pd.concat([pd.DataFrame(report_rows, columns=FIELDS), official], ignore_index=True))
    files = sorted(external.glob("bse_sensex*.csv")) if external is not None else []
    if not files:
        return frame
    imports = []
    for path in sorted(files,key=lambda p:(p.stat().st_mtime_ns,p.name)):
        data = pd.read_csv(path, usecols=["Date", "Close", "Points Change"])
        data["Date"] = pd.to_datetime(data.Date, format="%d-%B-%Y").dt.strftime("%Y-%m-%d")
        data = data[data.Date > "2026-09-01"].copy()
        data["sources"] = OFFICIAL
        data["evidence"] = json.dumps([dict(source="BSE", origin="BSE", file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                            url="https://www.bseindia.com/indices/IndexArchiveData.html")])
        if not data.empty:
            imports.append(data)
    if not imports:
        return frame
    # Prefer the export with the latest coverage, then the most recently downloaded revision.
    manual = pd.concat(sorted(imports,key=lambda data:data.Date.max()), ignore_index=True)
    manual = manual.drop_duplicates("Date",keep="last")
    merged = ordered(pd.concat([frame, manual], ignore_index=True))
    imported = merged["Points Change"].notna()
    # BSE's points change identifies gaps between exports without assuming a weekday calendar.
    linked = (merged.Close.diff() - merged["Points Change"]).abs() <= 0.011
    merged.loc[imported, "previous_session"] = merged.Date.shift().where(linked, "")[imported]
    return merged[FIELDS]


def seed(path=STORE):
    frame = pd.read_csv(ROOT/"data/clean_sensex_data.csv",usecols=["Date","Close"]).sort_values("Date")
    frame = frame[frame.Date <= "2026-09-01"].copy()
    frame["previous_session"] = frame.Date.shift().fillna("")
    frame["sources"] = HISTORICAL
    frame["evidence"] = "[]"
    existing = pd.read_csv(path,keep_default_na=False) if path.exists() else None
    rebuilt = merge_verified(frame, ROOT/"data/external", existing)
    rebuilt.to_csv(path,index=False)


def update(path, quotes, start, end):
    frame = pd.read_csv(path,keep_default_na=False)
    known = ordered(frame).set_index("Date").to_dict("index")
    added = []
    for day in pd.date_range(start,end):
        key = day.date().isoformat()
        row = live_close(day.date(), quotes)
        if key in known and known[key]["sources"] in (OFFICIAL,HISTORICAL):
            continue
        if row:
            yesterday = (day-timedelta(days=1)).date().isoformat()
            if not row["previous_session"] and yesterday in known:
                row["previous_session"] = yesterday
            old=known.get(key)
            if old:
                row["previous_session"]=row["previous_session"] or old["previous_session"]
                if (old["Close"] == row["Close"] and old["previous_session"] == row["previous_session"]
                        and old["evidence"] == row["evidence"]):
                    continue
            known[key]=row
            added.append(row)
        else:
            logging.info("No verified SENSEX close for %s",key)
    if added:
        with path.open("a",newline="",encoding="utf-8") as f:
            csv.DictWriter(f,FIELDS).writerows(added)
    return added


def ordered(frame):
    frame = frame.drop_duplicates("Date",keep="last").sort_values("Date").reset_index(drop=True)
    if frame.Date.duplicated().any() or not (frame.Close.map(math.isfinite) & (frame.Close>0)).all():
        raise ValueError("Invalid verified price history")
    return frame


def feature_window(frame):
    window = ordered(frame).tail(21)
    if len(window)!=21 or list(window.previous_session.iloc[1:])!=list(window.Date.iloc[:-1]):
        raise ValueError("Missing verified trading sessions")
    return window.set_index("Date")[["Close"]]


if __name__ == "__main__":
    seed()
