"""D41 daily close evidence. A reachable URL is not a grant of republication rights."""
import csv
import json
import logging
import math
import os
import re
from dataclasses import dataclass, asdict
from datetime import date, timedelta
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
BSE = "https://api.bseindia.com/BseIndiaAPI/api/ProduceCSVForDate/w"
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
    official = [q for q in valid if q.source == "BSE"]
    if official:
        anchor = official[0]
        group = [q for q in valid if agree(q.close, anchor.close)]
        price = anchor.close
    else:
        pairs = [pair for pair in combinations(valid, 2) if pair[0].origin != pair[1].origin
                 and agree(pair[0].close, pair[1].close)]
        group = list(dict.fromkeys(q for pair in pairs for q in pair))
        if not group or not all(agree(a.close,b.close) for a,b in combinations(group,2)):
            return None
        price = None
    independent = {q.origin:q for q in group}
    if len(independent) < 2:
        return None
    previous = {q.previous for q in group if q.previous}
    if len(previous) > 1:
        return None
    return {"Date":day.isoformat(), "Close":price or median(q.close for q in independent.values()),
            "previous_session":next(iter(previous), ""), "sources":" + ".join(dict.fromkeys(q.source for q in group)),
            "evidence":json.dumps([asdict(q) for q in group], default=str, separators=(",",":"))}


def grants():
    # Operator supplies a documented grant covering automated access and public reuse.
    settings = {
        "www.rbi.org.in":{"origin":"RBI","permission_url":"https://rbi.org.in/scripts/Disclaimer.aspx",
                          "rss_url":"https://www.rbi.org.in/pressreleases_rss.xml","price_reports":True},
        "www.pib.gov.in":{"origin":"PIB","permission_url":"https://www.pib.gov.in/ContentPage.aspx?lang=2&menuid=19",
                          "rss_url":"https://www.pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=3","price_reports":True},
        **json.loads(os.environ.get("SENSEX_SOURCE_GRANTS") or "{}")}
    return {name:g for name,g in settings.items() if g.get("permission_url","").startswith("https://")
            and g.get("origin") and name.lower() not in {"upstox","google finance"}}


def collect(start, end, reports=()):
    quotes = []
    for name, grant in grants().items():
        try:
            if name == "BSE":
                response = requests.get(BSE, params={"strIndex":"SENSEX","period":"D",
                    "dtFromDate":(start-timedelta(days=12)).strftime("%d/%m/%Y"),"dtToDate":end.strftime("%d/%m/%Y")},timeout=10)
                response.raise_for_status()
                rows = list(csv.DictReader(response.text.lstrip("\ufeff").splitlines()))
                series = sorted((pd.to_datetime(r["Date"],dayfirst=True).date(),float(r["Close"].replace(",",""))) for r in rows)
                for i,(d,c) in enumerate(series):
                    quotes.append(Quote(d,c,name,"BSE",BSE,series[i-1][0].isoformat() if i else ""))
            elif name == "Yahoo":
                import yfinance as yf
                series=yf.Ticker("^BSESN").history(start=start.isoformat(),end=(end+timedelta(days=1)).isoformat(),
                                                   auto_adjust=False,timeout=10).Close
                quotes.extend(Quote(d.date(),float(c),name,grant["origin"],"https://finance.yahoo.com/quote/%5EBSESN/history/")
                              for d,c in series.items())
            elif grant.get("archive_url"):
                # Permissioned SENSEX daily CSV, with explicit session dates and upstream identity.
                url = grant["archive_url"]
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                for r in csv.DictReader(response.text.splitlines()):
                    day = date.fromisoformat(r["Date"])
                    if start <= day <= end:
                        quotes.append(Quote(day,float(r["Close"]),name,grant["origin"],url,r.get("previous_session","")))
        except (requests.RequestException, ValueError, KeyError) as exc:
            logging.warning("Unavailable price source %s (%s)",name,type(exc).__name__)
    for r in reports:
        domain = urlparse(r["url"]).hostname
        grant = grants().get(domain, {})
        if not grant or not grant.get("price_reports"):
            continue
        published = r["published"].date()
        value = report_close(r["text"], published, published)
        if value is not None and (r["published"].hour,r["published"].minute)>=(15,30) and start <= published <= end:
            wires=re.findall(r"\b(?:Reuters|PTI|ANI|Associated Press|Bloomberg)\b",r["text"],re.I)
            origins={w.lower() for w in wires}
            if len(origins)<=1:
                quotes.append(Quote(published,value,domain,next(iter(origins),grant["origin"]),r["url"]))
    return quotes


def seed(path=STORE):
    frame = pd.read_csv(ROOT/"data/clean_sensex_data.csv",usecols=["Date","Close"]).sort_values("Date")
    frame["previous_session"] = frame.Date.shift()
    frame["sources"] = "BSE historical CSV"
    frame["evidence"] = "[]"
    frame.to_csv(path,index=False)


def update(path, quotes, start, end):
    frame = pd.read_csv(path,keep_default_na=False)
    known = ordered(frame).set_index("Date").to_dict("index")
    added = []
    for day in pd.date_range(start,end):
        key = day.date().isoformat()
        row = verify(day.date(), quotes)
        if row:
            yesterday = (day-timedelta(days=1)).date().isoformat()
            if not row["previous_session"] and yesterday in known:
                row["previous_session"] = yesterday
            old=known.get(key)
            if old:
                row["previous_session"]=row["previous_session"] or old["previous_session"]
                if old["Close"]==row["Close"] and old["previous_session"]==row["previous_session"]:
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
