"""D41 workflow entry point. All outputs live in a branch snapshot working directory."""
import argparse
import csv
import hashlib
import io
import json
import logging
import os
from decimal import Decimal
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from time import sleep

import pandas as pd

from src.live_ledger import FIELDS, IST, VERSION, TARGET, next_open_cutoff, read_events
from src.live_prices import ROOT, STORE, HISTORICAL, OFFICIAL, merge_verified, collect, feature_window, ordered, update, live_close
from src.live_news import closing_reports, fetch_reports, select
from src.ohlc_features import LatestPriceFeatures
from src.predict import predict
from src.shadow_news import shadow, evaluate

EXTRA = ("prediction_id","ref_id","reason","verified_close","verification_sources","news_sentiment_mean",
         "news_count","news_sources","price_sources_agree","shadow_probability_up")
V2 = (*FIELDS,*EXTRA)
V3 = (*V2,"verification_status","official_evidence_at_issue")


def identifier(day):
    return f"sensex-{VERSION[:12]}-{day}"


def combined(legacy, extension, current=""):
    """Project both append-only segments onto the D39 metric schema."""
    stream=io.StringIO()
    writer=csv.DictWriter(stream,FIELDS,extrasaction="ignore")
    writer.writeheader()
    if legacy:
        read_events(legacy)
        writer.writerows(csv.DictReader(io.StringIO(legacy)))
    rows=[]
    for segment in (extension,current):
        if not segment:
            continue
        reader=csv.DictReader(io.StringIO(segment))
        if reader.fieldnames not in (list(V2),list(V3)):
            raise ValueError("Invalid D41 ledger header")
        for row in reader:
            rows.append(row)
            if reader.fieldnames == list(V3) and row["event"] == "prediction" and row["verification_status"] != "provisional":
                raise ValueError("Invalid initial verification status")
            expected=identifier(row["data_as_of"])
            key="prediction_id" if row["event"]=="prediction" else "ref_id"
            if row[key]!=expected:
                raise ValueError("Invalid prediction reference")
            if row["event"] not in ("provenance","confirmed"):
                writer.writerow(row)
    raw=stream.getvalue()
    parsed = read_events(raw)
    confirmed = set()
    for row in rows:
        if row["event"] == "confirmed":
            day = row["data_as_of"]
            if day not in parsed[0] or day in confirmed or row.get("verification_status") != "confirmed":
                raise ValueError("Invalid confirmation")
            confirmed.add(day)
    return raw,rows,parsed


def text_if_present(path):
    return path.read_text(encoding="utf-8-sig") if path.exists() else ""


def make_events(legacy, extension, history, quotes, news, now, *, audit_only=False, current=""):
    raw,prior,(predictions,resolved,voids)=combined(legacy,extension,current)
    if hashlib.sha256((ROOT/"models/sensex_model.joblib").read_bytes()).hexdigest()!=VERSION:
        raise ValueError("Frozen artifact mismatch")
    events=[]
    stamp=now.astimezone(timezone.utc).isoformat()
    history=ordered(history)
    latest=history.iloc[-1]
    local=now.astimezone(IST)
    stored = history.set_index("Date").to_dict("index")

    issued = {r["data_as_of"]: r for r in prior if r["event"] == "prediction"}
    confirmed = {r["data_as_of"] for r in prior if r["event"] == "confirmed"}
    for day,pred in predictions.items():
        if day in voids:
            continue
        anchor = stored.get(day)
        if anchor is None:
            continue
        common = dict(data_as_of=day, ref_id=identifier(day), created_at_utc=stamp, close_T=pred["close_T"],
                      verified_close=anchor["Close"], verification_sources=anchor["evidence"])
        if (anchor["sources"] == OFFICIAL and
                anchor["evidence"] != issued.get(day, {}).get("official_evidence_at_issue")):
            official_price = Decimal(str(anchor["Close"]))
            if abs(Decimal(str(pred["close_T"])) - official_price) > official_price * Decimal("0.0005"):
                events.append(dict(common,event="void",verification_status="void",reason="stale input close",
                    outcome=json.dumps({"reason":"stale input close","refetched_close_T":anchor["Close"]})))
                continue
            if day not in confirmed:
                events.append(dict(common,event="confirmed",verification_status="confirmed"))
        if day not in resolved and not audit_only:
            successor = history[history.previous_session == day]
            if len(successor) == 1:
                target = successor.iloc[0]
                ret = target.Close / float(pred["close_T"]) - 1
                events.append(dict(common,event="resolution",target_session=target.Date,
                    verification_sources=json.dumps({"anchor":anchor["evidence"],"target":json.loads(target.evidence)}),
                    **{"close_T+1":target.Close,"return":ret,"outcome":"up" if ret>0 else "down"}))
    if audit_only:
        return events
    day=date.fromisoformat(latest.Date)
    opening=next_open_cutoff(day)
    evidence = latest.to_dict() if latest.sources == OFFICIAL else live_close(day,quotes)
    if (latest.Date in predictions or not opening.replace(hour=6,minute=0)<=local<opening or not evidence):
        return events
    try:
        window=feature_window(history)
    except ValueError as exc:
        logging.warning("%s",exc)
        return events
    window = window.copy()
    window.iloc[-1,0] = evidence["Close"]
    result=predict(window)
    features=LatestPriceFeatures().transform(window).iloc[0]
    events.append(dict(event="prediction",data_as_of=latest.Date,prediction_id=identifier(latest.Date),
        prediction_date=local.date().isoformat(),target_session=TARGET,created_at_utc=stamp,
        model_version=VERSION,base_rate=result["training_base_rate"],probability_up=result["probability_up"],
        verification_status="provisional", official_evidence_at_issue=latest.evidence if latest.sources==OFFICIAL else "",
        close_T=evidence["Close"],verified_close=evidence["Close"],verification_sources=evidence["evidence"],
        price_sources_agree=len({q.get("origin") or q["source"] for q in json.loads(evidence["evidence"]) if not q.get("flag")}),
        news_sentiment_mean=news["sentiment_mean"],news_count=news["count"],news_sources=json.dumps(news["sources"]),
        shadow_probability_up=shadow(result["probability_up"],news["sentiment_mean"]),**features.to_dict()))
    return events


def run(directory, *, replay_session=None, audit_only=False):
    directory=Path(directory)
    legacy=text_if_present(directory/"ledger.csv")
    previous=text_if_present(directory/"ledger-v2.csv")
    path=directory/"ledger-v3.csv"
    ext=text_if_present(path)
    store=directory/"data/verified_closes.csv"
    store.parent.mkdir(exist_ok=True)
    local=datetime.now(IST)
    today=local.date() if (local.hour,local.minute)>=(15,40) else local.date()-timedelta(days=1)
    if replay_session:
        today = replay_session
    base = pd.read_csv(STORE, keep_default_na=False)
    published = pd.read_csv(store, keep_default_na=False) if store.exists() else None
    frame = merge_verified(base, ROOT/"data/official", published)
    frame = frame[frame.Date <= today.isoformat()].copy()
    # Include the last completed session across weekends and exchange holidays.
    start = today - timedelta(days=7)
    reports = [] if audit_only else fetch_reports()
    stable = []
    last_official = frame.loc[frame.sources == OFFICIAL, "Date"].max() if (frame.sources == OFFICIAL).any() else ""
    if not audit_only and last_official != today.isoformat():
        first = collect(start,today,closing_reports(reports,start,today))
        latest = max((q.day for q in first if q.source=="Yahoo"),default=None)
        if latest is not None and latest.isoformat() > last_official:
            if not live_close(latest,first):
                logging.info("Report veto for %s", latest)
                return []
            sleep(120)
            reports = fetch_reports()
            second = collect(start,today,closing_reports(reports,start,today))
            if max((q.day for q in second if q.source=="Yahoo"),default=None) != latest:
                return []
            stable = [q for q in first + second if q.day == latest]
            if not live_close(latest,stable):
                logging.info("Unstable or disputed Yahoo close for %s", latest)
                return []
    frame.to_csv(store,index=False)
    if stable:
        update(store,stable,start,today)
    frame=pd.read_csv(store,keep_default_na=False)
    now = (next_open_cutoff(replay_session).replace(hour=6,minute=5) if replay_session
           else datetime.now(timezone.utc))
    news=select(reports,now.astimezone(IST))
    events=make_events(legacy,previous,frame,stable,news,now,audit_only=audit_only,current=ext)
    if events:
        with path.open("a",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,V3,lineterminator="\n")
            if not ext:
                writer.writeheader()
            elif not ext.endswith("\n"):
                f.write("\n")
            writer.writerows(events)
    summary=directory/"news-test-250.json"
    if not summary.exists():
        _,rows,(_,resolved,_)=combined(legacy,previous,text_if_present(path))
        pairs=[dict(r,up=resolved[r["data_as_of"]]["outcome"]=="up")
               for r in sorted(rows,key=lambda r:r["data_as_of"])
               if r["event"]=="prediction" and r["data_as_of"] in resolved]
        result=evaluate(pairs)
        if result:
            summary.write_text(json.dumps(result,indent=2)+"\n")
    if not replay_session and os.environ.get("GITHUB_OUTPUT") and events and events[-1]["event"]=="prediction":
        cutoff=next_open_cutoff(date.fromisoformat(events[-1]["data_as_of"]))
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:
            print(f"cutoff={int(cutoff.timestamp())}",file=f)
    return events


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    logging.basicConfig(level=logging.INFO)
    parser.add_argument("--audit-only",action="store_true",help="Apply local BSE imports and audit all prior anchors offline")
    args=parser.parse_args()
    print(json.dumps(run(args.directory,audit_only=args.audit_only),indent=2))
