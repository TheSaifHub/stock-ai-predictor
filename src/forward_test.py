"""D41 workflow entry point. All outputs live in a branch snapshot working directory."""
import argparse
import csv
import hashlib
import io
import json
import logging
import os
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from time import sleep

import pandas as pd

from src.live_ledger import FIELDS, IST, VERSION, TARGET, next_open_cutoff, read_events
from src.live_prices import ROOT, STORE, collect, feature_window, ordered, update, verify
from src.live_news import fetch_reports, select
from src.ohlc_features import LatestPriceFeatures
from src.predict import predict
from src.shadow_news import shadow, evaluate

EXTRA = ("prediction_id","ref_id","reason","verified_close","verification_sources","news_sentiment_mean",
         "news_count","news_sources","price_sources_agree","shadow_probability_up")
V2 = (*FIELDS,*EXTRA)
PUBLISHED = "Business Standard https://www.business-standard.com/markets/bse-sensex-share-price-20558.html"


def identifier(day):
    return f"sensex-{VERSION[:12]}-{day}"


def combined(legacy, extension):
    """Project both append-only segments onto the D39 metric schema."""
    stream=io.StringIO()
    writer=csv.DictWriter(stream,FIELDS,extrasaction="ignore")
    writer.writeheader()
    if legacy:
        read_events(legacy)
        writer.writerows(csv.DictReader(io.StringIO(legacy)))
    rows=[]
    if extension:
        reader=csv.DictReader(io.StringIO(extension))
        if reader.fieldnames!=list(V2):
            raise ValueError("Invalid D41 ledger header")
        rows=list(reader)
        for row in rows:
            expected=identifier(row["data_as_of"])
            key="prediction_id" if row["event"]=="prediction" else "ref_id"
            if row[key]!=expected:
                raise ValueError("Invalid prediction reference")
            if row["event"]!="provenance":
                writer.writerow(row)
    raw=stream.getvalue()
    return raw,rows,read_events(raw)


def text_if_present(path):
    return path.read_text(encoding="utf-8-sig") if path.exists() else ""


def make_events(legacy, extension, history, quotes, news, now):
    raw,prior,(predictions,resolved,voids)=combined(legacy,extension)
    if hashlib.sha256((ROOT/"models/sensex_model.joblib").read_bytes()).hexdigest()!=VERSION:
        raise ValueError("Frozen artifact mismatch")
    events=[]
    stamp=now.astimezone(timezone.utc).isoformat()
    history=ordered(history)
    latest=history.iloc[-1]
    local=now.astimezone(IST)
    for day,pred in predictions.items():
        corrected=(day=="2026-12-07" and round(float(pred["close_T"]),2)==84199.85)
        if corrected and not any(r["data_as_of"]==day and r["verification_sources"]==PUBLISHED for r in prior):
            event="provenance" if day in voids else "void"
            events.append(dict(event=event,data_as_of=day,ref_id=identifier(day),close_T=pred["close_T"],
                verified_close=84478.13,verification_sources=PUBLISHED,reason="stale input close",
                outcome=json.dumps({"reason":"stale input close","refetched_close_T":84478.13}),created_at_utc=stamp))
        anchor=date.fromisoformat(day)
        checked=verify(anchor,quotes)
        official=next((q for q in quotes if q.day==anchor and q.source=="BSE"),None)
        if not official:
            logging.info("Official audit pending for %s",day)
        if day in voids or corrected:
            continue
        if official or checked:
            price=official.close if official else checked["Close"]
            source=official.url if official else checked["evidence"]
            common=dict(data_as_of=day,ref_id=identifier(day),created_at_utc=stamp,close_T=pred["close_T"],
                        verified_close=price,verification_sources=source)
            if abs(float(pred["close_T"])-price)>price*.0005:
                events.append(dict(common,event="void",reason="stale input close",
                    outcome=json.dumps({"reason":"stale input close","refetched_close_T":price})))
            elif day not in resolved and checked:
                successor=history[history.previous_session==day]
                if len(successor)!=1:
                    continue
                target=successor.iloc[0].Date
                final=verify(date.fromisoformat(target),quotes)
                if not final:
                    continue
                ret=final["Close"]/float(pred["close_T"])-1
                events.append(dict(common,event="resolution",target_session=target,
                    verification_sources=json.dumps({"anchor":source,"target":json.loads(final["evidence"])}),
                    **{"close_T+1":final["Close"],"return":ret,"outcome":"up" if ret>0 else "down"}))
    day=date.fromisoformat(latest.Date)
    opening=next_open_cutoff(day)
    evidence=verify(day,quotes)
    if (latest.Date in predictions or not opening.replace(hour=6,minute=0)<=local<opening or not evidence
            or evidence["Close"]!=latest.Close):
        return events
    try:
        window=feature_window(history)
    except ValueError as exc:
        logging.warning("%s",exc)
        return events
    result=predict(window)
    features=LatestPriceFeatures().transform(window).iloc[0]
    events.append(dict(event="prediction",data_as_of=latest.Date,prediction_id=identifier(latest.Date),
        prediction_date=local.date().isoformat(),target_session=TARGET,created_at_utc=stamp,
        model_version=VERSION,base_rate=result["training_base_rate"],probability_up=result["probability_up"],
        close_T=latest.Close,verified_close=latest.Close,verification_sources=evidence["evidence"],
        price_sources_agree=len({q["origin"] for q in json.loads(evidence["evidence"])}),
        news_sentiment_mean=news["sentiment_mean"],news_count=news["count"],news_sources=json.dumps(news["sources"]),
        shadow_probability_up=shadow(result["probability_up"],news["sentiment_mean"]),**features.to_dict()))
    return events


def run(directory):
    directory=Path(directory)
    legacy=text_if_present(directory/"ledger.csv")
    path=directory/"ledger-v2.csv"
    ext=text_if_present(path)
    store=directory/"data/verified_closes.csv"
    store.parent.mkdir(exist_ok=True)
    if not store.exists():
        shutil.copyfile(STORE,store)
    local=datetime.now(IST)
    today=local.date() if (local.hour,local.minute)>=(15,30) else local.date()-timedelta(days=1)
    start=pd.read_csv(STORE,usecols=["Date"]).Date.max()
    start=date.fromisoformat(start)+timedelta(days=1)
    reports=fetch_reports()
    first=collect(start,today,reports)
    # Require fresh, identical verified closing values twice, including during catch-up.
    if first:
        sleep(120)
        reports=fetch_reports()
        second=collect(start,today,reports)
        stable=[]
        first_latest=max((q.day for q in first),default=None)
        second_latest=max((q.day for q in second),default=None)
        if first_latest!=second_latest:
            logging.warning("Latest observation date changed; skipping run")
            return []
        for d in {q.day for q in first+second}:
            a,b=verify(d,first),verify(d,second)
            if a and b and a["Close"]==b["Close"]:
                stable.extend(q for q in second if q.day==d)
            elif d==first_latest and (a or b):
                logging.warning("Latest verified bar changed; skipping run")
                return []
        # An official audit needs the official value even when corroboration is unavailable.
        audit=[q for q in second if q.source=="BSE" and any(p==q for p in first)]
    else:
        stable,audit=[],[]
    update(store,stable,start,today)
    frame=pd.read_csv(store,keep_default_na=False)
    now=datetime.now(timezone.utc)
    news=select(reports,now.astimezone(IST))
    events=make_events(legacy,ext,frame,stable+[q for q in audit if q not in stable],news,now)
    if events:
        with path.open("a",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,V2,lineterminator="\n")
            if not ext:
                writer.writeheader()
            elif not ext.endswith("\n"):
                f.write("\n")
            writer.writerows(events)
    summary=directory/"news-test-250.json"
    if not summary.exists():
        _,rows,(_,resolved,_)=combined(legacy,text_if_present(path))
        pairs=[dict(r,up=resolved[r["data_as_of"]]["outcome"]=="up")
               for r in sorted(rows,key=lambda r:r["data_as_of"])
               if r["event"]=="prediction" and r["data_as_of"] in resolved]
        result=evaluate(pairs)
        if result:
            summary.write_text(json.dumps(result,indent=2)+"\n")
    if os.environ.get("GITHUB_OUTPUT") and events and events[-1]["event"]=="prediction":
        cutoff=next_open_cutoff(date.fromisoformat(events[-1]["data_as_of"]))
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:
            print(f"cutoff={int(cutoff.timestamp())}",file=f)
    return events


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(run(parser.parse_args().directory),indent=2))
