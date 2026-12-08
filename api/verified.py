"""Serve the same published verified-close series to all market endpoints."""
import json
from datetime import datetime
from io import BytesIO
from threading import Lock
from time import monotonic
from urllib.request import urlopen

import pandas as pd
from src.live_news import IST
from src.live_prices import STORE, merge_verified, OFFICIAL

BASE="https://raw.githubusercontent.com/TheSaifHub/stock-ai-predictor/ledger/"
_lock=Lock()
_expires=0
_cache=None


def snapshot():
    global _cache,_expires
    with _lock:
        if _cache is not None and monotonic() < _expires:
            return _cache
        now=datetime.now(IST)
        base = pd.read_csv(STORE,keep_default_na=False)
        try:
            with urlopen(BASE+"data/verified_closes.csv",timeout=5) as response:
                frame=merge_verified(base,published=pd.read_csv(BytesIO(response.read()),keep_default_na=False))
            reachable=True
        except (OSError, ValueError, KeyError):
            frame=_cache[0] if _cache else base
            reachable=False
        last=frame.iloc[-1]
        prev=frame[frame.Date==last.previous_session]
        diff=float(last.Close-prev.Close.iloc[0]) if len(prev)==1 else None
        stale=(not reachable or last.sources=="BSE historical CSV" or
               (now.date()-datetime.fromisoformat(last.Date).date()).days>3)
        evidence = json.loads(last.evidence)
        status={"level":float(last.Close),"change":diff,"data_as_of":last.Date,"as_of_ist":last.Date,
                "updated_at":now.isoformat(),"sources":last.sources.split(" + "),
                "source_links":[{"name":q["source"], "origin":q["origin"], "url":q["url"]} for q in evidence if not q.get("flag")],
                "yahoo_flagged":any(q.get("flag")=="disagrees" for q in evidence),
                "official":last.sources==OFFICIAL,"agreement":len({q["source"] for q in evidence if not q.get("flag")})>=2,"stale":stale}
        _cache=frame,status
        _expires=monotonic()+300
        return _cache
