"""Serve the same published verified-close series to all market endpoints."""
from datetime import datetime
from io import BytesIO
from threading import Lock
from time import monotonic
from urllib.request import urlopen

import pandas as pd
from src.live_news import IST
from src.live_prices import STORE, ordered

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
        try:
            with urlopen(BASE+"data/verified_closes.csv",timeout=5) as response:
                frame=ordered(pd.read_csv(BytesIO(response.read()),keep_default_na=False))
            reachable=True
        except (OSError, ValueError, KeyError):
            frame=_cache[0] if _cache else ordered(pd.read_csv(STORE,keep_default_na=False))
            reachable=False
        last=frame.iloc[-1]
        prev=frame[frame.Date==last.previous_session]
        diff=float(last.Close-prev.Close.iloc[0]) if len(prev)==1 else None
        stale=(not reachable or last.sources=="BSE historical CSV" or
               (now.date()-datetime.fromisoformat(last.Date).date()).days>3)
        status={"level":float(last.Close),"change":diff,"data_as_of":last.Date,"as_of_ist":last.Date,
                "updated_at":now.isoformat(),"sources":last.sources.split(" + "),
                "agreement":bool(last.evidence!="[]"),"stale":stale}
        _cache=frame,status
        _expires=monotonic()+300
        return _cache
