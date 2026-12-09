"""Single-process Tavily budget shared by news discovery and market chat."""
import os
from datetime import datetime, timezone
from threading import Lock
from time import monotonic

import requests
from src.provider_errors import log_failure

_lock = Lock()
_day = None
_used = 0
_cache = {}


def exhausted():
    with _lock:
        return _day == datetime.now(timezone.utc).date() and _used >= 30


def search(query, *, topic="general", days=None):
    global _day, _used
    query = " ".join(query.split())
    cache_key = (query.casefold(), topic, days)
    with _lock:
        today = datetime.now(timezone.utc).date()
        if today != _day:
            _day, _used = today, 0
        for key in list(_cache):
            if _cache[key][0] <= monotonic():
                del _cache[key]
        if cache_key in _cache:
            return _cache[cache_key][1]
        token = os.getenv("TAVILY_API_KEY")
        if not token or _used >= 30:
            log_failure("Tavily", ValueError(), detail="Daily search cap reached" if token else "TAVILY_API_KEY missing from process environment")
            raise ValueError("Web search unavailable")
        _used += 1  # Failed outbound requests also consume the budget.
        payload = dict(query=query, topic=topic, max_results=5, search_depth="basic")
        if days:
            payload["days"] = days
        response = None
        try:
            response = requests.post("https://api.tavily.com/search", json=payload,
                                     headers={"Authorization": "Bearer " + token}, timeout=6,
                                     allow_redirects=False)
            response.raise_for_status()
            results = response.json()["results"][:5]
        except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
            log_failure("Tavily", exc, response)
            raise
        _cache[cache_key] = (monotonic() + 900, results)
        return results
