"""Market assistant tools. Only explicit source lists can produce browser links."""
import json
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException

from api.ledger import ledger
from api.verified import BASE, snapshot
from src import tavily_search
from src.live_news import live_news
from src.live_prices import feature_window
from src.live_prices import PUBLISHERS
from src.predict import predict

MODEL_CARD = "https://ai-sensex-predictor.vercel.app/model"
SUMMARY = json.loads(Path(__file__).with_name("summary.json").read_bytes())


def source_url(value):
    if not isinstance(value, str) or any(c.isspace() or c in '<>\\' for c in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port  # Reject malformed ports before returning a browser link.
        path = parts.path.strip("/").casefold()
        return (parts.scheme in ("https", "http") and bool(parts.hostname) and
                path not in ("", "home", "index.html", "index.htm", "index.php") and
                not parts.username and not parts.password)
    except ValueError:
        return False


def get_market():
    _, status = snapshot()
    return {"data": {k: status[k] for k in ("data_as_of", "level", "change", "stale", "official")},
            "urls": [BASE + "data/verified_closes.csv", *(s["url"] for s in status["source_links"])]}


def get_prediction():
    frame, status = snapshot()
    result = predict(feature_window(frame))
    urls = [MODEL_CARD, BASE + "data/verified_closes.csv"]
    try:
        result["live_ledger"] = ledger()
        urls.append(BASE + "ledger-v3.csv")
    except HTTPException:
        result["live_ledger"] = "Unavailable"
    result.update(data_as_of=status["data_as_of"], stale=status["stale"],
                  dev_auc=SUMMARY["dev_auc"], holdout_auc=SUMMARY["holdout_auc"])
    return {"data": result, "urls": urls}


def get_live_news():
    items = live_news()["items"][:5]
    return {"data": items, "urls": [i["url"] for i in items]}


def web_search(query):
    rows = tavily_search.search(query)
    return {"data": [{"title": r["title"], "text": r.get("content", "")[:600], "url": r["url"]}
                     for r in rows], "urls": [r["url"] for r in rows]}


def citations(result):
    project_titles = {
        MODEL_CARD: "Model card and holdout evaluation",
        BASE + "data/verified_closes.csv": "Verified daily SENSEX closes",
        BASE + "ledger-v3.csv": "Live prediction ledger",
    }
    articles = {row["url"]: row for row in result["data"] if isinstance(row, dict) and "url" in row} if isinstance(result["data"], list) else {}
    sources = []
    for url in result["urls"]:
        if not source_url(url):
            continue
        row = articles.get(url, {})
        host = urlsplit(url).hostname.removeprefix("www.")
        publisher = ("Stock AI Analyst" if url in project_titles else
                     PUBLISHERS.get(urlsplit(url).hostname) or row.get("source") or host)
        title = project_titles.get(url) or row.get("title")
        if title:
            sources.append({"url": url, "publisher": publisher, "title": title})
    return sources


TOOLS = {fn.__name__: fn for fn in (get_market, get_prediction, get_live_news, web_search)}
