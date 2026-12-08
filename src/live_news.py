"""Timestamped news discovery and shadow sentiment. Sources are credited, never substituted."""
import html
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

from src.live_prices import PUBLISHERS
from src.news_sentiment import get_sentiment
from src.toi_filter import KEYWORDS, REPORT

IST = ZoneInfo("Asia/Kolkata")
FEEDS = {
    "Google News":"https://news.google.com/rss/search?q=Sensex+OR+Nifty+OR+RBI+OR+budget+OR+rupee+when:1d&hl=en-IN&gl=IN&ceid=IN:en",
    "economictimes.indiatimes.com":"https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "ET stocks":"https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "ET stock news":"https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146843.cms",
    "www.moneycontrol.com":"https://www.moneycontrol.com/rss/marketreports.xml",
    "www.business-standard.com":"https://www.business-standard.com/rss/markets-106.rss",
    "www.livemint.com":"https://www.livemint.com/rss/markets",
}
_cache = None
_expires = 0
_lock = Lock()


def timestamp(value, local_zone=None):
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        stamp = parsedate_to_datetime(value)
    if stamp.tzinfo is None:
        if local_zone is None:
            raise ValueError("Missing publication timezone")
        stamp=stamp.replace(tzinfo=local_zone)
    return stamp.astimezone(IST)


def rss(name, url):
    response = requests.get(url, timeout=6)
    response.raise_for_status()
    rows = []
    for item in ET.fromstring(response.content).findall(".//item"):
        link = item.findtext("link","")
        publisher = item.find("source")
        source = urlsplit(publisher.get("url","") if publisher is not None else link).hostname
        if not source or urlsplit(link).scheme not in ("https","http"):
            continue
        try:
            published = timestamp(item.findtext("pubDate",""))
        except (ValueError,TypeError):
            continue
        title = html.unescape(item.findtext("title","")).strip()
        if name=="Google News" and publisher is not None:
            title = title.removesuffix(" - "+(publisher.text or ""))
        content = item.findtext("{http://purl.org/rss/1.0/modules/content/}encoded") or item.findtext("description","")
        body = BeautifulSoup(content,"html.parser").get_text(" ",strip=True)
        credit = " ".join(node.text or "" for node in item if node.tag.split("}")[-1] in {"creator", "author"})
        rows.append(dict(title=title, published=published, source=source, url=link, text=title+". "+body,
                         credit=credit, feed_host=urlsplit(url).hostname))
    return rows


def closing_reports(rows, start, end):
    """Follow publisher RSS links when the feed carries only a headline or synopsis."""
    candidates = {}
    for row in rows:
        if (row.get("feed_host") not in PUBLISHERS or row["source"] != row["feed_host"]
                or not start <= row["published"].date() <= end
                or row["published"].hour < 15 or "/liveblog/" in row["url"]):
            continue
        if re.search(r"Sensex|Nifty|benchmark|market clos|closing bell|rupee", row["text"], re.I):
            candidates[row["url"]] = row

    def read(row):
        try:
            response = requests.get(row["url"], timeout=6, allow_redirects=False)
            if response.status_code != 200:
                return row
            soup = BeautifulSoup(response.content, "html.parser")
            body = soup.select_one('[itemprop="articleBody"], article')
            if body is None:
                return row
            author = soup.select_one('meta[name="author"]')
            byline = author.get("content", "") if author else ""
            credits = soup.select('[data-name="art-details"], [itemprop="author"], [rel="author"], .byline')
            byline += " " + " ".join(node.get_text(" ", strip=True) for node in credits)

            # Ignore later-day rewrites when attributing the closing statement.
            modified = soup.select_one('meta[property="article:modified_time"],meta[itemprop="dateModified"]')
            if modified and timestamp(modified["content"]).date() != row["published"].date():
                return row
            return dict(row, text=row["text"]+"\n"+body.get_text(" ",strip=True),
                        credit=row.get("credit","")+" "+byline)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(read, candidates.values()))


def article(url, title, publishers):
    source = urlsplit(url).hostname
    if source not in publishers or urlsplit(url).scheme!="https":
        return None
    page = requests.get(url,timeout=5,allow_redirects=False)
    if page.status_code!=200:
        return None
    soup = BeautifulSoup(page.content,"html.parser")
    published = soup.select_one('meta[property="article:published_time"]')
    body = soup.find("article")
    if not published or not body:
        return None
    return dict(title=title,source=source,url=url,published=timestamp(published["content"]),
                text="\n".join(p.get_text(" ",strip=True) for p in body.find_all("p")))


def search(kind, publishers):
    if kind=="GDELT":
        r=requests.get("https://api.gdeltproject.org/api/v2/doc/doc",params={
            "query":"(Sensex OR Nifty OR RBI OR rupee OR \"Union Budget\") sourcelang:english",
            "format":"json","mode":"ArtList","timespan":"1d","maxrecords":20},timeout=5)
    else:
        key=os.environ.get("TAVILY_API_KEY")
        if not key:
            return []
        r=requests.post("https://api.tavily.com/search",headers={"Authorization":"Bearer "+key},
                        json={"query":"India Sensex Nifty RBI budget rupee","topic":"news","days":1,"max_results":5},timeout=6)
    r.raise_for_status()
    entries=r.json().get("articles" if kind=="GDELT" else "results",[])
    rows=[]
    for entry in entries[:8]:
        found=article(entry["url"],entry["title"],publishers)
        if found:
            rows.append(found)
    return rows


def fetch_reports():
    jobs = [(name, lambda name=name,url=url: rss(name,url)) for name,url in FEEDS.items()]
    jobs.append(("GDELT",lambda:search("GDELT",PUBLISHERS)))
    def safe(job):
        try:
            return job[1]()
        except (requests.RequestException,ValueError,KeyError,TypeError,ET.ParseError) as exc:
            logging.warning("News source %s unavailable (%s)",job[0],type(exc).__name__)
            return []
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=[r for batch in pool.map(safe,jobs) for r in batch if r["source"] in PUBLISHERS]
    if os.getenv("TAVILY_API_KEY") and not select(rows,datetime.now(IST))["available"]:
        rows.extend(safe(("Tavily",lambda:search("Tavily",PUBLISHERS))))
    return rows


def select(rows, now, since=None):
    since = since or now-timedelta(hours=24)
    items=[]
    titles,links=set(),set()
    for r in sorted(rows,key=lambda x:x["published"],reverse=True):
        title=r["title"]
        norm=re.sub(r"\W+"," ",title.casefold()).strip()
        link=r["url"].split("?utm_")[0]
        if (not since < r["published"] <= now or not KEYWORDS.search(title) or REPORT.search(title)
                or norm in titles or link in links):
            continue
        titles.add(norm)
        links.add(link)
        items.append({"title":title,"published":r["published"].isoformat(),"source":r["source"],
                      "url":r["url"],"sentiment":get_sentiment([title])[0]})
    mean,_=get_sentiment([i["title"] for i in items])
    return {"available":bool(items),"updated_at":now.isoformat(),"items":items,"sentiment_mean":mean,
            "count":len(items) if items else None,"sources":sorted({i["source"] for i in items})}


def live_news():
    global _cache,_expires
    with _lock:
        if monotonic()>=_expires:
            _cache=select(fetch_reports(),datetime.now(IST))
            _expires=monotonic()+900
        return _cache
