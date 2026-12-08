"""Compare unadjusted Yahoo closes against the clean training source, including coverage."""
import argparse
import json
from pathlib import Path
import tempfile
import pandas as pd
import yfinance as yf
from src.live_prices import ROOT, PUBLISHERS, report_quotes, verify, yahoo_quotes
from src.live_news import fetch_reports, closing_reports

def compare():
    yf.set_tz_cache_location(tempfile.mkdtemp(prefix="sensex-yahoo-audit-"))
    clean=pd.read_csv(ROOT/"data/clean_sensex_data.csv",index_col="Date",parse_dates=["Date"]).Close
    clean=clean.loc["2021-01-01":"2026-09-01"].rename("clean")
    yahoo=yf.Ticker("^BSESN").history(start="2021-01-01",end="2026-09-02",auto_adjust=False).Close.rename("yahoo")
    if yahoo.empty:
        raise RuntimeError("No Yahoo history returned")
    yahoo.index=yahoo.index.tz_localize(None)
    frame=pd.concat([clean,yahoo],axis=1)
    frame["absolute_pct_difference"]=100*(frame.yahoo/frame.clean-1).abs()
    target=ROOT/"results/news/yahoo_close_audit.csv"
    frame.to_csv(target)
    print(frame.count(), "above tolerance", (frame.absolute_pct_difference>0.05).sum())
    print(frame.nlargest(5,"absolute_pct_difference"))

def compare_export(path):
    official = pd.read_csv(path, usecols=["Date", "Close"])
    official["Date"] = pd.to_datetime(official.Date,format="%d-%B-%Y").dt.date
    official = official.sort_values("Date").set_index("Date")
    if not official.index.is_unique:
        raise ValueError("Duplicate official dates")
    start, end = official.index.min(), official.index.max()
    yahoo = yahoo_quotes(start,end)
    official["yahoo"] = official.index.map({q.day:q.close for q in yahoo})
    official["abs_pct"] = (official.yahoo / official.Close - 1).abs()*100
    output = ROOT/"results/news"
    official.to_csv(output/"bse_yahoo_comparison.csv")
    print("Official / matched / above 0.05%:", len(official),official.yahoo.count(),(official.abs_pct>0.05).sum())
    print("Missing Yahoo:",list(official.index[official.yahoo.isna()]))
    print(official.nlargest(3,"abs_pct"))

    sessions = official.tail(5).index
    rows = fetch_reports()
    reports = closing_reports(rows,sessions.min(),end)
    quotes = report_quotes(sessions.min(),end,reports)
    records = []
    for day in sessions:
        items = {r["url"] for r in rows if r.get("feed_host") in PUBLISHERS and r["published"].date()==day}
        parsed = [q for q in quotes if q.day==day]
        result = verify(day,parsed)
        records.append(dict(Date=day, rss_items=len(items), parsed_reports=len(parsed),
                            verified_close=result["Close"] if result else None,
                            reports=json.dumps([dict(publisher=q.source,origin=q.origin,close=q.close,url=q.url)
                                                for q in parsed])))
    coverage = pd.DataFrame(records)
    coverage.to_csv(output/"recent_report_coverage.csv",index=False)
    print(coverage.drop(columns="reports").to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path)
    args = parser.parse_args()
    if args.export:
        compare_export(args.export)
    else:
        compare()
