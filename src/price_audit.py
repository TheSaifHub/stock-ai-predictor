"""Compare unadjusted Yahoo closes against the clean training source, including coverage."""
from pathlib import Path
import tempfile
import pandas as pd
import yfinance as yf
from src.live_prices import ROOT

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

if __name__=="__main__":
    compare()
