"""
D30: PROFILE the Times of India headlines file. No features, no sentiment, no modelling.
Answers: date range/format, volume per year, 'unknown' category share, top categories, how many
keyword-matching headlines fall in each trading-day window, coverage jumps, and filter quality.

Timing convention (D26): a trading day T's window is (previous trading day, T] by date, so
weekend/holiday headlines roll forward into the next trading day. Windows use the SENSEX trading
calendar from data/clean_sensex_data.csv.

Run (isolated mode, the data file is untrusted input):
  venv/Scripts/python.exe -I src/toi_profile.py
"""
import re
import numpy as np
import pandas as pd

SRC = "data/external/india-news-headlines.csv"
CAL = "data/clean_sensex_data.csv"
OUT_MD = "results/news/toi_profile.md"
OUT_YEAR = "results/news/toi_per_year.csv"
OUT_CAT = "results/news/toi_categories.csv"
OUT_TERM = "results/news/toi_keyword_terms.csv"
SEED = 42

# keyword list FIXED here, before looking at any model result. Acronyms are case-sensitive whole words.
KW_CI = ["repo rate", "reverse repo", "sensex", "nifty", "inflation", "rupee", "budget", "crude oil",
         "stock market", "share market", "interest rate", "monetary policy", "fiscal deficit", "forex",
         "disinvestment"]
KW_CS = ["RBI", "SEBI", "GDP", "FII", "FIIs", "Fed", "IMF", "GST"]
RX_CI = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in KW_CI) + r")\b", re.I)
RX_CS = re.compile(r"\b(?:" + "|".join(KW_CS) + r")\b")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    out = []
    P = lambda s="": (print(s, flush=True), out.append(s))

    raw = pd.read_csv(SRC, dtype=str, keep_default_na=False)
    n = len(raw)
    P(f"# Times of India headlines: profile (D30)\n\nSource file: `{SRC}`, {n:,} data rows. Columns: {list(raw.columns)}.\n")

    # ---- 1. dates
    d = pd.to_datetime(raw["publish_date"], format="%Y%m%d", errors="coerce")
    bad = int(d.isna().sum())
    raw["date"] = d
    P("## 1. Date range and format\n")
    P(f"- Parse with `%Y%m%d`: {n - bad:,} of {n:,} rows parse, **{bad} failures**. All values are 8 characters: "
      f"{bool((raw.publish_date.str.len() == 8).all())}.")
    P(f"- First publish_date: **{d.min().date()}**; last: **{d.max().date()}**.")
    P(f"- Distinct dates: {d.nunique():,}; calendar days in range: {(d.max() - d.min()).days + 1:,}; "
      f"days with no headline at all: {(d.max() - d.min()).days + 1 - d.nunique():,}.")
    P(f"- Empty headline_text rows: {int((raw.headline_text.str.strip() == '').sum()):,}; exact duplicate (date, headline) rows: "
      f"{int(raw.duplicated(['publish_date', 'headline_text']).sum()):,}.\n")
    raw = raw[~d.isna()].copy()
    raw["year"] = raw["date"].dt.year

    # ---- 2. per-year volume and 'unknown'
    py = raw.groupby("year").agg(headlines=("headline_text", "size"), days_with_news=("date", "nunique"),
                                 unknown=("headline_category", lambda s: (s == "unknown").mean() * 100))
    py["per_day"] = (py.headlines / py.days_with_news).round(1)
    py["yoy_change_pct"] = (py.headlines.pct_change() * 100).round(0)

    # ---- 3. categories
    cat = raw["headline_category"].value_counts()
    top = pd.DataFrame({"category": cat.index[:30], "headlines": cat.values[:30], "share_pct": (cat.values[:30] / len(raw) * 100).round(2)})
    cat.rename("headlines").rename_axis("category").reset_index().to_csv(OUT_CAT, index=False)
    top_level = raw["headline_category"].str.split(".").str[0].value_counts().head(15)

    # ---- 4. keyword matches
    txt = raw["headline_text"]
    m_ci = txt.str.contains(RX_CI)
    m_cs = txt.str.contains(RX_CS)
    raw["kw"] = (m_ci | m_cs).to_numpy()
    hit = raw[raw.kw].copy()
    terms = []
    for k in KW_CI:
        terms.append((k, int(hit.headline_text.str.contains(rf"\b{re.escape(k)}\b", flags=re.I, regex=True).sum())))
    for k in KW_CS:
        terms.append((k, int(hit.headline_text.str.contains(rf"\b{k}\b", regex=True).sum())))
    tdf = pd.DataFrame(terms, columns=["term", "headlines"]).sort_values("headlines", ascending=False)
    tdf.to_csv(OUT_TERM, index=False)

    # trading-day windows (previous trading day, T]
    cal = pd.to_datetime(pd.read_csv(CAL, usecols=["Date"])["Date"]).sort_values().reset_index(drop=True)
    edges = cal.to_numpy()
    def to_window(dates: pd.Series) -> pd.Series:
        pos = np.searchsorted(edges, dates.to_numpy(), side="left")  # first trading day >= date
        ok = pos < len(edges)
        r = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
        r[ok] = edges[pos[ok]]
        return r
    hit["tday"] = to_window(hit["date"])
    allw = raw.assign(tday=to_window(raw["date"]))
    cnt = hit.dropna(subset=["tday"]).groupby("tday").size()
    allc = allw.dropna(subset=["tday"]).groupby("tday").size()
    td = pd.DataFrame({"trading_day": cal})
    td = td[(td.trading_day >= "2001-01-02") & (td.trading_day <= d.max())]
    td["kw_hits"] = td.trading_day.map(cnt).fillna(0).astype(int)
    td["all_headlines"] = td.trading_day.map(allc).fillna(0).astype(int)
    td["year"] = td.trading_day.dt.year
    g = td.groupby("year")
    ky = pd.DataFrame({
        "trading_days": g.size(),
        "kw_median": g.kw_hits.median(), "kw_p10": g.kw_hits.quantile(.1), "kw_p90": g.kw_hits.quantile(.9),
        "kw_mean": g.kw_hits.mean().round(2),
        "zero_hit_days_pct": g.kw_hits.apply(lambda s: (s == 0).mean() * 100).round(1),
    })
    py = py.join(ky, how="left")
    py["kw_headlines"] = hit.groupby("year").size()
    py["kw_share_pct"] = (py.kw_headlines / py.headlines * 100).round(2)
    py["unknown"] = py["unknown"].round(1)
    py["window_headlines_median"] = g.all_headlines.median()
    py.reset_index().to_csv(OUT_YEAR, index=False)

    P("## 2. Headlines per year and share of `unknown` category\n")
    P(md_table(py.reset_index()[["year", "headlines", "per_day", "yoy_change_pct", "unknown"]].rename(
        columns={"per_day": "headlines/day", "yoy_change_pct": "YoY %", "unknown": "% unknown"})))
    P(f"\nOverall `unknown`: {(raw.headline_category == 'unknown').mean() * 100:.1f}% of all headlines; "
      f"distinct category values: {cat.size:,}.\n")
    P("## 3. Top 30 categories overall\n")
    P(md_table(top)); P()
    P("Top-level category (text before the first dot), top 15:\n")
    P(md_table(top_level.rename_axis("top_level").reset_index().rename(columns={"count": "headlines"})))
    P("\n## 4. Keyword-matching headlines\n")
    P(f"Keyword list (fixed before modelling). Case-insensitive whole words/phrases: {KW_CI}. Case-sensitive acronyms: {KW_CS}.\n")
    P(f"Total matches: **{len(hit):,}** of {len(raw):,} headlines ({len(hit) / len(raw) * 100:.2f}%).\n")
    P("Matches per term (a headline can match several terms):\n"); P(md_table(tdf)); P()
    P("Per-year hits per trading-day window `(previous trading day, T]` (weekend/holiday headlines roll forward):\n")
    P(md_table(py.reset_index()[["year", "trading_days", "kw_headlines", "kw_share_pct", "kw_median", "kw_p10", "kw_p90", "zero_hit_days_pct"]].rename(
        columns={"kw_headlines": "kw headlines", "kw_share_pct": "% of headlines", "kw_median": "median/day", "kw_p10": "p10", "kw_p90": "p90",
                 "zero_hit_days_pct": "% days with 0 hits"})))
    # ---- 5. coverage flags
    P("\n## 5. Coverage problems and volume drift\n")
    flags = py[(py.yoy_change_pct.abs() > 40)].reset_index()[["year", "headlines", "yoy_change_pct"]]
    P("Years where total headline volume changed by more than 40% versus the previous year:\n")
    P(md_table(flags) if len(flags) else "(none)")
    mo = raw.groupby(raw.date.dt.to_period("M")).size()
    r = mo / mo.rolling(12, min_periods=6).median().shift(1)
    jumps = r[(r > 1.8) | (r < 0.5)]
    P(f"\nMonths whose volume is more than 1.8x or less than 0.5x the trailing 12-month median: {len(jumps)}"
      + (": " + ", ".join(f"{k} ({v:.2f}x)" for k, v in jumps.items()) if len(jumps) else ""))
    # level shift in the keyword headline series: ratio of keyword share to overall volume
    P(f"\nCorrelation across years between total headlines/day and keyword hits/day (median): "
      f"{py['per_day'].corr(py['kw_median']):.2f}. Keyword share of headlines ranges from {py.kw_share_pct.min():.2f}% to {py.kw_share_pct.max():.2f}%.")
    P(f"Trading days with at least one headline in the window but zero keyword hits (all years): {(td.kw_hits.eq(0) & td.all_headlines.gt(0)).mean() * 100:.1f}%; "
      f"trading days with no headline at all in the window: {(td.all_headlines == 0).mean() * 100:.2f}%.")
    # ---- 6. samples
    rng = np.random.default_rng(SEED)
    yrs = sorted(rng.choice(hit.year.unique(), size=10, replace=False))
    P("\n## 6. Ten random keyword-matched headlines, one per sampled year (seed 42)\n")
    rows = []
    for y in yrs:
        s = hit[hit.year == y].sample(1, random_state=SEED + int(y)).iloc[0]
        t = s.headline_text
        mt = sorted({m.group(0) for m in RX_CI.finditer(t)} | {m.group(0) for m in RX_CS.finditer(t)})
        rows.append(dict(date=str(s.date.date()), category=s.headline_category, matched=", ".join(mt), headline=t))
    P(md_table(pd.DataFrame(rows)))
    # noise-prone terms: show 5 'budget' samples and 3 'GST'/'Fed' samples
    P("\nExtra spot-check of the noisiest-looking terms (3 random headlines each):\n")
    for k, ci in (("budget", True), ("Fed", False), ("GST", False)):
        sub = hit[hit.headline_text.str.contains(rf"\b{k}\b", flags=re.I if ci else 0, regex=True)]
        P(f"- `{k}` ({len(sub):,} matches):")
        for _, s in sub.sample(3, random_state=SEED).iterrows():
            P(f"  - {s.date.date()} [{s.headline_category}] {s.headline_text}")
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
