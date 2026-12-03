"""
Phase 3 historical news backfill for the SENSEX Market Direction Predictor.

Two-stage, resumable design:
  Stage A (fetch_and_cache_headlines): pulls raw headlines from GDELT's free
    Doc 2.0 API (no key required) in weekly chunks, checkpointed so a
    stop/restart never re-fetches a chunk that already succeeded. Rate-limit
    aware with exponential backoff on HTTP 429 -- GDELT's "1 request per 5
    seconds" limit appears to be enforced per egress IP, which in a shared
    sandbox environment can trigger 429s even when this script itself waits
    long enough, so failures are retried rather than assumed transient-safe.
  Stage B (build_daily_sentiment): reads the raw cache (no network calls,
    fast, fully rerunnable) and produces one sentiment row per TRADING day.

LEAKAGE RULE (CLAUDE.md): a date T's news feature may only use articles
published on or before T. Enforced here by windowing each trading day's
headlines to (previous_trading_day, T] -- i.e. everything published since the
last time the model would have "checked the news" up through end of day T,
never anything after T. This also means weekend/holiday news (e.g. a Saturday
RBI announcement) correctly rolls into the next trading day's window instead
of being invisible to the model.

Run: venv/Scripts/python.exe src/news_backfill.py
"""

import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from news_sentiment import get_sentiment  # noqa: E402

TECHNICAL_FEATURES_PATH = "data/technical_features.csv"
RAW_CACHE_PATH = "data/news_raw_gdelt_cache.csv"
CHECKPOINT_PATH = "data/.news_backfill_checkpoint.json"
OUTPUT_PATH = "data/news_sentiment_pilot.csv"

PILOT_MONTHS = 24  # "last 2 years" pilot scope
CHUNK_DAYS = 0  # DAILY chunks: chunk_end == chunk_start (inclusive span of CHUNK_DAYS+1 days). See DECISIONS.md D20.
GDELT_CAP = 250  # GDELT's hard maxrecords cap; a chunk returning this many is truncated (saturated)
FIRST_DAY_LOOKBACK = 5  # calendar-day buffer for the very first trading day's window

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
# EVENT-DRIVEN, not routine-chatter: deliberately excludes bare "Sensex"/"Nifty" index-name
# mentions (which mostly just restate what Close/Change already tell the model -- routine
# "Sensex closes at X" pieces are redundant with data we already have) and instead targets
# discrete, genuinely new information -- RBI policy moves, the Union Budget, corporate/
# regulatory scandals, and major global market shocks. See DECISIONS.md D17 for the full
# reasoning and the query-narrowing investigation that led here (three query variants were
# tested against GDELT's 250-record hard cap; even this narrower events-only query still
# saturates ~90-100% of the cap on a single week, so chunk size stays weekly -- see D18).
GDELT_QUERY = (
    '("RBI policy" OR "repo rate" OR "RBI governor" OR "Union Budget" '
    'OR "SEBI probe" OR "corporate scandal" '
    'OR "Federal Reserve" OR "global market crash") '
    "sourcecountry:India sourcelang:english"
)
BASE_SLEEP_SECONDS = 10  # generous spacing between EVERY chunk request (not just retries
                         # after a 429) -- raised from 6s to reduce how often we trigger
                         # the shared-IP rate limit in the first place, per Saif's direction
                         # to treat this as a patient multi-session job rather than
                         # optimizing for speed
MAX_RETRIES = 5
INITIAL_BACKOFF_SECONDS = 45  # raised from 15s -- 15/30/60/120s backoff still hit persistent
                              # 429s in the prior session's smoke test (likely shared-IP
                              # rate limiting), so starting higher and capping higher too
BACKOFF_CAP_SECONDS = 300


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_checkpoint() -> dict:
    if Path(CHECKPOINT_PATH).exists():
        return json.loads(Path(CHECKPOINT_PATH).read_text())
    return {"completed_chunks": []}


def _save_checkpoint(state: dict) -> None:
    Path(CHECKPOINT_PATH).write_text(json.dumps(state, indent=2))


def _fetch_chunk(chunk_start: date, chunk_end: date) -> list[dict]:
    params = {
        "query": GDELT_QUERY,
        "mode": "artlist",
        "format": "json",
        "maxrecords": 250,
        "startdatetime": chunk_start.strftime("%Y%m%d") + "000000",
        "enddatetime": chunk_end.strftime("%Y%m%d") + "235959",  # inclusive end of day (was 000000, which silently dropped the last day of every multi-day chunk)
        "sort": "datedesc",
    }
    delay = INITIAL_BACKOFF_SECONDS
    for attempt in range(1, MAX_RETRIES + 1):
        is_last_attempt = attempt == MAX_RETRIES

        def _wait_and_backoff() -> None:
            nonlocal delay
            if not is_last_attempt:
                time.sleep(delay)
                delay = min(delay * 2, BACKOFF_CAP_SECONDS)

        _log(f"    attempt {attempt}/{MAX_RETRIES}: requesting GDELT...")
        try:
            resp = requests.get(GDELT_URL, params=params, timeout=30)
        except requests.RequestException as e:
            _log(f"    attempt {attempt}/{MAX_RETRIES}: request error ({e!r})"
                 + ("" if is_last_attempt else f", waiting {delay}s before retry"))
            _wait_and_backoff()
            continue

        if resp.status_code == 200:
            try:
                data = resp.json()
            except ValueError:
                preview = resp.text[:150].replace("\n", " ")
                if "invalid query" in preview.lower():
                    # a permanent, non-retryable error (e.g. a malformed/zero-length date
                    # range) -- GDELT will reject this identically every time, so retrying
                    # would just burn the full backoff schedule for nothing.
                    _log(f"    attempt {attempt}/{MAX_RETRIES}: PERMANENT error from GDELT, "
                         f"not retrying: {preview!r}")
                    return "invalid_query"  # distinct sentinel: caller must not retry this chunk
                _log(f"    attempt {attempt}/{MAX_RETRIES}: HTTP 200 but non-JSON body "
                     f"(likely rate-limit text): {preview!r}"
                     + ("" if is_last_attempt else f" -- waiting {delay}s before retry"))
                _wait_and_backoff()
                continue
            _log(f"    attempt {attempt}/{MAX_RETRIES}: success ({len(data.get('articles', []))} articles)")
            return data.get("articles", [])

        _log(f"    attempt {attempt}/{MAX_RETRIES}: HTTP {resp.status_code}"
             + ("" if is_last_attempt else f" -- waiting {delay}s before retry"))
        _wait_and_backoff()
    _log(f"    giving up on chunk {chunk_start}..{chunk_end} after {MAX_RETRIES} attempts")
    return None  # signals failure, distinct from "succeeded with 0 articles"


def fetch_and_cache_headlines(start: date, end: date) -> None:
    state = _load_checkpoint()
    completed = set(state["completed_chunks"])

    cache_rows = []
    if Path(RAW_CACHE_PATH).exists():
        cache_rows.append(pd.read_csv(RAW_CACHE_PATH))

    chunk_start = start
    n_chunks = 0
    n_fetched = 0
    n_already_done = 0
    n_newly_completed = 0
    n_failed = 0
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS), end)
        chunk_key = chunk_start.isoformat()
        # Always strictly past chunk_end, in every branch below -- guarantees forward
        # progress each iteration so no combination of outcomes can loop forever on the
        # same (or a zero-length) date range. This is what a boundary bug produced in
        # the prior smoke test: chunk_start == chunk_end == `end` recreated the same
        # zero-length chunk every iteration, which GDELT then permanently rejected.
        next_chunk_start = chunk_end + timedelta(days=1)
        n_chunks += 1
        if chunk_key in completed:
            n_already_done += 1
            chunk_start = next_chunk_start
            continue

        _log(f"  fetching {chunk_start} .. {chunk_end}")
        articles = _fetch_chunk(chunk_start, chunk_end)
        time.sleep(BASE_SLEEP_SECONDS)

        if articles == "invalid_query":
            # permanent, non-retryable rejection (e.g. a malformed/zero-length range) --
            # mark completed so we never waste a retry schedule on it again.
            _log(f"    marking permanently-invalid chunk as done (no data possible): {chunk_start}..{chunk_end}")
            completed.add(chunk_key)
            state["completed_chunks"] = sorted(completed)
            _save_checkpoint(state)
            n_newly_completed += 1
            chunk_start = next_chunk_start
            continue

        if articles is None:
            _log(f"    FAILED (will retry on next run): {chunk_start}")
            n_failed += 1
            chunk_start = next_chunk_start
            continue

        rows = []
        for a in articles:
            seendate = a.get("seendate", "")
            try:
                article_date = datetime.strptime(seendate[:8], "%Y%m%d").date().isoformat()
            except ValueError:
                continue
            rows.append({
                "article_date": article_date,
                "seendate": seendate,
                "title": a.get("title", ""),
                "domain": a.get("domain", ""),
                "language": a.get("language", ""),
                "url": a.get("url", ""),
            })
        if rows:
            cache_rows.append(pd.DataFrame(rows))
        n_fetched += len(rows)
        _log(f"    got {len(rows)} articles")
        if len(articles) >= GDELT_CAP:
            _log(f"    WARNING: chunk {chunk_key} hit the {GDELT_CAP}-record cap -- TRUNCATED/saturated")
            state.setdefault("saturated_chunks", [])
            if chunk_key not in state["saturated_chunks"]:
                state["saturated_chunks"].append(chunk_key)

        completed.add(chunk_key)
        state["completed_chunks"] = sorted(completed)
        _save_checkpoint(state)
        n_newly_completed += 1

        if cache_rows:
            combined = pd.concat(cache_rows, ignore_index=True).drop_duplicates(subset=["url"])
            combined.to_csv(RAW_CACHE_PATH, index=False)
            cache_rows = [combined]

        chunk_start = next_chunk_start

    _log(f"Stage A done: {n_chunks} chunks in this run's range "
         f"({n_already_done} already done from a prior run, {n_newly_completed} newly completed, "
         f"{n_failed} FAILED and will retry on next run), {n_fetched} new articles fetched this run. "
         f"({len(completed)} chunks completed overall, across all runs.)")
    if n_failed:
        _log(f"NOTE: {n_failed} chunk(s) failed after {MAX_RETRIES} retries each -- re-running this "
             f"function will retry only those, not re-fetch anything already completed.")


def build_daily_sentiment(start: date, end: date) -> None:
    if not Path(RAW_CACHE_PATH).exists():
        raise FileNotFoundError(f"{RAW_CACHE_PATH} not found -- run Stage A first")

    raw = pd.read_csv(RAW_CACHE_PATH)
    raw = raw[raw["language"] == "English"]
    raw["article_date"] = pd.to_datetime(raw["article_date"]).dt.date

    tf = pd.read_csv(TECHNICAL_FEATURES_PATH)
    tf["Date"] = pd.to_datetime(tf["Date"]).dt.date
    trading_dates = sorted(d for d in tf["Date"] if start <= d <= end)

    rows = []
    prev_trading_date = None
    for d in trading_dates:
        window_start = prev_trading_date if prev_trading_date is not None else d - timedelta(days=FIRST_DAY_LOOKBACK)
        day_articles = raw[(raw["article_date"] > window_start) & (raw["article_date"] <= d)]
        headlines = day_articles["title"].dropna().tolist()

        score, tags = get_sentiment(headlines)
        rows.append({
            "Date": d.isoformat(),
            "news_sentiment_score": score,
            "news_event_tags": ";".join(tags),
            "news_headline_count": len(headlines),
        })
        prev_trading_date = d

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_PATH, index=False)

    n_missing = out["news_sentiment_score"].isna().sum()
    _log(f"Stage B done: {len(out)} trading days, {n_missing} with zero headlines (no news available), "
         f"saved to {OUTPUT_PATH}")
    print(out["news_headline_count"].describe(), flush=True)


def main() -> None:
    end = date.today()
    tf_max = pd.to_datetime(pd.read_csv(TECHNICAL_FEATURES_PATH)["Date"]).max().date()
    end = min(end, tf_max)
    start = end - timedelta(days=PILOT_MONTHS * 30)

    _log(f"Pilot window: {start} to {end}")
    _log("Stage A: fetching + caching raw headlines from GDELT...")
    fetch_and_cache_headlines(start, end)

    _log("")
    _log("Stage B: building daily sentiment from cache...")
    build_daily_sentiment(start, end)


if __name__ == "__main__":
    main()
