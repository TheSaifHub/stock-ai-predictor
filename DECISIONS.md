# Decisions Log

One entry per meaningful decision and its reasoning. Kept separate from `memory.md` so it stands alone as a clean artifact of *why* the data/model looks the way it does.

---

## Phase 2 — Cleaning & Transformation

### D1. Column renaming
**Decision:** renamed raw headers to match the schema already documented in CLAUDE.md: `Points Change`→`Points_Change`, `Change(%)`→`Change`, `Volume(Cr.)`→`Volume_Cr`, `Turnover (Rs.Cr.)`→`Turnover_Rs_Cr`, `P/E`→`PE`, `P/B`→`PB`, `Div Yield`→`Div_Yield`. `Date`, `Open`, `High`, `Low`, `Close` unchanged.
**Why:** slashes/parens/spaces in column names are awkward and error-prone in pandas (`df['P/E']` vs `df.P/E`), and this exact mapping was already the intended target schema.

### D2. Date parsing and sort order
**Decision:** parsed `Date` from `D-Month-YYYY` text to datetime, sorted ascending, then wrote back out as `YYYY-MM-DD` string in the final CSV (not a raw pandas timestamp, to keep the file portable/human-readable).
**Why:** the raw file was already sorted ascending (verified in Phase 1), but the cleaning script re-sorts explicitly rather than assuming — this makes the script correct even if a future raw-data refresh isn't pre-sorted.

### D3. Duplicate check
**Decision:** the cleaning script hard-fails (raises) if it finds any duplicate rows or duplicate dates after sorting.
**Why:** Phase 1 profiling confirmed zero duplicates in the current raw file. Since raw data could change on a future refresh, the script asserts this invariant rather than silently continuing if it's ever violated — a duplicate date would corrupt the time-series shift logic used everywhere downstream (targets, forward returns, rolling windows).

### D4. `Volume_Cr` missingness — split by run-length, not by a single "pre-2005" cutoff
**Decision:** treated missing `Volume_Cr` values as two structurally different groups, based on the length of each consecutive missing run (verified against the actual raw file, not assumed):
- **Structural gaps (rows in a missing-run longer than 5 trading days):** four runs totaling 1,390 rows — one dominant 1,326-row block from 2000-01-03 to 2005-04-12 (volume simply wasn't recorded in this early era), plus a 51-row and two smaller (7-row, 6-row) runs through 2005-07-14 as reporting ramped up. Left as `NaN`. `Volume_Cr_available` = 0.
- **Scattered short gaps (runs of ≤5 trading days):** 94 rows total, in 84 separate 1–3-day runs spread from 2012-04-28 through 2023-08-14 — isolated data-provider glitches in an otherwise dense modern-era series. Linearly interpolated between the real neighboring values. `Volume_Cr_available` = 0 (the flag marks whether the *original* value was reported, regardless of whether we later filled it).
**Why:** Phase 1 profiling initially only flagged "pre-2005" concentration, but re-checking run lengths showed a long scattered tail through 2023 that a pure date-cutoff rule would have mishandled — either leaving recoverable short modern gaps as NaN for no good reason, or (worse) linearly interpolating across the multi-year 2000–2005 gap, which would fabricate volume figures across a completely different market era/scale. The run-length threshold of 5 trading days was chosen because it's the exact gap in the observed distribution for this file: every structural-era run is ≥6 days, every scattered modern-era run is ≤3 days — nothing sits near the boundary, so 5 is a safe, non-arbitrary cut. A single boolean flag (rather than blindly imputing across the whole history, as CLAUDE.md explicitly warns against) preserves the ability for Phase 3/4 to know exactly which values are original vs. filled.

### D5. `Turnover_Rs_Cr` missingness — same run-length logic, independent flag
**Decision:** same approach as D4, applied independently (its missing pattern is not a strict subset of `Volume_Cr`'s — most `Volume_Cr`-missing rows *do* have `Turnover_Rs_Cr` present):
- **Structural gap:** one 106-row run, 2000-01-03 to 2000-06-06 (turnover reporting started a few months into the file, well before volume reporting did). Left `NaN`, `Turnover_Rs_Cr_available` = 0.
- **Scattered short gaps:** 94 rows across the same kind of isolated 1–3 day runs, 2017–2022. Linearly interpolated, `Turnover_Rs_Cr_available` = 0.
**Why:** confirmed via direct overlap check that `Turnover_Rs_Cr` missingness is its own pattern, not derivable from `Volume_Cr`'s flag — of the 1,484 `Volume_Cr`-missing rows, only 200 also lack `Turnover_Rs_Cr`; the reverse (turnover missing but volume present) never happens. A shared flag would have been wrong.

### D6. Outliers in price/change columns — kept, not removed
**Decision:** no outlier removal or capping applied to `Open`/`High`/`Low`/`Close`/`Points_Change`/`Change`.
**Why:** the large single-day moves in this data (e.g., `Change` ranging from -13.15% to +17.34%) are real market shocks — verified in Phase 1's regime analysis (2008 financial crisis, 2020 COVID crash, dot-com-era decline) — not data entry errors. Removing them would delete exactly the signal a direction-prediction model needs to learn from; CLAUDE.md is explicit that this class of outlier should be documented and kept, not scrubbed.

### D7. No changes needed for `PE`, `PB`, `Div_Yield`, `Open`, `High`, `Low`, `Close`, `Points_Change`, `Change`
**Decision:** these columns pass through unchanged (aside from the rename in D1).
**Why:** Phase 1 profiling found 0% missing values and no dtype issues in any of them.

### D8. Output format
**Decision:** saved to `data/clean_sensex_data.csv` with 14 columns (12 original + 2 availability flags), regenerable at any time by running `src/clean_data.py` against the read-only raw file.
**Why:** matches the file-map convention set by CLAUDE.md, keeps the raw file untouched, and keeps cleaning fully reproducible/scriptable rather than a one-off manual edit.

---

## Phase 3 — Feature Engineering (technical, first pass)

### D9. P/E percentile switched from full-sample quintiles to an expanding window
**Decision:** `PE_percentile` (in `src/feature_engineering.py`) is computed as the fraction of all `PE` values seen up to and including each row that are `<= today's PE`, using an incrementally-maintained sorted list (bisect) for O(n log n) performance. Verified with a truncation test: re-running the function on only the first third of the data reproduces identical values for every overlapping row (0 mismatches) — proof no row's value depends on data after it.
**Why:** the Phase 1 EDA's P/E-vs-forward-return analysis used fixed full-sample quintile cutoffs, which was explicitly flagged there as a lookahead if reused as a live feature (a live model can't know the P/E distribution's future values on the day it's making a prediction). This is the fix.

### D10. Real-time bear-market flag, not the Phase 1 regime table
**Decision:** `bear_market_flag` = 1 when today's drawdown from the expanding (running-max) all-time high is `<= -20%`, else 0 — computed independently per row using only past-and-current `Close` values. This is a different, stricter definition than the Phase 1 EDA's retrospective regime table, which marked an entire peak-to-recovery window (including the multi-month/year recovery leg) as "bear market." Sanity-checked: flag is 1 on 2009-03-09 and 2020-03-23 (known crash bottoms), 0 on 2017-06-15 (calm period); verified with the same truncation test (0 mismatches).
**Why:** the Phase 1 table's window end date (when a new all-time high is finally set) is future information relative to any date before that recovery actually happens — reusing that table as a feature would leak. The real-time definition only asks a question answerable at the time: "are we currently 20%+ below the highest close seen so far?" As a result it flags fewer days (22.39% of history vs. the much larger day-count implied by Phase 1's full recovery windows) and only 39.9% of RSI-oversold days fall inside it (vs. the ~69% reported in Phase 1's write-up) — expected, since Phase 1's coarser window also counted the recovery leg, where drawdown has usually already improved past -20%.

### D11. Technical feature set: only what Phase 1 evidence supports, nothing added by default
**Decision:** the Phase 3 technical feature set (first pass) is exactly three engineered features, no more:
- `PE_percentile` (expanding window, see D9) — strongest evidenced signal (-0.456 correlation with forward 1-year return in Phase 1).
- `RSI_overbought` (RSI > 70, standalone) — Phase 1 found this holds as a momentum-continuation signal in both bear and non-bear regimes, under both mean and median.
- `RSI_oversold_in_bear` (RSI < 30 AND `bear_market_flag` == 1) — Phase 1 found standalone RSI<30 blends two different behaviors (crash continuation vs. normal-dip bounce); interacting with the regime flag separates them.
**MA50/MA200 crossover was deliberately excluded** — Phase 1 found no meaningful edge (only 16 events each in 26 years, and the observed direction ran opposite to convention with too small a sample to trust either way).
**Why:** CLAUDE.md requires every feature to earn its place with evidence, not be added because it's a popular indicator. `PB` percentile, rolling volatility, and calendar (month/day-of-week) features have some Phase 1 support too but were intentionally held back from this first pass to keep the feature set minimal and independently verifiable one piece at a time — a candidate for a follow-up pass, not assumed into this one.

### D12. RSI implementation reused verbatim from Phase 1
**Decision:** `add_rsi()` uses the identical simple rolling-mean gain/loss formula validated in the Phase 1 notebook (not Wilder's smoothed variant). Regression-tested: mean 54.681, min 0.699, max 99.544, 14 NaN warm-up rows — exact match to the Phase 1 EDA output.
**Why:** consistency with the already-verified Phase 1 findings; introducing a different RSI variant here would invalidate the evidence trail that justified including `RSI_overbought`/`RSI_oversold_in_bear` in the first place.

### D13b. Calendar and rolling-volatility features added; a data quirk surfaced along the way
**Decision:** added `month` and `day_of_week` (string categories, one-hot encoded at model-fitting time rather than baked in as dummy columns here) and `volatility_20d`/`volatility_60d` (annualized rolling std of daily returns, identical to the Phase 1 calculation). All verified leakage-free with the same truncation test (0 mismatches).
**Data note:** while building `day_of_week`, found **30 rows (0.45%) fall on a Saturday or Sunday** — legitimate distinct trading dates (no duplicates; confirmed in Phase 1/2), most plausibly special exchange sessions (e.g., 2020-02-01 and 2025-02-01 line up with India's Feb-1 Union Budget day, which BSE has held special weekend sessions for). This means the **Phase 1 seasonality chart silently excluded these 30 rows** via `.reindex(['Monday',...,'Friday'])` when displaying the day-of-week breakdown — the Monday–Friday numbers themselves are correct and unaffected, but the chart wasn't showing every trading day. Not treated as a bug to fix retroactively (the Mon-Fri findings stand), just logged for transparency. `day_of_week` keeps all 7 real categories rather than forcing weekend rows into an artificial bucket.
**Why:** Phase 1 found real (if mild) seasonal patterns for both month and day-of-week, and volatility clustering was one of the clearest findings in the whole EDA — both cross the bar for inclusion. Added in this order, separately from the first three features, so their individual contribution to the informal Logistic Regression sanity check can be isolated rather than conflated with the earlier P/E/RSI/regime features.

### D13. Output format
**Decision:** `src/feature_engineering.py` loads `data/clean_sensex_data.csv`, adds all engineered + intermediate columns (`PE_percentile`, `RSI`, `bear_market_flag`, `RSI_overbought`, `RSI_oversold_in_bear`), and saves the full result to `data/technical_features.csv`. Intermediate columns (`RSI`, `bear_market_flag`) are kept in the file even though they aren't final model inputs on their own.
**Why:** keeping the building-block columns makes the file self-documenting and easy to spot-check later, and costs nothing (small file, no performance concern at this row count). The news/sentiment pipeline (held off per Saif's instruction) will join onto this file by `Date` in a later step, not modify it in place.

---

## Phase 3 — News/sentiment pipeline

### D14. GDELT chosen as the historical headline source over free-tier news APIs
**Decision:** `src/news_backfill.py` fetches headlines from GDELT's Doc 2.0 API (free, no key). Evaluated as free-tier-only alternatives: NewsAPI.org (100 req/day, but historical search restricted to the last ~30 days on the free tier — 5-year history requires the paid Business plan), GNews (100 req/day, 10 articles/request, also only last 30 days of history free), and Marketaux (100 req/day, only 3 articles/request, historical access effectively unsupported on the free tier). None of the three can reach back further than about a month without paying — GDELT is the only free option that covers the 2-year (or eventual 26-year) window this project needs.
**Why:** the project is free/open-source by design (per the Stack table), and a pilot restricted to ~30 days would be too small a sample to draw a reliable signal/no-signal conclusion from — the same objection already raised against a small manual-search pilot. GDELT's English-language coverage from ~2017 onward is more than sufficient for the 2-year pilot and most of a future full backfill.

### D15. GDELT rate-limiting is unreliable and treated as a patient, resumable background job rather than a blocker to solve outright
**Decision:** GDELT's documented "1 request per 5 seconds" limit does not behave predictably in this sandboxed environment — manual testing and live smoke tests this session saw one chunk succeed on the first attempt, another succeed on a retry, and a third fail 10 consecutive times (across two separate runs, backoff reaching the 300s cap every time) with no clear cause. Rather than block progress on making GDELT fully reliable, the backfill is run as a **patient, multi-session background job**: baseline spacing between every chunk request was raised from 6s to 30s (not just retries after a 429 — every request, to reduce how often the limit is triggered in the first place), and the script accepts that some chunks will fail and need to be retried in a later invocation rather than requiring 100% success in one run. The two-stage design (Stage A: fetch+cache; Stage B: score from cache) means Stage B is deferred until Stage A's coverage is judged good enough, not run against a partially-empty cache.
**Why:** the checkpoint file (`data/.news_backfill_checkpoint.json`) already makes re-running the fetch stage safe and idempotent — re-invoking `fetch_and_cache_headlines()` over the same date range only retries chunks not yet marked complete. Given that, spending more session time trying to make a free, best-effort public API 100% reliable in one sitting isn't worth it; the resumability the script already has is the actual solution.

### D17. News feature redefined as event-driven sentiment, not routine daily market-chatter sentiment
**Decision:** the GDELT query was redesigned to deliberately exclude bare index-name mentions (`Sensex`, `Nifty`) and target only discrete events instead: RBI policy moves, the Union Budget, corporate/regulatory scandals (SEBI probes, etc.), and major global market shocks (Federal Reserve moves, global market crashes). Final query: `("RBI policy" OR "repo rate" OR "RBI governor" OR "Union Budget" OR "SEBI probe" OR "corporate scandal" OR "Federal Reserve" OR "global market crash") sourcecountry:India sourcelang:english`.
**Why:** this started as an attempt to reduce GDELT request volume (see D18), but Saif reframed it as a feature-quality improvement in its own right, not just a workaround: routine "Sensex closes at X" articles are almost entirely redundant with data the model already has (yesterday's `Close`/`Change`), while RBI/Budget/scandal/global-shock news is genuinely new information not captured anywhere else in the technical feature set. **This changes what `news_sentiment_score` actually represents** — it is event-driven sentiment (did something discrete and newsworthy happen, and was it received positively or negatively), not a general daily mood reading of financial media. This distinction must be stated explicitly in the model card later: a day with no detected events will show "no news available," which is a *feature* of this design (most days genuinely have no major event), not a data-quality gap to apologize for.
**Consequence:** a "quarterly results" term was tested and dropped from the query — even restricted to India-sourced English news, it matched enough routine per-company earnings coverage (Sept-Nov is Indian corporate earnings season) to saturate GDELT's result cap on its own, defeating the point of narrowing to genuinely discrete events. Corporate-earnings-driven sentiment may be worth a separate, more targeted feature in a later pass (e.g. scoped to specific large index-constituent companies), but is out of scope for this v1 event query.
**Retroactive fix:** 6 chunks already fetched under the old, broader query (covering 2024-09-19 through 2024-10-29) were purged from both the checkpoint and the raw cache and will be re-fetched under the new query, rather than left mixed in — leaving them would have silently blended two different definitions of "news sentiment" across different date ranges in the same column, correlated with *when* the backfill happened to reach them rather than anything about the dates themselves.

### D18. Chunk size stays weekly — query-narrowing does not create enough headroom under GDELT's 250-record cap for bigger windows
**Decision:** confirmed via GDELT's own documentation that `maxrecords` is a **hard cap of 250 per query with no pagination** — there is no way to retrieve more than 250 articles from a single call, ever. Checked our own cached weekly chunks and found 5 of 9 already at or within a few articles of that cap under the original broad query. Tested three progressively narrower query variants (dropping generic terms; events-only with "quarterly results"; events-only without it) against both a known-newsy week (the week of the Fed's September 2024 rate cut) and a deliberately ordinary week with no major event — **every single test landed at or within ~90% of the 250 cap**, regardless of query narrowness or how newsworthy the week was. Concluded that narrowing an OR-based keyword query is not an effective lever for this corpus (GDELT's full media index has enough daily volume that almost any moderately broad set of India-financial-news terms saturates a week), and reducing volume further would require a much more restrictive approach (e.g. named entities like the RBI governor's name, or domain-restricting to a handful of top-tier outlets) that wasn't pursued given the uncertain payoff and the cost of each test (5+ minutes of rate-limited validation per iteration).
**Why this means chunk size stays weekly (`CHUNK_DAYS = 7`):** switching to bi-weekly or monthly chunks would not simply return a smaller/thinner sample — because results are sorted `datedesc` and truncated at 250, a saturated bigger window would systematically drop the *earlier* days within it, silently biasing coverage toward the most recent portion of each window. That's a data-integrity problem, not just reduced sample size, so it was rejected even under time pressure. The original 12+ hour, patient multi-session pace (D15) stands — the query redesign (D17) is being kept for its own sake as a better feature, not because it solved the runtime problem.

### D16. Two real bugs fixed in `news_backfill.py` before trusting it with the real pilot run
**Decision/fixes:**
1. **Chunk-boundary infinite loop.** The original chunking loop advanced `chunk_start = chunk_end` after each iteration. At the final boundary this could recreate the exact same (zero-length) date range on the next iteration, which GDELT permanently rejects with "Invalid query end date." Because that rejection isn't a 429, the retry logic treated it as transient and would burn all 5 retries every time, forever, since the chunk was never marked complete and never advanced. Fixed by always advancing to `chunk_end + 1 day`, guaranteeing forward progress every iteration, plus added explicit detection of GDELT's "Invalid query" response as a **permanent, non-retryable** error that gets marked complete immediately (no data is possible for a malformed range, so there's nothing to gain from retrying it).
2. **Misleading progress summary.** The end-of-run log line compared `len(completed)` (the cumulative total across *all* runs ever) against `n_chunks` (this run's chunk count only) — two numbers that aren't meaningful to compare, and which coincidentally matched in one test (reporting "2/2 chunks completed" when one of those two chunks had actually failed all 5 retries). Fixed by tracking per-run counts (`already_done`, `newly_completed`, `failed`) separately from the cumulative total, and reporting both explicitly.
3. **Minor:** the retry loop slept the full backoff delay even after the final (5th) attempt failed, before giving up — wasting up to 5 minutes doing nothing. Fixed to skip the sleep after the last attempt.
**Why:** all three were caught by actually watching a live smoke test run (via the Monitor tool) rather than trusting the code by inspection — consistent with the project's established pattern (the Phase 1 MA-crossover bug was caught the same way, by treating a suspicious number as evidence rather than assuming correctness).

### D19. GDELT probe (2026-12-03): endpoint is reachable; the 429s look like load/spacing, not a query block or IP ban
**Decision:** before relaunching any backfill, sent exactly two requests for the same week (2024-09-11 to 2024-09-18), 8s apart, using the current event-driven `GDELT_QUERY` and a minimal `"Sensex"` query. The backfill was NOT launched.
**Results (observed, n=2):**
- Event-driven query: HTTP 200, valid JSON, 250 articles (the hard cap again), but the request took 29.8s.
- Minimal "Sensex" query: HTTP 429, plain-text body "Please limit requests to one every 5 seconds...", after 20.8s.
**Interpretation, stated cautiously:** the IP is not blocked, since a request succeeded. The event-driven query is not being rejected, since it returned data. The 429 on the second request came 8s after the first, which is longer than GDELT's stated 5s limit. Both requests were slow, which points to server-side load or a shared-egress limit rather than our pacing. Two requests cannot separate those causes, and the order of the two queries is confounded with the outcome, so this does not show that "Sensex" is treated differently.
**Why it matters:** the Session 2 failure of 15 of 15 attempts looks like a transient saturation, not a permanent block. Next step, if we resume the backfill, is to start it with the existing 30s spacing and watch the first few chunks. No code changes were made.

### D20. Backfill switched to DAILY chunks; daily probe was blocked by 429s and is NOT yet done (2026-12-03)
**Decision:** in `src/news_backfill.py`: `CHUNK_DAYS = 0` (one day per request), `BASE_SLEEP_SECONDS` 30 -> 10, and a saturation check that logs a WARNING and records `saturated_chunks` in the checkpoint whenever a chunk returns 250 articles. The existing 429 exponential backoff (45s doubling to a 300s cap, 5 attempts) is unchanged. The full backfill was NOT launched.
**Why daily:** D19 showed the event-driven query returns exactly 250 articles for one week. A capped result sorted `datedesc` drops the *earliest* days of the window, so weekly chunks systematically under-cover the start of each week.
**Bug found and fixed while doing this:** the old request used `enddatetime = chunk_end 00:00:00`, which excludes the whole `chunk_end` day, while the next chunk started at `chunk_end + 1 day`. So one day per weekly chunk was never requested. The end is now `chunk_end 23:59:59` (inclusive). The two pre-pilot checkpoint keys already stored (2024-01-08, 2024-02-01) were weekly chunks with the old gap, but they sit outside the pilot range and are now untracked.
**Daily probe result:** I tried 2024-09-19, 2024-10-09 and 2025-03-12. The first day failed 4 of 5 attempts with HTTP 429 (backoff up to 300s) before my probe timed out. A later single plain request for 2024-09-19 also returned 429 in 12s. **No daily article count was obtained, so I do not yet know whether any single day still hits 250.** The 429s show the endpoint is rate-limiting again after the 200 in D19, so D19's "transient" reading is only partly supported.
**Cost note:** at 10s spacing, ~730 daily requests is about 2 hours of sleeping, plus request time, plus any backoff.
**Open:** daily-count probe to be retried; if any single day is saturated, report before going further.

### D21. Phase 4 split design: final holdout, anchored folds, purge, warm-up handling (`src/wf_splits.py`)
**Final holdout:** `HOLDOUT_START = 2025-09-01`. The data ends 2026-09-01, so the holdout is the last 12 months (248 usable rows). The walk-forward folds run only on dates before it. `split_holdout()` returns an empty holdout unless `confirm_final_evaluation=True`, so it cannot be used by accident. It is to be evaluated exactly once, at the end.
**Folds:** expanding train window, 12-month test blocks, minimum 5 years of training. Blocks are anchored backward from the holdout boundary so each is a full 12 months. That gives 20 folds, 2005-09 to 2025-08.
**Purge:** the target is next-day direction, so the label of the last training row depends on the first test day's close. The last 1 training row before each test block (and before the holdout) is dropped. This is a one-day overlap, not feature leakage, but it is removed anyway.
**Warm-up NaNs:** rows with NaN in any chosen feature are dropped, not imputed. For the default features that is 60 rows (2000-01-03 to 2000-03-29: RSI 14, volatility_20d 20, volatility_60d 60), plus the final row, which has no next-day target. If a long window such as MA200 is added, it will drop automatically and be logged.
**Seed and boundaries:** seed 42; the fold boundaries are written to `results/phase4/folds.json`.
**No tuning in v1:** models use fixed documented defaults. Any later tuning happens inside each fold's training data only.
**News later:** `load_dataset(extra_features=...)` merges extra columns on Date. Rows without them are dropped, so technical-only and technical-plus-news can be compared on the identical date window.

### D22. GitHub repo visibility and the tracked raw SENSEX CSV (flag only, nothing untracked)
**Finding:** the repo `TheSaifHub/stock-ai-predictor` is **public** (`"private": false` from the GitHub API). The local `origin` URL still uses the old name `stock-ai-analyst`, which redirects. Two commits exist locally; the remote is at the first commit, so nothing from the latest commit has been pushed.
**Flag:** `data/SENSEX_01012000_02092026.csv` (and the derived `clean_sensex_data.csv` and `technical_features.csv`) are tracked, so they are already public on GitHub in the first commit. CLAUDE.md does not say the data may be redistributed. Please confirm the data source's terms. If redistribution is not allowed, the files would need untracking, and because they are already in the public history, removing them from history would need a rewrite plus a force push, which I will not do without explicit approval.
**Not changed:** the CSVs are still tracked, per your instruction.

### D23. News deferred; the "transient 429" reading from D19 is weakened (2026-12-03)
**Decision:** no further GDELT requests from me. Saif will retry GDELT himself at an off-peak time. The D19 probe got one 200, but the later daily probes (D20) returned 429 on every attempt, including a plain single request after a long pause. So the D19 "transient load" reading is only partly supported; two requests never separated load from a stricter shared-IP limit.
**Fallback sources for historical Indian financial headlines (research only, nothing implemented; found via web search, not verified by downloading anything):**
1. **Times of India headlines archive (Harvard Dataverse, mirrored on Hugging Face as `times_of_india_news_headlines`).**
   - Coverage: start of 2001 to mid-2020, about 3.3 million rows. I found no 2024-or-later version.
   - Text: yes. Fields are publish date, headline category and headline text, so VADER can score it.
   - Cost and limits: free, licensed CC0. Download is a one-off file, so there are no rate limits.
   - Caveats: it is all TOI headlines across every category, not only finance, so we would filter by category and event keywords. It does not cover our 2024-09 to 2026-09 pilot window. It would cover 2001 to 2020 training history. Two different Dataverse DOIs appeared in results, so check which record is current.
2. **GDELT GKG 2.x bulk files, or the same tables in BigQuery.**
   - Coverage: GKG 2.0 from February 2015, GKG 1.0 from 2013, as I understand it.
   - Text: **unsure.** I could not confirm that headline text is included. GKG is mainly themes, entities and a pre-computed tone score (V2Tone), keyed to a source URL. I recall that GKG 2.1 may carry a page title in its extras field, but this is unconfirmed. Check the GKG codebook before relying on it.
   - Cost and limits: the bulk files are free to download. BigQuery has a free monthly allowance of about 1 TiB of queries, per older sources, and one wide GKG query can use a terabyte or more. Verify current Google Cloud terms.
   - Caveats: using GDELT's own tone score would bypass VADER, which changes the v1 design. It is a different access path to the same provider, so the data may be the same content we are rate-limited on.
3. **Commercial or academic Indian finance headline datasets** (for example the Hugging Face `kdave/Indian_Financial_News`, the "NIFTY Financial News Headlines" paper dataset, and paid Economic Times feeds).
   - Coverage: **unknown for the first two.** The search results did not give the outlets or the years. A vendor Economic Times feed appears to offer only about the last 30 days plus records from February 2025, as a paid product.
   - Text: probably yes for the headline datasets, unconfirmed.
   - Cost and limits: the Hugging Face datasets are likely free, but I did not check their licences.
   - Caveats: needs checking one by one. Finance-specific sources are the best fit for the event-driven design in D17.
**Honest summary:** only the TOI archive is confirmed to have headline text and a clear free licence, but it ends in 2020, so it cannot fill the recent pilot window. Whether any of these gives 2021–2026 coverage is unresolved.

### D24. Fixed default model settings for Phase 4 v1 (`src/wf_models.py`, no tuning)
**Features (9):** `PE_percentile, RSI, bear_market_flag, RSI_overbought, RSI_oversold_in_bear, volatility_20d, volatility_60d` (numeric) plus `month, day_of_week` (one-hot, encoder fit on each fold's training rows only). LR scales the numeric columns, also fit per fold.
**Logistic Regression:** C=1.0, L2, lbfgs, max_iter=2000, seed 42. These are scikit-learn's defaults, kept as the interpretable baseline.
**Random Forest:** 300 trees, max_depth=4, min_samples_leaf=50, max_features="sqrt", seed 42. The depth and leaf limits are there to prevent the Session 1 overfit, where an unconstrained forest reached 100% train accuracy.
**LightGBM:** 200 trees, learning_rate=0.03, max_depth=3, num_leaves=8, min_child_samples=50, subsample=0.8 (every iteration), colsample_bytree=0.8, reg_lambda=1.0, seed 42, single-threaded for determinism. Shallow trees, a low learning rate and a large minimum leaf size are standard guards for a noisy, low-signal target. These are chosen by convention, not by looking at test results.
**Baselines:** base rate predicts the majority class of each fold's training rows (constant score, so AUC is 0.5 by construction). Yesterday-repeats predicts that tomorrow moves like today's `Close_t > Close_{t-1}`.
**"Beats the base rate":** strictly greater accuracy than the base-rate baseline in the same fold. Ties do not count. A model that always predicts "up" will tie the baseline.
**Holdout:** not requested by any code in this module.
**Outputs:** `results/phase4/fold_metrics_long.csv` (train and test), `fold_table_test.csv`, `fold_table_train_acc.csv`, `per_class_prf_test.csv`, `model_config.json`.
