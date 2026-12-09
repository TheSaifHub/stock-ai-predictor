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

### D25. Diagnostic: is the yesterday-repeats signal diluted in the full feature set? (`src/diag_single_feature.py`)
**Feature columns in the model (9):** `PE_percentile, RSI, bear_market_flag, RSI_overbought, RSI_oversold_in_bear, volatility_20d, volatility_60d, month, day_of_week`. **There is no 1-day return and no last-day direction feature.** RSI-14 and 20-day volatility are built from daily moves, but they blur the last day into a 14 or 20 day window. A `Change` column (today's % move, `ret_1d` below) exists in the data file but was never put in the feature set.
**Method:** Logistic Regression with the same fixed defaults, same 20 walk-forward folds, same rows, holdout untouched. One model on only `last_dir` (today's up/down), one on only `ret_1d`.

| model | mean AUC | std | folds AUC > 0.5 | mean acc % | folds acc > BASE |
|---|---|---|---|---|---|
| YDAY baseline | 0.529 | 0.032 | 17/20 | 53.4 | 11/20 |
| LR, `last_dir` only | 0.529 | 0.032 | 17/20 | 52.5 | 8/20 |
| LR, `ret_1d` only | 0.540 | 0.040 | 17/20 | 53.2 | 6/20 |
| LR, full 9 features | 0.502 | 0.030 | 11/20 | 52.6 | 5/20 |

**Reading:** yes, the signal is diluted. One-feature LR keeps the ~0.53–0.54 AUC and the full LR drops to 0.502, so the 7 other numeric/categorical groups add noise at this sample size. In both single-feature models the coefficient is positive (momentum: an up day is followed by a higher chance of an up day) in 20/20 folds, never negative. **Caveat:** an AUC of 0.53–0.54 is a small effect, and none of these models beat the base-rate accuracy in a majority of folds. AUC can be above 0.5 while accuracy stays below the base rate, because the base rate is a strong prior. The effect still needs the M5 bootstrap CI before it is treated as real.
**Proposed (NOT implemented) smaller feature set:** `ret_1d` (and possibly `last_dir`), plus at most one or two slower-moving context features such as `volatility_20d` and `PE_percentile`. Drop the month and day-of-week dummies (21 one-hot columns with weak, unstable seasonality), the RSI flags, and `volatility_60d`, which overlaps with `volatility_20d`. Any such set should be chosen on the training side of the folds, not by looking at test-fold results, and tried as a pre-declared candidate rather than searched for.
**Leakage check on the diagnostic:** `Change_t` is today's move and the target is tomorrow's, so they do not overlap. The `last_dir` model got an identical AUC (0.529) from `Close` alone, which agrees with the `Change`-based version.

### D26. Plan: switch the historical news source to the Times of India headlines archive (plan only, nothing downloaded or built)
**Source (verified via the Harvard Dataverse API, not by downloading the file):**
- Dataset "Times of India News Headlines", DOI `10.7910/DVN/DPQMQH`, Harvard Dataverse, version 3.0. File `india-news-headlines.csv`, 265,832,259 bytes (about 266 MB). Direct download id 6175512, via `https://dataverse.harvard.edu/api/access/datafile/6175512`. I did not fetch it; a HEAD request to the redirected storage URL returned 403, so a plain GET still needs testing.
- **Licence: CC0 1.0**, confirmed in the dataset metadata.
- Columns: `publish_date` (yyyyMMdd), `headline_category` (dot-delimited), `headline_text`. The description says 3,650,970 events.
- **Correction to D23:** the Dataverse record gives the time period as **2001-01-01 to 2022-03-31**, not "mid-2020" as the Hugging Face card summary said. The records disagree, so the real last date must be checked after download.
- Citation: the Hugging Face card names the creator as Rohit Kulkarni. Cite the DOI in the report and repo.
**Coverage against our folds:** news from 2001-01 to 2022-03 fully covers test folds 1–16 (test blocks 2005-09 to 2021-08) and about 7 of the 12 months of fold 17. That is 16 full folds of 20, plus a partial 17th. The 2022-04 onward test years (folds 17 partial to 20) and the holdout would have no news from this source.
**Filtering to market-relevant headlines:**
1. Keep rows whose `headline_category` is in finance/economy/India-national classes. The exact category values must be read from the file; I have not seen them.
2. Within those, keep headlines matching a keyword list: RBI, repo rate, budget, Sensex, Nifty, inflation, rupee, GDP, SEBI, FII, crude, Fed, and similar. The list is fixed and logged before looking at any model result.
3. **How many headlines per day survive is unknown until the file is downloaded and counted.** I will report the daily distribution (mean, median, share of trading days with zero headlines) before any modelling. If many days are empty, that matters more than the sentiment itself.
**Timing rule (leakage guard):** a prediction is made after the close of trading day T for day T+1, using only headlines dated on or before T. News dated on a weekend or exchange holiday rolls forward into the next trading day's window, i.e. a trading day T's window is `(previous trading day, T]` by date. This reuses the leakage-safe windowing already built for `build_daily_sentiment`. The date field has no time of day, and its timezone is undocumented, so headlines dated T could have been published after T's close. That is acceptable for a prediction made after close, but it means news cannot be used to predict day T's own close. Days with no relevant headlines get an explicit `has_news=0` / `news_count=0` rather than an invented sentiment value.
**Known limitation: train/serve skew.** The model would be trained on TOI headlines from 2001–2022 but served in the app from a different live source (a news API, RSS or GDELT). Outlet mix, headline style, volume per day and topics all differ. A model trained on TOI daily counts and VADER scores can be miscalibrated on another source's scores, and it never sees 2022–2026 news text. Mitigations to try, not promises: use low-dimensional, source-robust features (mean VADER sentiment, a count normalised by recent average volume, a few event-tag flags), and compare the live source's distribution against TOI before trusting the model's outputs on it. This must go in the model card.
**Fair comparison:** technical-only against technical+news, **on the identical rows**: from 2001-01-01 (the news start; the technical-only run currently starts 2000-03-30) through the same walk-forward folds that the news covers. Folds without full news coverage are reported separately and excluded from the comparison. Same model settings (D24), same seed, same bootstrap CIs (M5).
**Honest expectation:** technical-only is at the base rate (D25 says the only visible signal is tiny momentum). A daily VADER score on routine headlines is unlikely to do much better, and a null result is a valid outcome.

### D27. M4 calibration and sharpness results (`src/wf_calibration.py`, pooled out-of-fold, n = 4,956, holdout untouched)
**Setup:** probabilities from the walk-forward folds with the D24 defaults, pooled over the 20 test blocks. Reliability uses 10 equal-frequency bins, because predictions cluster near 0.5 and equal-width bins would be mostly empty. Bars on the plot are 95% binomial sampling noise (about ±4.4 points per bin of ~496 days). The reference "base_rate" model predicts each fold's training up-rate.
**Brier skill is measured against that base-rate model:** `1 - Brier/Brier_base`. Negative means worse than always saying the base rate.

| model | Brier | Brier skill | ECE | pred std | 5–95% range | % preds outside 0.45–0.65 | folds Brier better than base |
|---|---|---|---|---|---|---|---|
| base rate | 0.2489 | 0 | – | 0.006 | 0.536–0.557 | 0.0 | – |
| Logistic Regression | 0.2500 | -0.0045 | 0.034 | 0.045 | 0.47–0.62 | 2.7 | 8/20 |
| Random Forest | 0.2489 | -0.0001 | 0.023 | 0.027 | 0.50–0.59 | 0.0 | 8/20 |
| LightGBM | 0.2527 | -0.0154 | 0.056 | 0.065 | 0.43–0.65 | 12.8 | 3/20 |

**Reading:** no model has positive Brier skill. The Random Forest is "calibrated" only because it hardly ever leaves 0.50–0.59, so it is almost the base rate. LightGBM is the sharpest but its high-confidence bins (predicted 0.60–0.65) resolve up about 53–54%, so it is overconfident, and its Brier score is the worst. Logistic Regression's top bin (mean 0.62) resolved up 57% and its lower bins sit around 52–54%, which is a weak positive slope and is the only visible ordering, still inside the sampling noise of each bin. **For the app:** none of these probabilities should be shown as-is. Any displayed probability would have to be shrunk toward the base rate or shown with the historical hit rate alongside it, per the CLAUDE.md framing.
**Figure:** `results/phase4/calibration_reliability_sharpness.png` (reliability on top, histogram of predicted probabilities below). The categorical colours (#257de0, #f47230, #00b894) passed the palette validator for CVD separation; the contrast warning is covered by the panel titles naming each model and the CSV tables in `results/phase4/`.

### D28. PRE-REGISTRATION: reduced feature set, written before it is run (2026-12-03)
**Exact columns (3):** `ret_1d`, `volatility_20d`, `PE_percentile`.
- `ret_1d` = the data file's `Change` column (today's % move, known at the close of day t), renamed in code. This is the momentum candidate from D25.
- `volatility_20d`: kept as a slow-moving market-state feature. Volatility clustering was one of the clearest Phase 1 findings, and it overlaps with `volatility_60d`, so only the shorter window is kept.
- `PE_percentile`: the strongest evidenced feature in Phase 1 (corr -0.456 with 1-year forward returns, expanding-window version from D9). It is a slow, 1-year-horizon signal, so I do not expect it to help a 1-day target. It is included as the Phase 1 valuation feature, not because the folds showed it helps.
- **`last_dir` is excluded.** It is `sign(ret_1d)`, a coarser copy of the same information. In D25 it gave the same AUC as the YDAY baseline (0.529) and `ret_1d` gave a higher one (0.540). Keeping both would add collinearity and nothing else.
- Dropped from the 9: month, day_of_week, RSI, `bear_market_flag`, `RSI_overbought`, `RSI_oversold_in_bear`, `volatility_60d`.
**Models and settings:** Logistic Regression and Random Forest, with exactly the D24 fixed defaults (no tuning), the same 20 folds, the same rows (the common frame that drops the 60 warm-up rows), seed 42. Holdout stays locked.
**Selection-bias warning, stated plainly:** this set was chosen *after* looking at the walk-forward test folds (D25 compared single features on those folds, and `ret_1d` came out ahead). Part of the choice (`ret_1d`) is therefore informed by the test blocks, so **the 20 walk-forward folds are no longer an unbiased test of this set.** Results on them will be optimistic by an unknown amount. `volatility_20d` and `PE_percentile` come from Phase 1 priors rather than fold results, but the set as a whole still counts as fold-informed. **Only the locked holdout (2025-09-01 onward) is an unbiased test of this set.** I will not look at it until the end, and I will evaluate it once.
**Rules from here:** no further changes to this feature set based on fold results. If it is changed, that gets a new D-entry, and I will say how many looks the folds have had.
**What is being run first (D29):** a block bootstrap on pooled out-of-fold predictions for 8 models (YDAY, LR on `last_dir`, LR on `ret_1d`, the 3 full models, and LR+RF on this set).

### D29. M5 block-bootstrap CIs and the reduced-set results (`src/wf_ci.py`, pooled out-of-fold, n = 4,956, holdout untouched)
**Method:** moving-block bootstrap, **block length 20 trading days**, 2,000 resamples, seed 42, the same resampled days for every model (paired). Why 20: the n^(1/3) rule gives 17 for n = 4,956; |daily return| autocorrelation stays at 0.28 for lags 1–10 and 0.23 at lag 20 (volatility clustering); `volatility_20d` is a 20-day window. The up/down outcome itself is almost uncorrelated (lag-1 autocorrelation 0.064, noise band ±0.028). **Sensitivity:** blocks of 1, 10, 20 and 40 days gave AUC CI widths of 0.026–0.032 and the same conclusions, so the block choice changes little here.
**CIs (95%, percentile):**

| model | AUC [CI] | CI excludes 0.5? | Brier skill vs base [CI] | CI excludes 0? |
|---|---|---|---|---|
| YDAY (hard 0/1 forecast) | 0.532 [0.519, 0.545] | **yes, above** | −0.870 [−0.923, −0.820] | yes, negative (not meaningful, see below) |
| LR on `last_dir` | 0.516 [0.501, 0.530] | yes, barely | +0.0034 [−0.0011, +0.0075] | no |
| LR on `ret_1d` | 0.540 [0.525, 0.554] | **yes, above** | +0.0028 [−0.0008, +0.0060] | no |
| LR full (9 features) | 0.506 [0.491, 0.524] | no | −0.0044 [−0.0093, +0.0010] | no |
| RF full | 0.508 [0.490, 0.524] | no | −0.0001 [−0.0032, +0.0028] | no |
| LightGBM full | 0.501 [0.485, 0.517] | no | −0.0154 [−0.0231, −0.0086] | **yes, negative** |
| LR reduced (D28) | 0.537 [0.521, 0.551] | **yes, above** | +0.0022 [−0.0016, +0.0057] | no |
| RF reduced (D28) | 0.528 [0.512, 0.543] | **yes, above** | +0.0028 [−0.0017, +0.0071] | no |

**Is the momentum signal real?** Statistically it is distinguishable from chance for ranking: YDAY (0.532), LR on `ret_1d` (0.540) and the reduced LR (0.537) all have CIs that exclude 0.5, and the sign was positive in 20/20 folds. YDAY was a baseline fixed in advance, so its CI is not affected by the selection issue in D28. **But it is economically tiny:** no model has a Brier-skill CI above zero (best point estimate +0.3%), and mean test accuracy (53.0–53.4%) stays below the base rate (53.6%). An AUC of 0.54 means the score orders up days above down days slightly better than a coin flip, not that it makes a usable probability. The full models do not show even this, which supports the dilution finding in D25.
**Caveats:**
- YDAY's Brier is computed from hard 0/1 predictions, which Brier punishes heavily; that figure only says a 0/1 forecast is not a probability.
- `LR_last_dir`'s pooled AUC (0.516) is lower than its mean per-fold AUC (0.529), because each fold's intercept shifts its probability levels, which blurs the ordering when folds are pooled.
- The bootstrap takes the model set as given and does not correct for the number of looks at these folds (D25, D28).
- Why the signal exists (for example, the index reacting slowly to news, or non-synchronous trading) was not investigated.
**Reduced set (D28), per-fold test results (selection-biased; the holdout is the only unbiased test):** LR: mean accuracy 53.0%, beats the base rate in 9/20 folds (the best count of any model), mean AUC 0.539, AUC > 0.5 in 16/20. RF: 53.0%, beats base in 6/20, mean AUC 0.533, AUC > 0.5 in 16/20. Train versus test accuracy gap: LR 0.9 points, **RF 5.8 points** (the shallow forest overfits more on 3 continuous features than on 9 mixed ones). Calibration: LR Brier 0.2483 (skill +0.0022, ECE 0.026, prediction std 0.036), RF Brier 0.2482 (skill +0.0028, ECE 0.023, std 0.042); both slightly better than the base rate, neither distinguishable from it. The LR top bin (mean predicted 0.60) resolved up 60%, and the lowest bin (0.48) resolved up 53%, so the ordering is only partly there.
**Files:** `results/phase4/bootstrap_ci_block20.csv`, `bootstrap_block_sensitivity.csv`, `fold_table_with_reduced.csv`, `calibration_reduced_summary.csv`, `calibration_reduced.png`, `oof_probabilities_all_models.csv`, `ci_config.json`. The full-model Brier scores reproduce the earlier M4 numbers exactly (asserted in the script).

### D26 addendum (2026-12-03): download test result
The Times of India file downloaded with a plain GET (HTTP 200, about 28 s) into `data/external/india-news-headlines.csv`: 265,832,259 bytes, matching the Dataverse metadata exactly, 3,650,970 lines. Header: `publish_date,headline_category,headline_text`. `data/external/` is now in `.gitignore`. **Not processed.** I saw only the header and the first few rows, and in those rows the category is `unknown`, so the category-based filter in the plan may be much weaker than assumed for the early years; the keyword filter may have to carry most of the work. To be checked when processing starts.

### D30. TOI headlines profile (profiling only: no features, sentiment or modelling) (2026-12-03)
**Files:** `results/news/toi_profile.md` (full report), `toi_per_year.csv`, `toi_categories.csv`, `toi_keyword_terms.csv`, `toi_keyword_definitions_per_year.csv`. Scripts: `src/toi_profile.py`, `src/toi_profile_extra.py` (run with `python -I`, since the data file is untrusted input). Nothing was written into `data/`; the file stays in `data/external/` (gitignored).
**1. Dates:** `publish_date` parses cleanly with `%Y%m%d` (3,650,970 of 3,650,970 rows, 0 failures). Range **2001-01-02 to 2022-03-31**, matching the Dataverse record. 7,717 distinct dates (42 calendar days with no headline). 162,098 exact duplicate (date, headline) rows to remove before use.
**2. Volume and `unknown`:** headlines per day rise from ~134 (2005) to ~700 (2012–2018), then step down to ~499 (2019–2022). `unknown` category falls from 7–17% (2001–2015) to **0% from 2016**. Overall 5.7% (209,583 rows).
**3. Categories:** 1,041 distinct values. Top-level counts: city 2.12M (58%), india 297k, entertainment 233k, unknown 210k, **business 160k (4.4%)**, sports 131k. The finance-relevant ones are `business.india-business` (121k), `business.international-business` (37k) and `india` (general national news).
**4. Keyword hits (list fixed before modelling):** 38,113 headlines (1.04%). Per trading-day window (weekend/holiday news rolled forward), the median is 1 hit in 2001, 3 in 2002, 1–2 in 2003–2006, 5–10 from 2008 to 2016 (peak 15.5 in 2017), 5 in 2019, 3 in 2020, 4 in 2021. Share of trading days with **zero hits: 41.7% (2001), 14–24% (2002–2004, 2006), 40.6% (2005), 5.6% (2007), under 1% from 2008 to 2018**, 2.0% / 5.2% / 3.6% in 2019 / 2020 / 2021.
**5. Coverage problems (these matter):**
- **Fixed per-day caps.** Daily counts are almost constant: ~700 per day in 2012–2018 (std 3–34) and ~499 in 2019–2022 (std about 1.1–1.6). That looks like the dataset was built with a per-day sample cap (700, then 500), not a record of true newsroom volume. We do not know how the kept headlines were chosen, so a day's headlines are a truncated sample.
- **Volume regime changes:** about 134/day in 2005, 565 in 2009, ~700 from 2012, ~499 from 2019. The first 2001 months are also unusual (2001 has days with a single headline).
- **2017 anomaly:** the `business` category jumps to 37,886 headlines (versus 5–9k in neighbouring years), and the keyword hit count doubles to 5,053. A large part of the 2017 jump is "GST" (launched July 2017). After dropping GST, Fed Cup and loose "budget" matches, 2017 falls to 1,846, in line with other years.
- **Business category shrinks after 2018:** 8,936 (2018), 5,120 (2019), 3,898 (2020), 3,764 (2021).
**Does the model need normalising? Yes.** Raw keyword counts mostly track the dataset's own volume regime (correlation between yearly headlines/day and median keyword hits/day = 0.79), so a model fed raw counts could learn "which era is this" instead of sentiment. Recommended, not implemented: (a) use per-headline averages (mean VADER score over a day's matched headlines) rather than sums; (b) express any count as a share of that window's total headlines, or drop counts and use only a has-news flag; (c) no year-like or volume-level features; (d) any rescaling must use expanding past statistics only, to avoid lookahead.
**Filter quality (the 10 random samples plus targeted spot-checks, in the profile):** the good ones are clear (Sensex/Nifty market reports, RBI, Fed rate decisions, Union and Rail budget). Noisy terms found:
- `budget` is the single largest term (10,118 hits) and includes "Budget session from January 17" and city/household budgets.
- `Fed` matches "Fed Cup" tennis.
- `GST` matches "GST Rd" (a road) and student/career stories.
Restricting to the `business` category removes most of this, but `business` is mislabelled or inflated in 2017 and thinner after 2018. The profile shows four definitions side by side (A full list, B de-noised, C business only, D business/india/edit-page/unknown).
**Effect on the plan in D26:** (1) the category filter is usable (the `unknown` problem is only early on, and it is small), but should be combined with a tighter keyword list, not used alone. (2) Usable news coverage is **much thinner before 2008**: 14–42% of trading days in 2001–2006 have no keyword hit, so the "16 of 20 folds" estimate overstates what the news feature can inform. News from 2008 onward is dense (under 1% empty). A fair comparison may need to start at 2008, which cuts the usable walk-forward folds (a 5-year minimum training from 2008 puts the first test block around 2013); to be decided. (3) The 2022-04 onward gap and the train/serve skew stand.
**No decisions made on the keyword list or the comparison window yet.** That needs your call before any features are built.

### D31. DECISIONS for the TOI news features: keyword filter, comparison window, normalisation (fixed before any news model result; nothing implemented) (2026-12-04)
**1. Keyword filter (fixed now):**
- **Keep (case-insensitive whole words/phrases):** repo rate, reverse repo, sensex, nifty, inflation, rupee, crude oil, stock market, share market, interest rate, monetary policy, fiscal deficit, forex, disinvestment.
- **Keep (case-sensitive acronyms):** RBI, SEBI, GDP, FII, FIIs, IMF.
- **"budget" only in context:** counted only when it appears with Union, Rail/Railway, Interim, or Economic Survey (for example "Union Budget", "Rail budget", "Interim Budget", "Economic Survey"). Bare "budget" no longer counts.
- **Dropped:** GST (road names, student stories, and a 2017 launch spike) and bare "Fed" (Fed Cup tennis).
- **Category exclusion, not restriction:** drop every headline whose top-level category is `city` or `sports`. No business-only restriction, because the `business` category is distorted in 2017 (37,886 headlines versus 5–9k in neighbouring years) and thin after 2018. Other categories, including `india`, `unknown`, `edit-page` and `world`, stay in.
- **Duplicates:** remove exact duplicate (date, headline) rows first (162,098 found in D30).
- **Open point, not decided:** dropping bare "Fed" also drops headlines like "Fed holds rates steady" unless they match another term. "Federal Reserve" was never on the list. Not changed; flag again when features are built.
**2. Comparison window:**
- The news comparison starts **2008-01-01**, with the 5-year minimum training window, so the first test block starts around 2013. If the blocks stay anchored on 1 September as in D21, that gives about **8 blocks, 2013-09 to 2021-08**, with 2013-09-01 as the first test start (to be confirmed when built). News ends 2022-03-31, so the partial block after 2021-08 is excluded.
- **Technical-only versus technical+news is compared on identical rows**: the same dates, the same folds, the same fixed model settings (D24), the same seed, and the same block-bootstrap CIs (D29). The technical-only run is restricted to the news window for this comparison. The earlier 20-fold results stay as they are.
**3. Normalisation (as proposed in D30):**
- Mean sentiment per matched headline (not sums).
- Counts expressed as a share of that trading-day window's total headlines, or just a `has_news` flag. No raw counts.
- No volume, year or era features.
- Any rescaling uses past-only (expanding) statistics.
- Days with no matched headline get an explicit `has_news = 0`, never an invented sentiment value.
- Timing: window `(previous trading day, T]` by date, from D26, so weekend and holiday news rolls forward.
**Consequences to keep in mind:**
- **About 8 test blocks means roughly 2,000 test days**, so confidence intervals will be wide and a small effect will be hard to detect. Expect a null result to be the likely, valid outcome.
- **The locked holdout (2025-09-01 onward) cannot test a TOI-trained news model**, because the TOI file ends in 2022-03. The news model can only be judged on the walk-forward blocks, which are already used for development decisions (D28). A true out-of-sample test of the news features would need a different source, which brings in the train/serve skew from D26. This needs a decision before any news result is read as evidence.
- The 2013–2021 window excludes the sparse pre-2008 years, which D30 showed have 14–42% empty trading days.
**Next session starts from:** build the news features with these rules.

### D32. Exploratory news comparison (pre-registered 2026-12-06)
Use data from 2008-01-01 onward and complete D31 test folds only (approximately September 2013 through August 2021). Both arms use identical training and test rows, folds and seed. Compare the D28 reduced technical set (`ret_1d`, `volatility_20d`, `PE_percentile`) against those same features plus news. Fit LR (primary) and RF with D24's fixed settings.

For each model, pair the two arms' out-of-fold predictions by trading day. Using D29's paired moving-block bootstrap (20 trading days, 2,000 draws, seed 42), compute the percentile 95% CI for AUC_news − AUC_technical. Report that news helps only if the lower bound is strictly above zero AND news Brier skill against the same base-rate forecast is at least the technical arm's skill. Otherwise report no evidence that news helps. LR determines the primary conclusion. Report RF separately.

This comparison is exploratory. TOI ends in March 2022 and the locked holdout begins in September 2025, so the TOI news model cannot be evaluated there. The reduced technical model remains the holdout candidate unless news passes the pre-registered rule and a news source covering 2022 onward through the holdout is later found.

### D33. Pre-open news timing and market-report exclusion (2026-12-06)
Fixed before seeing any news-model results. For row T the prediction is made before the next actual SENSEX session opens. Assign each dated TOI headline to the last trading date on or before publication, including special weekend sessions. The eligible publication dates run from T inclusive to the next trading date exclusive. This supersedes D31's forward mapping. Date-only TOI data cannot distinguish pre-open headlines on the target date, so exclude that entire date.

After D31 deduplication, category and keyword checks, exclude reports describing Sensex/Nifty moves using case-insensitive index-level, close, point-change and directional phrases near the index name. Keep other eligible headlines. This text heuristic avoids repeating price information already in ret_1d. Review seeded samples of both groups for errors.

For each archive-covered trading window, use the shared mean VADER compound of retained headlines, their share of all distinct (publication date, headline) TOI entries in that same window before category or keyword exclusions, and a binary has_news flag. Leave sentiment missing on empty days. Emit no raw counts or calendar features and apply no rescaling. D32's comparison and holdout rules still apply.

### D34. Exploratory D32 comparison on D33 news (2026-12-06)
Ran `src/wf_news.py` with seed 42 on data from 2008-01-01. Eight complete September–August blocks (2013–14 through 2020–21) yielded 1,976 paired out-of-fold days. D21 expanding training windows, five-year minimum, one-row purge, identical dates in each arm. D24 LR and RF settings. A used D28's three features, B added mean_sentiment, headline_share and has_news. No-news rows stayed in both arms, with missing sentiment set to zero inside B's pipeline. LR scaling was fitted separately on each training fold.

Pooled B minus A, with paired D29 percentile intervals (20-day moving blocks, 2,000 resamples):

| Model | AUC difference [95% CI] | Brier-skill difference [95% CI] |
|---|---|---|
| LR (primary) | −0.00697 [−0.02375, +0.00935] | +0.00021 [−0.00580, +0.00532] |
| RF | −0.01677 [−0.03187, −0.00176] | −0.00272 [−0.00772, +0.00154] |

D32 verdict: no evidence that news helps. The primary LR AUC interval crosses zero. RF's AUC interval lies below zero. Across all eight LR fits, standardized mean sentiment coefficients were positive, headline share and has_news coefficients negative. The reduced technical model remains the holdout candidate. The holdout stayed locked.

Full-precision fold dates, counts, coverage and scores are in `results/phase4/d34_folds.csv`, coefficients in `results/phase4/d34_coefficients.csv`, and paired intervals in `results/phase4/d34_pooled.csv`.

### D35. Final candidate frozen for deployability (2026-12-06, before comparison runs)
The holdout candidate is D24 logistic regression with features in order: ret_1d and volatility_20d. Both derive from daily SENSEX prices. Daily index P/E lacks a reliable free live source for the app. Deployability determines this choice regardless of the development comparison with D28's three-feature LR. News is excluded from model inputs and may appear only as app context.

For the eventual single holdout evaluation, fit the scaler and LR on all eligible development rows beginning 2000-03-30, ending before 2025-09-01 with the final pre-boundary trading row purged because its label reaches the holdout. Use D24 settings without tuning or recalibration. Report raw LR probabilities. Freeze the metrics: pooled holdout ROC-AUC with a 95% percentile moving-block bootstrap CI (20 trading days, 2,000 draws, seed 42), Brier skill against the constant final-training up-rate, accuracy at 0.5 versus the training-majority classifier, and a reliability table showing counts, mean prediction and observed up-rate in fixed probability deciles. About 248 holdout days give a wide interval and cannot on their own confirm or deny an AUC of 0.54. Keep the holdout locked during this step.

Development transparency: compare both LRs on identical rows of the original 20 D21 folds. Educational economic sanity check only: use the frozen price-only model's out-of-fold predictions. For each next close-to-close index return, hold one unit of exposure if p strictly exceeds that fold's training up-rate, otherwise hold cash. Assume zero cash return and risk-free rate, price returns without dividends, and execution at the signal close (an idealization). Carry positions across fold boundaries. Start and finish in cash. Charge 0, 5 or 10 bps of wealth per one-way entry or exit, including initial entry and final liquidation, for both the signal and continuous buy-and-hold. Count each side as one trade. Compound net returns; use elapsed calendar time for CAGR, 252 sessions/year and sample standard deviation for annualized volatility and Sharpe, and peak-to-trough equity loss including initial wealth for maximum drawdown.
### D36. Execution and exposure protocol (2026-12-06, before rerun and holdout opening)
Use the frozen D35 signal after close T, long only when raw probability exceeds the training up-rate (fold-specific on development, final training rate on holdout). Enter at the next session's open and earn the return through the following open. Use only complete open-to-open intervals within each evaluation period. Carry positions across contiguous intervals and liquidate at the final available open. Use zero cash and risk-free rates. Compare full buy-and-hold and daily constant-weight buy-and-hold at the signal's mean invested fraction; charge proportional turnover including rebalancing, entry and exit. Report mean exposure, fraction of intervals invested, net CAGR, annualized volatility, Sharpe, drawdown and break-even one-way cost against full buy-and-hold. Apply 0, 5 and 10 bps per side, with 5 bps the holdout headline case. D35 close execution is an idealised (look-ahead) reference only. These are educational checks. Evaluate D35 predictive metrics on all labeled holdout rows, independent of economic interval availability. Once opened, the holdout is spent.

### D37. Final holdout opened and spent
Opened once at **2026-12-06 13:29:33 UTC**. The frozen D35 scaler and LR were packaged with their raw-OHLC transformer. The model uses 21 daily prices for the rounded percentage price change and 20-return annualized sample volatility. No refitting, feature changes, or threshold changes based on the holdout.

248 labeled signal dates (2025-09-01 through 2026-08-31). AUC 0.51080, 95% D35 block interval [0.42718, 0.59410]. Brier skill −0.00354 versus the fixed 0.5372567632 training up-rate. Accuracy 47.98% versus 50.00% training-majority accuracy. The interval includes both 0.50 and 0.54. In the three occupied deciles (40–50%, 50–60%, 60–70%) the counts were 11, 236, 1, mean forecasts 48.76%, 53.97%, 62.20% and realized up rates 72.73%, 49.15%, 0%. See `results/phase4/d37_reliability.csv`.

The D36 educational open-execution check used 4,955 complete development intervals and 247 holdout intervals. At 5 bps per side the holdout signal earned −14.07% CAGR with 10.89% annualized volatility, −1.361 Sharpe and −17.57% maximum drawdown. Full and exposure-matched buy-and-hold CAGRs were −4.49% and −2.19%. The signal was invested 54.66% of the time. Break-even versus full buy-and-hold requires a rebate of 3.63 bps per side (development: 6.95 bps). All three costs and both benchmarks are in `results/phase4/d36_economic.csv` and `results/phase4/d37_economic.csv`. D35 close execution is retained solely as an idealised (look-ahead) reference.

The deployed pipeline agreed with predictions from the original frozen scaler/LR on stored feature columns within 2.23e-16. The public prediction function reproduced all 248 saved probabilities bit for bit from 21-row OHLC windows using the saved replay fixture.

### D38. Lean Phase 5 frontend (2026-12-06)
Use Next.js App Router, TypeScript and Tailwind with native fetch, a loading skeleton and a retry state. Two read-only API calls suffice, so omit shadcn/ui and TanStack Query. Lightweight Charts renders daily closes and Framer Motion animates the probability gauge. Read the backend origin from NEXT_PUBLIC_API_URL. Keep the model card static and fetch each market read from the API, which owns the 30-minute data cache.
### D39. Prospective SENSEX prediction ledger (2026-12-07, registered before implementation)

At 18:30 IST on weekdays (13:00 UTC), use fresh, completed SENSEX daily OHLC only. Record one prediction per data_as_of, from 18:30 IST on the bar date until strictly before 09:15 IST the next calendar day. This conservative cutoff requires no holiday calendar. Never backfill forecasts. Missing, stale, duplicate or invalid data yields no write. Target means the first observed session after data_as_of. Delayed resolution requires observed history spanning the original bar.

Commit ledger.csv only on the ledger branch. Each immutable prediction records prediction_date (local issuance date), data_as_of, relative target, probability_up, frozen training base_rate, model_version (SHA-256), created_at_utc, close_T, ret_1d and volatility_20d. Append one linked resolution with actual target session, close_T+1, close-to-close fractional return computed from stored close_T, and outcome (positive = up, otherwise down). Use the unchanged D37 deployment artifact with SHA-256 2f9ed90a70ef0d1dc7dafc1affac6cee2e9a12c9b02f10da15b53175e0358ef2.

Use all resolved forecasts in chronological order. Below 60, publish counts only. From 60, publish AUC with a 95% moving-block percentile interval (20 consecutive observations, 2,000 draws, seed 42), Brier skill against the recorded base rates, and model and baseline accuracy at probability >= 0.5. AUC requires both classes; exclude single-class bootstrap draws and report an unavailable interval if none qualify. Preserve the first 250 resolved days as the headline cohort; continue reporting cumulative metrics separately.


### D40. Morning issuance, stable quotes and append-only voids (2026-12-07, before implementation)

Run at 06:00 IST weekdays (00:30 UTC). Issue only from 06:00 until strictly before 09:15 IST. Use the most recent completed bar, allowing Friday's bar on Monday if no weekend bar appeared. Skip holidays or missed runs when the bar is older than the preceding weekday. Check the actual publication cutoff again in Actions. Two independent Yahoo history requests (bypassing application caches), separated by at least 120 seconds, must return the identical latest bar date and close. Fetch failure or disagreement yields no events. Stability cannot establish official finality.

When the first newer bar appears, read both closes again. Void if the absolute difference between stored and re-fetched anchor closes exceeds 0.05% of the re-fetched close. Otherwise retain D39's return from the stored anchor to the re-fetched successor. Append a void referencing data_as_of and carrying the reason and both values. A void supersedes any resolution and is counted separately, excluded from every metric and both evaluation thresholds. Original records remain immutable.

Append one audited void for 2026-12-07, reason “stale input close”, stored 84199.8515625, verified 84478.13. Apply it idempotently even when no successor exists; a correction alone does not issue a forecast. Yahoo's live feed still returned the stored value at 13:31 UTC. The closing report independently confirms 84478.13 (+0.81%). [Business Standard](https://www.business-standard.com/markets/bse-sensex-share-price-20558.html)

### D41. Verified closes and prospective shadow news test (registered before implementation)

Measure Yahoo daily unadjusted closes against clean SENSEX closes for 2021-01-01 through 2026-09-01 inclusive; report overlap, missing sessions, disagreement count and percentage at >0.05% of the clean close, and worst discrepancies. Use only verified close history for prediction features. Seed from clean CSV and extend in chronological order only with corroborated, permitted dated closes. Log gaps, never interpolate them or compute daily features across them. Maintain the close history via the ledger branch.

Prefer official BSE with an independent corroborator within 0.05%; if unavailable require two independent permitted sources within 0.05%. Count syndications and common upstream feeds once. Use the median of a single agreeing fallback group. Reject conflicting groups. Respect source access and redistribution terms. Parse closing reports only from a dated SENSEX-specific closing statement. Reject ambiguous numbers and references to Nifty, highs, lows or previous closes. Retain D40 stability and pre-open checks. Use the same verified history for the market card, read, chart endpoint and ledger. Preserve actual evidence and timestamps.

Keep legacy ledger.csv immutable. Append new records to ledger-v2.csv with prediction_id, ref_id, reason, verified_close, verification_sources and shadow news_sentiment_mean, news_count, news_sources and price_sources_agree. Audit old predictions against official closes when obtainable; queue unavailable audits. Correct the December 7 published-close attribution by append only. News uses timestamped and deduplicated headlines, D33 exclusions, shared VADER and a 15-minute cache; failures are missing. Tavily is optional and its key is never logged. News is context only.

Fit and freeze a historical-development-only sentiment adjustment before forward issuance. Record baseline and shadow probabilities before targets open; missing news uses the baseline. At the first 250 paired resolved non-void days, perform one D32 comparison: paired 20-session moving blocks, 2,000 draws, seed 42; require lower 95% AUC difference bound >0 and shadow Brier skill >= baseline. Preserve the deployed model.

**D41 amendment, 2026-12-08.** Yahoo matched all 1,397 historical closes in the comparison, while the December 7 observation demonstrated that a fresh quote can still be wrong. Use Yahoo as the anchor and require at least one closing report within 0.05%. If Yahoo disagrees, require two independent publishers with agreeing closes and distinct upstream origins. Use the median by origin and flag Yahoo in the evidence. Reprints of the same wire, including PTI, count once. Skip uncorroborated sessions.

Use public ET Markets, Moneycontrol, Business Standard and Livemint RSS feeds and their linked closing reports for this non-commercial educational dashboard. Display the publisher and report link alongside the verified close. RBI and PIB do not publish SENSEX closes. Exclude Google Finance and Upstox under their terms. This replaces the earlier price-source selection and operator-grant configuration. Compute returns and volatility only across consecutive sessions in the clean history extended by verified closes.

**D41 superseding price rule, 2026-12-08.** Use the official BSE Close from manual index downloads whenever available. Otherwise require two independently published closing reports within 0.05%, count each wire origin once, and take the median by origin. Yahoo is an optional diagnostic cross-check and has no vote. Conflicting qualifying groups or insufficient reports leave a gap. The December 7 auction revisions distinguish the continuous-session reference VWAP from the official close. [SEBI circular](https://www.sebi.gov.in/legal/circulars/oct-2026/review-of-certain-aspects-of-the-closing-auction-session-market-timings-and-settlement-methodology-for-derivatives-contracts_105293.html)

Build the live feature input with `python -m src.live_prices`. It combines clean closes through September 1 with `data/external/bse_sensex*.csv` and preserves valid report-only history. The December 8 build contains 6,631 clean and 66 manual official closes. Check the previous close implied by each export's Points Change before linking sessions. The API and writer calculate both features from the verified series.

Each ledger run ingests available BSE exports and checks every outstanding or previously resolved prediction against its official anchor. Append a linked void once when the absolute error exceeds 0.05% of the official close. For an offline import and audit of a ledger snapshot use `python -m src.forward_test SNAPSHOT_DIRECTORY --audit-only`. The local downloads directory is excluded from version control, so a hosted run needs the rebuilt verified CSV or the exports available in its workspace.

The September 2 to December 8 Yahoo comparison covered 65 of 66 BSE sessions (November 8 missing). One of 65 exceeded 0.05% (1.54%). December 8 was +132.08 points (+0.15648%), matching Saif's separately observed CTS VWAP of 84,539.02 to the cent. The export has no VWAP field. All other matched prices rounded to the official close. [Daily comparison](results/news/bse_yahoo_comparison.csv)

The December 8 rolling RSS snapshot covered three of the last five official sessions. December 4 had no parsable close, December 7 had ET Markets/PTI, and December 8 had ET Markets. Report-only verification succeeded on 0/3 sessions with RSS items (0/5 across the full window). Business Standard returned an HTTP error. Rolling feeds cannot establish historical or future coverage. [Session counts and evidence](results/news/recent_report_coverage.csv)

**D41 revision: provisional live forecasts and subsequent BSE audit.** The two-report rule verified zero of three sessions with RSS coverage. Use the unadjusted Yahoo close for live issuance after the two-fetch stability check. Record every agreeing dated closing report as corroboration. A single report differing by strictly more than 0.05% of Yahoo on either fetch vetoes that session's issuance; Yahoo alone is sufficient. Earlier price-source decisions and their measurements remain above.

Append new predictions with `verification_status=provisional` to `ledger-v3.csv`, preserving both older CSV segments. On import of a newer official BSE export covering the anchor date, append one linked `confirmed` event within tolerance, or a `void` above 0.05% of the official close. Identify the export by filename and content digest so a file already present at issuance cannot subsequently confirm that forecast. A later official correction can void a confirmation. The periodic workflow runs the offline audit separately from live issuance, including on veto days. Repeated audits do not duplicate status events.

The Live track record panel counts provisional, confirmed and void forecasts separately. Metrics use all resolved provisional and confirmed predictions and exclude voids. Legacy predictions without audit evidence count as provisional until an official audit or void.

### D41 amendment (2026-12-09)

Forecast issuance uses the BSE official row for the anchor session in the merged verified-close store, including its price and evidence. This keeps the model inputs and ledger anchor consistent when a vendor reports a different close. Stable Yahoo readings and the closing-report veto apply when the official anchor is unavailable. The existing later-export confirmation and revision audit still applies. Place official BSE exports in `data/official/bse_sensex*.csv` so the Actions checkout can supply them to the audit.

### D42 — Educational market assistant (2026-12-09)

Groq's OpenAI-compatible chat completions endpoint can request up to three local tools per answer. The four available tools expose the frozen predictor and live ledger, dated market closes, news, and Tavily search. Tool text and history are untrusted. The backend checks final wording, strips inline URLs, and emits separately validated source links from this answer’s tools. Factual replies carry the frozen holdout result. Provider credentials are server environment variables.

Allow 10 questions per visitor IP per rolling hour and 300 admitted chats per UTC day. At the chat cap, serve a local quota notice. News discovery and chat share a budget of 30 outbound Tavily attempts per UTC day in the API process. Reuse cached queries for 15 minutes. The hourly limit, daily counters and caches are in memory and reset on Render restarts or sleep. Separate processes (including Actions jobs) have independent state. The single-worker API scope keeps v1 free of an external state service.

D42 provider update (2026-12-09). Default Groq chat to `openai/gpt-oss-20b`, listed in the free-plan limits. Groq now lists the previous default, `llama-3.3-70b-versatile`, as Enterprise. An explicit `GROQ_MODEL` still takes precedence. [Production models](https://console.groq.com/docs/models) · [Free-plan limits](https://console.groq.com/docs/rate-limits)
