# Session Log

## Session 3
**Date:** 2026-12-03 to 2026-12-04 (start and end clock times were not tracked, so none are recorded here rather than guessed).

### Summary
Housekeeping, a GDELT re-probe, and the whole Phase 4 evaluation harness on technical features, followed by a profile of the Times of India (TOI) headlines file as the new news source. **No news features, sentiment or news models were built.** The holdout was never touched.

**Housekeeping:** the git repo root was already the project folder (the Session 1 note was stale; a separate unrelated repo with one file sits at `C:\Users\Saifi`, left alone). Extended `.gitignore` (`.env.*`, news checkpoint/cache/outputs, `models/*.joblib`, `data/external/`) and untracked the two news state files. The GitHub repo `TheSaifHub/stock-ai-predictor` is **public** and the raw SENSEX CSV plus the cleaned and feature CSVs are already in the pushed first commit; flagged in D22, not changed. Three local commits exist (`1bf1909`, `37f97d6`, `00e9308`); none pushed. **From mid-session Saif said to skip all git operations unless asked**, so everything after `00e9308` is uncommitted.

**GDELT:** one probe got a 200 (250 articles for a week); the daily probes then returned 429 on every attempt (D19, D20, D23). Backfill switched to daily chunks, 10s spacing, inclusive end-of-day, saturation warning. Found and fixed a bug: the old `enddatetime` at 00:00 silently skipped one day per weekly chunk. **No daily article counts were obtained and the backfill was not launched.** Saif will retry GDELT himself off-peak.

**Phase 4 harness (D21, D24, D25, D27-D29):**
- `src/wf_splits.py`: 20 expanding-window folds (5y min train, 12-month test blocks anchored back from a locked holdout starting 2025-09-01, 1-row purge, 60 warm-up rows dropped, 14-check self-test including independent target recomputation).
- `src/wf_models.py`: base rate and yesterday-repeats baselines plus LR / RF (max_depth 4, min_samples_leaf 50) / LightGBM with fixed defaults, train and test metrics per fold.
- Technical-only features sit at the base rate: mean test accuracy 51.7-53.3% versus 53.6%; LightGBM overfits (10.7-point train/test gap).
- `src/diag_single_feature.py`: the full 9-feature LR dilutes a small momentum signal; LR on `ret_1d` alone has AUC 0.540.
- `src/wf_calibration.py`: no model has positive Brier skill versus the base rate; RF only looks calibrated because it barely moves from the base rate; LightGBM is overconfident.
- `src/wf_ci.py`: moving-block bootstrap (20-day blocks, 2,000 resamples). AUC CIs exclude 0.5 for YDAY (0.532), LR on ret_1d (0.540), LR reduced (0.537), RF reduced (0.528); none for the full models. No Brier-skill CI is above zero, so the momentum signal ranks days slightly better than chance but is not a usable probability.
- Reduced feature set (`ret_1d`, `volatility_20d`, `PE_percentile`) was **pre-registered in D28 before it was run**, with the warning that it was chosen after looking at the folds, so only the locked holdout is an unbiased test of it.

**TOI news source (D26, D30, D31):** downloaded `data/external/india-news-headlines.csv` (265,832,259 bytes, CC0, 2001-01-02 to 2022-03-31, DOI 10.7910/DVN/DPQMQH). Profile found fixed per-day caps (~700/day in 2012-2018, ~499/day from 2019), a 2017 `business` category spike largely driven by "GST", and thin coverage before 2008. Decisions in D31: tighter keyword list (no GST, no bare "Fed", "budget" only with Union/Rail/Interim/Economic Survey), exclude `city.*` and `sports.*`, news comparison window starts 2008-01-01 (about 8 test blocks, 2013-09 to 2021-08), mean sentiment per matched headline with share-of-window counts or a `has_news` flag, no volume/year features, past-only rescaling.

### What's still open
1. **Build the news features with the D31 rules** (next session starts here).
2. **Holdout problem:** the TOI file ends 2022-03, so the locked holdout (2025-09 onward) cannot test a TOI-trained news model. Needs a decision before any news result is read as evidence.
3. Decide whether to evaluate the reduced technical set (LR on `ret_1d`, `volatility_20d`, `PE_percentile`) on the holdout once, or wait until the final design is settled.
4. GDELT retry by Saif at an off-peak time; the daily saturation question (does a single day still hit 250?) is unanswered.
5. Open point: dropping bare "Fed" also drops "Fed holds rates steady" headlines; "Federal Reserve" was never on the list.
6. Decide whether the raw SENSEX CSV should stay tracked in the public repo (D22).
7. Uncommitted work: D23-D31 edits in `DECISIONS.md`, `src/wf_calibration.py`, `src/diag_single_feature.py`, `src/wf_ci.py`, `src/toi_profile*.py`, `results/phase4/`, `results/news/`, `.gitignore`. Nothing was pushed.

### Cost / external actions
No paid services. Network use: a handful of GDELT requests, Harvard Dataverse metadata and a one-off 266 MB download into the gitignored `data/external/`, and GitHub API reads. `lightgbm==4.7.0` was installed in the venv, and `requirements.txt` now pins it plus the previously missing packages.

---


---

## Session 2
**Date:** 2026-09-24 (single-day session, roughly midday into evening based on internal log timestamps: first test ~12:41, last activity ~19:30)

### Summary

Entire session focused on debugging and hardening the news backfill pipeline (`src/news_backfill.py`) that Session 1 left blocked. No other phases touched. Net outcome: the script is now genuinely more correct and better-designed than at session start, but **the actual 2-year pilot data has still not been successfully backfilled** — GDELT's rate limiting proved to be a much deeper problem than "increase the backoff," and the session ended with GDELT appearing saturated after extensive testing.

**Fixed two real bugs found by actually watching live runs** (via the Monitor tool, not by reading code):
1. **Chunk-boundary infinite loop.** The chunking loop could recreate a zero-length date range at the very end, which GDELT permanently rejects ("Invalid query end date") — but the retry logic treated that as a transient failure and would burn all 5 retries forever, since the chunk was never marked complete or advanced past. Fixed by always advancing `chunk_start` to `chunk_end + 1 day`, plus explicit detection of GDELT's "Invalid query" response as a non-retryable permanent error.
2. **Misleading progress summary.** The end-of-run log compared a cumulative-across-all-runs count against a this-run-only count — numbers that aren't meaningful to compare — and once reported "2/2 chunks completed" when one of those two had actually failed all 5 retries. Fixed with separate `already_done`/`newly_completed`/`failed` counters.
3. **Minor:** the retry loop slept the full backoff delay even after the final failed attempt, wasting up to 5 minutes for nothing. Fixed.

**Confirmed GDELT's rate limiting is a real, unpredictable constraint, not something our own pacing controls.** Across the session: some chunks succeeded on attempt 1 or 2, but others failed all 5 attempts (up to 300s backoff each) — including one chunk that failed **10 consecutive attempts across two separate runs**. Raised baseline spacing between *every* chunk request (not just retries) from 6s to 30s per Saif's direction to treat this as a patient, multi-session background job rather than something to solve outright.

**Investigated reducing request count via bigger chunks (monthly/bi-weekly) — concluded it's not viable.** Confirmed via GDELT's own docs that `maxrecords` is a hard cap of 250 per query with no pagination. Checked our own cached data and found weekly chunks were *already* saturating that cap 5 of 9 times under the original broad query. Bigger windows wouldn't just reduce sample size — because results sort `datedesc` and truncate at 250, a saturated bigger window would systematically drop the *earlier* days within it, a real coverage-integrity problem, not just less data. Rejected monthly/bi-weekly on this evidence.

**Tried narrowing the query instead — also didn't work, but led to a genuinely better feature design.** Researched free-tier alternatives to GDELT (NewsAPI.org, GNews, Marketaux) per Saif's request — all three restrict free-tier historical access to roughly the last 30 days, a dealbreaker for a 2-year pilot, so GDELT remains the only viable free option. Tested three progressively narrower query variants against both a known-newsy week (the week of the Fed's September 2024 rate cut) and a deliberately ordinary week — **every single test landed at or within ~90% of the 250 cap**, regardless of query narrowness or how newsworthy the week was. Query-narrowing as a volume-reduction lever was abandoned. However, Saif reframed the direction productively: redesign the query around **discrete events** (RBI policy, Union Budget, corporate/regulatory scandals, major global market shocks) rather than **routine index-name mentions** (bare "Sensex"/"Nifty"), reasoning that routine daily chatter is redundant with data the model already has (yesterday's Close/Change), while event-driven news is genuinely new information. This is now the permanent query design, independent of whether it ever solves the speed problem — it changes what `news_sentiment_score` represents (event-driven sentiment, not general daily mood), which needs to be stated explicitly in the model card later. The 6 pilot chunks already cached under the old broad query were purged from both checkpoint and cache and will be re-fetched under the new query, rather than left mixed in.

**Session ended with the pilot backfill paused, not completed.** After relaunching with the new query, the first 3 chunks all failed 100% of their attempts (15 consecutive 429s, zero successes) — a clear regression from earlier in the session, most likely the shared-IP rate limiting getting worse from all of today's testing activity. Rather than keep burning time against an apparently-saturated endpoint, Saif chose to pause and resume the backfill attempt in a future session, possibly at a different time of day.

### Current pipeline state (for next session)
- `src/news_backfill.py`: bugs fixed, backoff increased (45s→300s cap), spacing increased (30s baseline), query redesigned to event-driven terms. Chunk size stays weekly (`CHUNK_DAYS = 7`) — confirmed via testing that bigger windows lose real coverage under GDELT's 250-record cap.
- `data/.news_backfill_checkpoint.json`: only 2 pre-pilot test chunks (2024-01-08, 2024-02-01) — **zero pilot-range chunks (2024-09-11 onward) currently completed.**
- `data/news_raw_gdelt_cache.csv`: 500 cached articles, all from the 2 pre-pilot test chunks (outside the pilot window, harmless leftovers — Stage B won't touch them since it's scoped to the pilot date range).
- No orphaned processes — the background job was stopped cleanly via `TaskStop` before session end, same discipline as Session 1.

### What's still open (explicit next-session TODO)
1. **Resume the pilot backfill** (`fetch_and_cache_headlines(date(2024,9,11), date(2026,9,1))`) at a different time, ideally checking briefly first whether GDELT responds normally again (e.g. a single manual test call) before committing to a long background run.
2. If GDELT remains persistently saturated even after a fresh start, revisit whether to keep trying vs. accept a smaller pilot window (a real trade-off flagged earlier but not chosen) vs. some other path — this hasn't been decided, just deferred.
3. Once Stage A (fetch+cache) has reasonable coverage, run Stage B (`build_daily_sentiment`) to produce `data/news_sentiment_pilot.csv`, then finally the original goal: re-run the Logistic Regression sanity check with technical + 2-year news sentiment features.
4. `DECISIONS.md` now has D14-D18 covering all of this session's news-pipeline decisions — read those for full reasoning before making further changes to `news_backfill.py`.

No git commits were made this session (none were requested).

## Session 4 — 2026-12-06

**Start:** 2026-12-06, exact start time unrecorded. **End:** 2026-12-06 19:04:38 IST (+05:30).

- **D32–D34:** Built and audited the TOI headline filter and VADER features. Used actual SENSEX sessions and a before-next-open cutoff. Removed index-move reports, retained rupee headlines. On eight identical walk-forward test blocks (1,976 days), the primary LR's news-minus-technical AUC difference was −0.00697 (95% CI −0.02375 to +0.00935). News failed the pre-registered rule and may appear only as app context.
- **D35:** Froze D24 LR on daily price return and 20-day volatility for live deployability. Fitted on 6,321 development rows through 2025-08-28 after purging. Across the original 20 development folds, pooled AUC was 0.5390 and accuracy 53.27%.
- **D36:** Replaced idealised signal-close execution with next-open execution for the educational check. At 5 bps per side, development signal CAGR was −1.51% versus +12.28% for full buy-and-hold and +7.53% for the exposure-matched benchmark.
- **D37:** Opened the final holdout once at 2026-12-06 13:29:33 UTC. On 248 days, AUC was 0.5108 [0.4272, 0.5941], Brier skill −0.00354, accuracy 47.98% versus 50.00% majority accuracy. At 5 bps the signal earned −14.07% CAGR across 247 open-to-open intervals. **Holdout spent.** Preserve the frozen model, features and threshold.
- **Handoff:** `models/sensex_model.joblib` and `src/predict.py` serve probabilities from 21 daily OHLC rows. Replay of all 248 saved predictions passed exactly. Full results are in `results/phase4/` and D32–D37 in `DECISIONS.md`. The model card and Phase 5 app integration remain open. Wait for Saif's explicit request before starting Phase 5.

---

## Session 1
**Date:** 2026-09-22 to 2026-09-23 (session ran past midnight; exact clock times not tracked — not fabricating precision we don't have)

### Summary

First working session on the project. Went end-to-end through environment setup, Phase 1 (EDA), Phase 2 (Cleaning), Phase 3 (Feature Engineering, technical side), an informal pre-Phase-4 modeling sanity check, and the start of the news/sentiment pipeline — which is where the session ended, mid-blocker.

**Environment setup:** venv created, `requirements.txt` started (pandas, numpy, matplotlib, seaborn, jupyter; later added nbformat, scikit-learn, requests, vaderSentiment), folder skeleton created, `.gitignore` added. Flagged that the git repo root is actually `C:\Users\Saifi` (the whole home directory), not the project folder — Saif said to ignore this for now, will fix when moving the project to its final location.

**Phase 1 (EDA, `notebooks/01_eda.ipynb`):** profiling, next-day-direction target (base rates 53.60% / 53.73% — these are the baselines every later model must beat), time-series charts, regime analysis (7 historical bear markets, all recovered, recovery time 120–832 days), valuation analysis (P/E vs forward-1y-return correlation confirmed at -0.456, matching the ~-0.46 already documented), technical indicator checks, seasonality (mild Jan–Mar weak / Nov–Dec strong tilt, Wednesday anomaly, and a data quirk: 30 trading days fall on a Saturday/Sunday, which Phase 1's own day-of-week chart had silently excluded). Two real bugs were caught and fixed **during** Phase 1, not after: the notebook was silently executing under a different project's Python environment (generic `"python3"` kernel name collided with a pre-existing kernel), and the MA50/MA200 crossover count was wrong by ~280x due to a pandas dtype pitfall (bitwise invert on an object-dtype boolean Series). Findings written to `docs/market_insights.md`.

**Phase 2 (Cleaning, `src/clean_data.py`):** renamed columns to the CLAUDE.md schema, parsed dates, and — per Saif's explicit correction — handled `Volume_Cr`/`Turnover_Rs_Cr` missingness by run-length rather than a hardcoded pre-2005 cutoff (runs >5 trading days = structural, left NaN + flagged; runs ≤5 days = scattered glitches, linearly interpolated). Output: `data/clean_sensex_data.csv`. 8 decisions logged in `DECISIONS.md` (D1–D8).

**Phase 3 (Feature engineering, technical side, `src/feature_engineering.py`):** built and verified one feature at a time, per the modular-workflow preference. Fixed the Phase 1 P/E lookahead with an expanding-window percentile (bisect-based, O(n log n)). Built a **new**, real-time-safe `bear_market_flag` (expanding-max drawdown ≥20%) deliberately different from Phase 1's retrospective regime table, which encodes the eventual recovery date and would leak if reused as a feature. Added `RSI_overbought` (standalone) and `RSI_oversold_in_bear` (interacted with the regime flag) per the Phase 1 evidence; excluded MA crossover (no evidence). Later added calendar (`month`, `day_of_week`) and rolling volatility (20d/60d) features. Every feature verified with a truncation-based no-lookahead test (rerun on a data prefix, confirm identical overlapping outputs) — 0 mismatches across all of them. 5 more decisions logged (D9–D13b). Output: `data/technical_features.csv`.

**Informal pre-Phase-4 sanity checks** (scratch scripts, not committed to `src/`, run at Saif's request to gut-check before investing more time): Logistic Regression on the 5 base technical features scored 52.42% (exactly the majority-class baseline — model degenerated to predicting "Up" every time, ROC-AUC 0.516). Adding calendar + volatility features (24 total) kept accuracy flat (51.98%) but nudged ROC-AUC up to 0.528 and stopped the degeneration. Random Forest on the same 24 features also stayed flat (51.83%, ROC-AUC 0.516) with 100% training accuracy — flagged explicitly as **overfitting, not leakage** (a different failure signature: leakage would show as suspiciously high *test* accuracy, not high *train* accuracy). Conclusion: technical features alone don't carry enough next-day signal under either a linear or tree model — decided to move to the news/sentiment pipeline.

**News/sentiment pipeline (started, not finished):** Saif chose to pursue a real 2-year pilot rather than a small manual-search sample. No `ANTHROPIC_API_KEY` was configured, so per Saif's direction the v1 design was switched from LLM-based sentiment extraction to **VADER** (free, rule-based, offline) — CLAUDE.md itself was updated (News/sentiment features section, News & Web Search Integration section, Stack table) to reflect this as a deliberate cost-conscious choice, with the honest trade-off (no context/sarcasm/domain-nuance understanding) documented, and the `get_sentiment(headlines) -> (score, tags)` interface kept swappable for an LLM-based scorer later. Built `src/news_sentiment.py` (verified with a self-test: positive/negative/empty cases all correct) and `src/news_backfill.py` (two-stage: GDELT fetch+cache with checkpointing and retry/backoff, then a leakage-safe `(previous_trading_day, T]` windowing pass for daily sentiment scoring). **Blocked**: GDELT's "1 request per 5 seconds" rate limit produced persistent HTTP 429s even after 20+ second waits during manual testing — likely enforced on a shared sandbox egress IP rather than something our own request pacing controls. A 1-week smoke test of `news_backfill.py` ran past 120s with **zero visible output** (traced to Python's stdout being block-buffered when redirected to a file, not a terminal — `print()` without `flush=True` doesn't surface until the process exits), got auto-moved to a background task, and appeared stuck (no checkpoint or cache file had been created, meaning it likely never got past the first chunk's retries). Saif asked to check on it before ending the session; confirmed the process was still alive, stopped it cleanly via `TaskStop`, verified no orphaned process and no partial files left behind.

### What's still open (explicit next-session TODO per Saif)
1. **Fix stdout buffering** in `src/news_backfill.py` — add `flush=True` to progress prints (or always invoke with `python -u`) so retry/progress activity is actually visible during a long or backgrounded run.
2. **Find a workaround for GDELT's shared-IP rate limiting** before re-attempting the smoke test — options to try: longer backoff floor/ceiling than the current 15s→120s, attempting at a different time of day in case the shared egress IP's congestion varies, and if it's still unreliable, reconsidering whether GDELT is viable at all versus a paid/free-tier news API fallback.
3. Once a small smoke test succeeds cleanly end-to-end (cache populated, checkpoint written, sentiment file produced), run the actual 2-year pilot backfill.
4. **The core deliverable that's still pending**: re-run the Logistic Regression sanity check with technical features + the 2-year news sentiment feature, train/test split within that window, to see if news sentiment adds any signal before deciding whether to invest in the full historical backfill.

No git commits were made this session (none were requested).

## Session 5 — 2026-12-06

**Start:** 2026-12-06, exact start time unrecorded. API setup was underway by 19:18:37 IST. **End:** 2026-12-06 20:40:17 IST (+05:30).

- **API:** `/api/read` serves the frozen predictor's probability, base rate, factors and evaluation metrics from completed SENSEX bars. `/api/history` serves daily closes and the saved development and holdout comparisons at 5 bps per side. Both routes returned HTTP 200. A forced fetch failure returned the CSV date (2026-09-01) with `stale=true`; a repeat read reused the cache.
- **D38:** Built Today's Read and the static model card with Next.js, TypeScript, Tailwind, Lightweight Charts, Framer Motion and plain fetch. The local production dashboard displayed 54.8% for the next session after 2026-12-04 and 1,233 daily closes. Verified the hydrated chart in Edge and the retry state with the API stopped.
- **UI and handoff:** Aligned both pages to the shared 1100px layout, enlarged labels, formatted index points, and added the weekday estimate, gauge disclaimer and holdout uncertainty wording. The final production build passed. Added two-terminal Windows launch commands to the README.
- **Open:** Deploy the API to Render with the frozen model and fallback CSV, configure the deployed origin and build the frontend on Vercel against the Render URL. Production verification is pending.

## Session 6 ? 2026-12-07

**Start and end:** 2026-12-07, full-day session. Exact times were unrecorded. Reconstructed from Saif's handoff after the usage limit interrupted the session.

- **Deployment:** Saif pushed manually. The Render API served a live read with `stale=false`, and the Vercel frontend went live. [Render API](https://sensex-market-read.onrender.com) ? [Vercel frontend](https://ai-sensex-predictor.vercel.app)
- **D39:** GitHub Actions recorded the first prediction using the December 7 bar in append-only `ledger.csv` on the `ledger` branch. The dashboard's Live track record panel reads the ledger through `/api/ledger`.
- **D40:** Yahoo's ^BSESN close was 84,199.85 versus the official 84,478.13. A linked void was appended for December 7. Issuance moved to 06:00 IST with two fetches at least 120 seconds apart and a rule for voiding forecasts when the anchor close is revised beyond tolerance.
- **Source checks:** Yahoo matched 1,397/1,397 historical closes in the comparison but still showed the wrong December 7 close at session end. Google Finance, Upstox, ET, Moneycontrol and Mint matched 84,478.13. BSE returned HTTP 403. The session's terms review ruled out automated use of Google Finance and Upstox.
- **Handoff:** D41 multi-source close verification and live news were started and saved in a local WIP commit. That commit was unpushed. The ledger workflow was disabled pending completion of D41.

## Session 7 - 2026-12-08

**Start:** 2026-12-08, exact time unrecorded. The Session 6 log repair was complete by 20:19 IST. **End:** 2026-12-08 21:52:32 IST.

- Reconstructed Session 6 from Saif's handoff and confirmed D39-D41. Resumed D41 locally. Removed the price-source grants and RBI/PIB price lookups. Connected publisher RSS evidence, source attribution and live news context.
- Built `data/verified_closes.csv` from 6,631 clean closes through September 1 and 66 official BSE closes through December 8. Documented closing-auction limitations in the model card. Yahoo covered 65 of those 66 sessions. Only December 8 exceeded 0.05% (+132.08 points). The Yahoo quote matched Saif's separately observed CTS VWAP; the export itself has no VWAP column.
- The two-report rule verified 0/3 sessions with RSS items (0/5 sampled trading sessions). Appended successive revisions to D41. The final rule uses a stable Yahoo close provisionally, records agreeing closing reports, and skips issuance if any dated report disagrees by more than 0.05%.
- New forecast and audit events append to `ledger-v3.csv`. A newer official BSE export confirms or voids the original anchor. The panel counts provisional, confirmed and void forecasts; metrics use resolved provisional and confirmed forecasts.
- Final temporary replay: December 7 issued at 84,478.13 with ET Markets corroboration and later confirmed against BSE. December 8 skipped issuance (Yahoo 84,539.02, ET Markets 84,407). The December 7 replay used a corrected Yahoo quote; the original published December 7 prediction remains void.
- Final verification: 26 unit tests passed, frontend production build passed, 14 split checks passed and all 248 saved probabilities replayed exactly.
- **Handoff:** D41 is tested locally. Publication, production verification and re-enabling the previously disabled ledger workflow remain pending. No Git commands or real ledger writes this session.
