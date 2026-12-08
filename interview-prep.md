# Interview Prep — Rolling Q&A

Grounded in the actual work done each session, not generic ML trivia. Time-series-specific questions are included since they differ meaningfully from the loan project's cross-sectional questions.

## Session 4

**Q: How did you test whether headlines added information?**
A: Compared the same LR with and without three news features on identical training and test dates. We fixed the rule before fitting: the paired 95% block-bootstrap interval for the AUC gain had to sit above zero, and Brier skill had to hold steady or improve. Across 1,976 test days the interval was −0.02375 to +0.00935. News stayed out of the model.

**Q: Why did the economic conclusion change when execution moved to the next open?**
A: The signal needs the completed close. Assuming a fill at that close credits the signal with a price it could not reliably trade at. At 5 bps per side its development CAGR fell from +9.35% with idealised execution to −1.51% open-to-open. Holding 57.76% exposure every day earned +7.53% with less volatility than the signal.

**Q: How did you interpret the final holdout and verify deployment?**
A: We froze price-only LR before opening the holdout. Its 248-day AUC was 0.5108, with a 95% interval from 0.4272 to 0.5941. Accuracy was below the majority baseline and Brier skill was slightly negative. We preserved that result and checked deployment separately: the public predictor reproduced all 248 saved probabilities exactly from 21-row OHLC windows.

## Session 3

**Q: Why does the evaluation use expanding walk-forward folds plus a purge instead of a random split?**
A: A random split would let the model learn from days after the ones it is tested on, so every metric would be inflated. The folds train on all earlier data and test on the next 12 months, rolling forward 20 times (2005-09 to 2025-08). The target is next-day direction, so the last training row's label uses the first test day's close; that row is purged. The self-test also recomputed the target independently from raw `Close` on 500 random rows and asserted train dates always precede test dates.

**Q: Technical features alone gave 51.7-53.3% accuracy. Why is that a result and not a failure?**
A: The base rate (always predict "up") averages 53.6% on the same folds, so none of the three models beat it on average, and each beat it in only 4-5 of 20 folds. With a base rate that high, "above 50%" means nothing. The honest conclusion is that the technical feature set carries almost no next-day signal. The harness reports that as the finding, which is what CLAUDE.md's stance on suspiciously good results requires.

**Q: How did you find the one real signal, and how big is it?**
A: Yesterday-repeats had an AUC of 0.529 in 17 of 20 folds. Logistic Regression on `ret_1d` alone reached 0.540, while the full 9-feature LR fell to 0.502, so the other features diluted it. The coefficient was positive (momentum) in 20 of 20 folds. A 20-day block bootstrap put the AUC CI at [0.525, 0.554], excluding 0.5, but no Brier-skill CI was above zero and accuracy stayed below the base rate. So it ranks days slightly better than chance and is not a usable probability.

**Q: Why a block bootstrap, and what block length?**
A: Daily data has volatility clustering (|return| autocorrelation about 0.28 for ten lags), so an iid bootstrap would give intervals that are too narrow. I used 20-day blocks: the n^(1/3) rule gives 17 for 4,956 days, and `volatility_20d` is a 20-day window. I tested 1, 10, 20 and 40 days and the AUC CI width stayed between 0.026 and 0.032, because the up/down outcome itself is nearly uncorrelated. Every model was scored on the same resampled days, so comparisons are paired.

**Q: What does "calibrated but useless" mean here, and how did you check for it?**
A: The Random Forest looked calibrated (ECE 0.023) only because it hardly moved off the base rate (prediction std 0.027). I added a histogram of predicted probabilities and a Brier skill score versus always predicting the training up-rate. All three full models had zero or negative skill; LightGBM was the sharpest and the most overconfident, with 12.8% of predictions outside 0.45-0.65 and its 0.60-0.65 bins resolving up only about 53-54%.

**Q: The reduced feature set was chosen after looking at the folds. How did you handle that honestly?**
A: I wrote it into `DECISIONS.md` (D28) before running it, with the exact columns (`ret_1d`, `volatility_20d`, `PE_percentile`), the reason `last_dir` was excluded, and the statement that the 20 folds are no longer an unbiased test of it. Only the locked holdout (2025-09-01 onward) is, and it was not touched. The reduced LR got AUC 0.537 [0.521, 0.551] and beat the base rate in 9 of 20 folds, but its mean accuracy was still below the base rate.

**Q: Why switch the news source from GDELT to the Times of India archive?**
A: GDELT's event-driven query hit the 250-article cap on a single week, and after one successful request every later daily probe returned HTTP 429. The TOI archive is a CC0 download from Harvard Dataverse (DOI 10.7910/DVN/DPQMQH, 266 MB, 2001-2022) with real headline text for VADER. It also removes the rate-limit problem. The costs are that it ends in 2022-03, so it cannot cover the holdout, and the live app would use a different source (train/serve skew).

**Q: What did profiling the TOI file reveal that would have misled a model?**
A: Daily counts are nearly constant (about 700 per day in 2012-2018, about 499 from 2019), which looks like a per-day sampling cap. The `business` category jumps to 37,886 headlines in 2017 (versus 5-9k elsewhere), and the keyword hits double that year, largely from "GST". Before 2008 up to 42% of trading days have no keyword hit. A model fed raw counts could learn the era instead of the news, so D30 and D31 require mean sentiment per matched headline, shares or a `has_news` flag, no volume or year features, and past-only rescaling.

**Q: How was the keyword filter protected against being tuned to the results?**
A: The list was fixed in D26 before any news model existed, and D31 changed it (dropping GST and bare "Fed", limiting "budget" to Union/Rail/Interim/Economic Survey, excluding `city.*` and `sports.*`) based on the profile of the data itself, not on any model result. D31 states that it was fixed before any news result was seen.

**Q: What is the biggest remaining weakness in the news plan?**
A: The locked holdout starts 2025-09, but the TOI file ends 2022-03, so a TOI-trained news model can only be judged on the walk-forward blocks, which were already used for development decisions. With about 8 usable blocks (about 2,000 days) the CIs will be wide. A true out-of-sample test needs a different source, which adds the train/serve skew. It is recorded in D31 as needing a decision before any news result is read as evidence.

**Q: What licensing and data-handling issue did you find?**
A: The GitHub repo is public and the raw SENSEX CSV plus the derived CSVs are in the pushed first commit. The data source's redistribution terms were not checked, so D22 flags it. The TOI file is CC0 but 266 MB, so `data/external/` is gitignored, and the profiling scripts read it with `python -I` because it is untrusted input.

---


---

## Session 2

**Q: Why did switching to bigger chunks (monthly or bi-weekly) turn out to be a bad idea for the GDELT news backfill, even though it would have meant far fewer API requests?**
A: GDELT's Doc 2.0 API has a hard cap of 250 results per query with no pagination — confirmed from their own documentation. Checking our own already-cached data showed weekly (7-day) chunks were *already* hitting that cap 5 times out of 9 under the original query. A bigger window doesn't just risk losing a few extra articles at the margin — because results are sorted `datedesc` and truncated at 250, a saturated bigger window systematically keeps only the most recent portion of the window and silently drops everything earlier. That's not a smaller sample, it's a structurally biased one: most of a capped month's trading days would show zero headlines not because nothing happened, but purely as an artifact of the truncation. That's the kind of thing worth treating as a data-integrity red flag, the same category of concern as leakage, even though it's not leakage itself.

**Q: You tried narrowing the search query to reduce article volume. Why didn't that work, and what did you learn from it not working?**
A: Tested three progressively narrower query variants — dropping generic terms, then an events-only query with corporate earnings included, then without — against both a known-newsy week (the week of the Fed's September 2024 rate cut) and a deliberately ordinary week chosen specifically to rule out "that week was just unusually busy." Every single test landed at or within ~90% of the 250-record cap regardless of query narrowness or how newsworthy the week actually was. The lesson: for a broad, high-volume media index like GDELT, cutting a handful of search terms doesn't meaningfully reduce match volume when the underlying topic (Indian financial markets) is covered by enough outlets publishing enough daily articles that almost any reasonably-scoped query stays saturated. It would take a much more aggressive approach (named entities, domain restriction to a handful of outlets) to actually get under the cap — not something worth pursuing given the uncertain payoff and the cost of each test under persistent rate limiting.

**Q: The news-sentiment feature ended up being redefined around discrete events (RBI policy, Budget, scandals, global shocks) instead of routine market mentions. Was that a data-engineering compromise, or a real improvement — and how do you know the difference?**
A: It started as an attempt to solve the request-volume problem (it didn't — see above), but it's a genuine improvement independent of that: routine "Sensex closes at X" articles are almost entirely redundant with data the model already has from the technical features (yesterday's `Close`, `Change`) — scoring the sentiment of an article that just restates a number you already have adds noise, not information. RBI policy decisions, Budget announcements, corporate scandals, and global market shocks are genuinely new information not captured anywhere else in the feature set. The way to tell a real improvement from a rationalized compromise is asking what information the feature actually adds beyond what's already there — and the answer here is concrete and specific, not just "well, we have to do something." The trade-off that has to be stated honestly (for the model card later): most days will show "no news available" under this definition, and that's a *feature* of the design (most days genuinely have no major event), not a coverage gap to apologize for.

**Q: Explain the difference between a "transient" and a "permanent" error in a retry loop, using the specific bug you found this session.**
A: A transient error (like an HTTP 429 rate limit) might succeed if you just wait and try again — the underlying request was fine, the server was just temporarily unable to serve it. A permanent error means the request itself is invalid and will fail identically no matter how many times or how long you wait — GDELT's "Invalid query end date" response (triggered by an accidentally-zero-length date range from a chunking boundary bug) is exactly this: retrying a malformed date range doesn't fix the fact that it's malformed. The bug was that the retry logic treated every non-success response the same way, so this permanent error burned a full 5-attempt, ~10-minute backoff cycle every single time it recurred, and because the chunk was never marked complete, it recurred forever in a tight loop. The fix required explicitly detecting the permanent-error case and marking it "done" immediately (no data is possible, so nothing is gained by retrying), separately from the genuinely-transient rate-limit case which does keep retrying.

**Q: Why was it important to verify these bug fixes by watching a live run instead of just re-reading the corrected code?**
A: Because the original bugs looked correct on inspection too — `chunk_start = chunk_end` reads as obviously-fine forward progress unless you trace through what happens at the exact final boundary, and a summary line comparing two differently-scoped counts looks like ordinary logging unless you happen to know one of the two chunks it's summarizing actually failed. Both bugs were only caught by watching the actual live output of a real run end-to-end (using the Monitor tool to stream stdout) and noticing when the *behavior* didn't match what should be happening — the same principle as catching the Phase 1 MA-crossover bug by noticing an impossible count rather than trusting that idiomatic-looking pandas code was doing the right thing.

## Session 1

**Q: Why does this project require a time-based train/test split instead of a random shuffle split, and where did that actually matter this session?**
A: The data is sequential — each row's features (rolling volatility, RSI, expanding P/E percentile) are built from everything up to that date, and the whole premise is predicting the *future* from the *past*. A random shuffle split would let the model train on rows chronologically after its test rows, silently handing it information (e.g., a rolling-window value that "knows" about a future price move a few days later) that wouldn't be available at real prediction time. Concretely this session: both informal Logistic Regression/Random Forest sanity checks used an 80/20 split *by row order after sorting on Date*, never `train_test_split(..., shuffle=True)`.

**Q: Give a concrete example from this project of a feature that would leak if built naively, and how it was actually fixed.**
A: The P/E percentile feature. The Phase 1 EDA computed P/E quintiles using the *full 26-year sample* — completely fine for a one-time descriptive report, but invalid as a live feature, because on any given historical date, "which quintile is today's P/E in" would have been computed using P/E values from years in the future. The fix in Phase 3 was an **expanding-window** percentile: at each row, the value is the fraction of *all P/E values up to and including that row* that are ≤ today's value, implemented with an incrementally-maintained sorted list (`bisect`) for efficiency. Verified with a truncation test — rerunning the function on the first third of the data reproduced identical values for every overlapping row.

**Q: Walk through the MA50/MA200 crossover bug — what went wrong and how was it caught?**
A: `above.shift(1).fillna(False)` looked like a reasonable way to get "was MA50 above MA200 yesterday," but `shift()` inserts a `NaN` at the first row, and a boolean pandas Series can't hold `NaN` — so the whole Series silently upcasts to `object` dtype. Applying `~` (invert) to an *object*-dtype series of Python `bool`s does Python's bitwise invert (`~True == -2`, `~False == -1`) instead of logical NOT, and both are truthy — so the intended `&` (AND) silently degraded to just returning the original series unchanged. The result: 4,456 "golden cross" events reported over 26 years, when a real MA crossover should happen a couple dozen times at most. It was caught not by reading the code again, but by treating the *count itself* as evidence — 4,456 out of 6,611 valid rows is roughly two-thirds of all days, which is definitionally impossible for a "crossover event." Fixed with `.shift(1, fill_value=False).astype(bool)`, which never leaves the boolean dtype; corrected count was 16 golden / 16 death crosses.

**Q: The Random Forest sanity check hit 100% training accuracy. Does that mean there's a leakage bug?**
A: No — that's actually the opposite failure signature. Leakage shows up as suspiciously **high test accuracy** (the model is secretly using information it shouldn't have access to at prediction time). 100% **training** accuracy with test accuracy still stuck at baseline (51.83%, no better than a coin flip plus historical drift) is **overfitting**: with unconstrained tree depth and continuous features that have near-unique values per row (RSI, P/E percentile, volatility), a Random Forest can carve out a leaf for almost every individual training example — pure memorization, zero generalization. The diagnosis matters because the fix is completely different: overfitting calls for regularization (max depth, min samples per leaf, fewer/better features), while leakage calls for auditing exactly which information a feature is allowed to see.

**Q: Why was the Volume_Cr/Turnover_Rs_Cr missing-value strategy based on run-length rather than a simple "before/after 2005" date cutoff?**
A: Because the actual missingness pattern (once checked, not assumed) wasn't a single clean historical cutoff — `Volume_Cr` had one dominant structural gap (2000 to mid-2005) *plus* a long scattered tail of isolated 1-3 day gaps through 2023. A date-cutoff rule would have either left recoverable modern-era short gaps as NaN for no good reason, or worse, linearly interpolated across the multi-year historical gap, fabricating volume figures across a totally different market era and scale. Checking actual consecutive-missing-run lengths showed a clean, non-arbitrary separation: every structural-era run was ≥6 trading days, every scattered modern-era run was ≤3 days — so a threshold of 5 cleanly and correctly classifies every single gap in this dataset without any edge cases sitting near the boundary.

**Q: Why does RSI oversold get interacted with a bear-market flag instead of used as a standalone feature, but RSI overbought doesn't?**
A: Because the evidence supported different treatments for each. Breaking oversold (RSI<30) days down by whether they fell inside a real bear-market window showed two very different behaviors being averaged together: 69% of oversold days occurred inside bear markets, where forward returns kept falling (crash continuation, not a bounce), while oversold days *outside* a bear market showed the classic textbook bounce (above-baseline forward return). A standalone oversold feature blends both regimes into one number that doesn't represent either accurately. Overbought (RSI>70), by contrast, showed the *same* direction (momentum continuation, above-baseline forward return) in both regimes and under both mean and median — a genuinely regime-independent signal, so it didn't need the same interaction treatment.

**Q: Why is 52-60% considered a realistic target for daily SENSEX direction prediction, and what would make you suspicious of a much higher number?**
A: The naive "always predict up" and "repeat yesterday's direction" baselines on this 26-year dataset both sit at ~53.6-53.8% — already close to a coin flip, which is expected for a broad equity index over that long a horizon. Any backtest claiming much higher than the 52-60% range (e.g. approaching the 80% Saif originally hoped for) should be treated as a bug to investigate first — almost always some form of lookahead, a wrong shift/lag, or a misaligned join — not a genuine breakthrough, especially since no institutional player with vastly more data/compute reliably clears that bar either. This session's informal sanity checks (52.42% and 51.98% Logistic Regression, 51.83% Random Forest, none beating even the simple baselines) are actually the *expected* honest outcome, not a disappointing one.

**Q: Why does the project use VADER instead of an LLM call for news sentiment in v1, and what's the actual cost of that choice?**
A: Purely practical: no `ANTHROPIC_API_KEY` was configured in this environment, and the alternative (asking Saif to set one up and pay per-call costs for ~500+ historical sentiment extractions) wasn't worth it for a first pass. VADER is a free, deterministic, rule-based lexicon scorer — no API key, no cost, fully offline and reproducible — but it doesn't understand context, sarcasm, or financial-domain nuance. Confirmed directly in testing: a clearly very bullish headline ("Sensex surges to record high as RBI cuts rates") only scored a mild +0.107 rather than strongly positive, because VADER's general-purpose lexicon doesn't specially weight financial jargon. The extraction interface (`get_sentiment(headlines) -> (score, tags)`) was kept identical regardless of implementation specifically so an LLM-based scorer could replace VADER later without touching any calling code.

**Q: What is a "no-lookahead truncation test" and why use it instead of just reasoning about the code?**
A: Rerun the feature-computation function on a prefix of the dataset (e.g. the first third) and check that every row in the overlap produces an identical value to the full-dataset run. If a feature secretly depends on data past its own row — even in a subtle way that isn't obvious from reading the code — this test catches it immediately, because truncating the data changes what "the future" contains and the function's outputs for the (unchanged) earlier rows must not move. This was applied to every Phase 3 feature this session (P/E percentile, RSI, bear-market flag, both volatility windows) with 0 mismatches each — a stronger guarantee than "the code looks like it only uses `.rolling()` and `.expanding()`," especially after the MA-crossover bug showed that innocent-looking pandas code can silently misbehave.

**Q: What's the difference between the Phase 1 EDA's "bear market" regime table and the Phase 3 `bear_market_flag` feature, and why do both need to exist separately?**
A: The Phase 1 table marks an entire peak-to-recovery *window* as "bear market," including the whole recovery leg — but knowing when the recovery completes (the window's end date) is future information relative to any date before that recovery actually happens, so directly reusing that table as a feature would leak. The Phase 3 feature instead asks a question answerable in real time, using only past-and-current data: "is today's drawdown from the running all-time high at or beyond -20%?" It flags fewer days than the retrospective window would (22.39% of history vs. the much larger day-count implied by full recovery windows) because it turns off the moment drawdown improves past -20%, even while the market is still technically mid-recovery under the Phase 1 definition. Both serve legitimate but different purposes: the retrospective table for describing history accurately in a report, the real-time flag for anything the model will actually use to predict the future.

## Session 5

**Q: How does FastAPI serve the same model that was evaluated?**
A: `/api/read` passes recent completed OHLC bars to `src.predict.predict`, which loads the frozen pipeline and derives the inputs from the latest 21 bars. Pydantic defines the probability, factors, metrics and date returned to the app. The separate history route supplies the chart and saved economic results.

**Q: What does the user see if price retrieval fails?**
A: The API reads the cleaned CSV, runs the same predictor, and returns the actual last row date with `stale=true`. The dashboard displays that date and a stale-data badge. If the API itself is unavailable, the page offers a retry. We exercised both paths locally.

**Q: Why put the cache in the API?**
A: Multiple visitors can share one provider fetch per lookback. Each lookback has an in-process lock and a default 30-minute expiry. A second read during the forced-failure check reused the fallback with just one provider attempt. Each server process has its own cache.

**Q: What does the predict.py self-test establish?**
A: `.\venv\Scripts\python.exe -m src.predict` replays 248 saved 21-row OHLC windows and checks exact equality with their saved holdout probabilities. Session 4 verified that replay. It checks inference consistency without refitting or reopening the holdout. Session 5 separately checked HTTP responses and rendering.

**Q: Why show the training base rate and the holdout interval beside the probability?**
A: The 54.8% live read was close to the 53.7% training up-rate. Holdout AUC was 0.511 with a 95% interval of 0.43–0.59, which includes chance at 0.50. The gauge marker and track-record copy give users both comparisons before they interpret the estimate.

**Q: When do you set NEXT_PUBLIC_API_URL for deployment?**
A: Set it to the API origin before `npm.cmd run build`. Next.js inlines direct public-variable references in browser bundles at build time, so a changed public URL requires rebuilding those bundles. This dashboard fetches from the server-rendered page. The local instructions keep the same variable set for both build and start.

## Session 6

**Q: How can someone tell that a live forecast was made before its outcome was known?**
A: D39 records the probability, model version, input close and issuance timestamp on the ledger branch before the target session opens. The outcome is appended later. The Live track record panel reads those records through /api/ledger.

**Q: Why void the December 7 forecast instead of recomputing it with the official close?**
A: The published forecast used 84,199.85. Recomputing with 84,478.13 would evaluate a different forecast. Appending a linked void preserves the original inputs for audit and excludes that observation from the accuracy and probability metrics.

**Q: What did the 1,397 historical matches and D40's two-fetch check tell you about Yahoo?**
A: The historical comparison established agreement over the tested overlap. The two-fetch check tests whether the newest quote changes between requests. Yahoo kept returning the same wrong December 7 close, which is why D41 calls for independent corroboration before issuing a forecast.

**Q: How would you evaluate live news without leaking future headlines into the track record?**
A: D41 specifies recording the frozen baseline and a separate news-adjusted probability before the target session opens, then comparing them on the same first 250 resolved, non-void pairs. This was a registered plan at session end. The implementation was unfinished and the ledger workflow was disabled.

## Session 7

**Q: What did the December 8 mismatch establish about the price input?**
A: Yahoo returned 84,539.02 and BSE closed at 84,406.94. Against December 7's 84,478.13, those values imply opposite return directions. Yahoo matched the CTS VWAP Saif observed separately. The CSV established the official close but did not contain a VWAP series for a broader test.

**Q: What evidence led you to loosen the two-report requirement?**
A: Three of the last five trading sessions had publisher RSS items. None yielded two independent closing reports. We kept a dated conflicting report as a veto and accepted a stable Yahoo close provisionally when no report conflicted. This was a rolling snapshot, so we cannot infer a long-run coverage rate from it.

**Q: Can an unconfirmed prediction contribute to accuracy or calibration metrics?**
A: Once its target has resolved, a provisional prediction contributes to the live metrics alongside confirmed predictions. A later BSE audit appends a confirmation within tolerance or a void if the anchor differs by more than 0.05% of the official close. A void removes it from the scored cohort. Confirmation alone tells us nothing about whether the model predicted the direction correctly.

**Q: Why did the December 7 replay confirm a forecast when the real ledger shows a void?**
A: The replay saw Yahoo's corrected 84,478.13, corroborated by ET Markets. The original run saw 84,199.85. Historical feeds can be revised. Only the original append-only prediction records what the live model actually knew, so the replay is a software check and cannot replace the published result.
