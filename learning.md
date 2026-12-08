# Learning Log

## Session 4 (2026-12-06)

### Concepts and method
- Fixed the comparator, decision rule, and prediction cutoff before fitting news models. Paired both arms by date, retained no-news days, fit scaling on training rows, and resampled identical 20-day blocks. Consistent LR coefficient signs across eight fits did not establish incremental predictive value.
- Distinguished the prediction target (next close versus today's close) from a realizable holding period (next open to following open). Comparing at equal average exposure separates the effects of market timing and simply holding more cash.
- Froze price-only LR for live feature availability and evaluated the holdout once. The AUC interval includes both chance and the development AUC. For repeatable deployment checks, replay saved OHLC windows without rerunning the evaluation.

### Commands used
Used the project venv to run `src/toi_filter.py`, `src/news_features.py`, `src/wf_news.py`, `src/d35_freeze.py`, and `src/final_evaluation.py development`. The historical one-time invocation was `src/final_evaluation.py open-once`. The repeatable deployment check is `.\venv\Scripts\python.exe -m src.predict`.

### Blockers and resolutions
- The first annual news summary stopped in 2008 because an example-printing loop overwrote the archive end date. Renamed the loop variable and verified the rebuilt summary through March 2022.
- The TOI archive ends before the holdout, and daily P/E lacks a reliable free live source. Used matched development folds for the exploratory news question and price-derived inputs for the frozen model.

## Session 3 (2026-12-03 to 2026-12-04)

### Concepts learned
- **Walk-forward evaluation:** train on the past, test on the next block, roll forward; anchoring test blocks backward from a holdout keeps every block a full year.
- **Purging:** a next-day label for the last training row uses the first test day's price, so that row is dropped. It is a one-day overlap, not feature leakage, but removing it is cheap.
- **A baseline is part of the result:** base rate and "yesterday repeats" run on exactly the same rows. A model "beating 50%" means nothing when the base rate is 53.6%.
- **AUC versus accuracy versus Brier:** a score can rank days better than chance (AUC 0.54) while accuracy stays below the base rate and Brier skill stays near zero.
- **Calibration versus sharpness:** a model that always says about 54% is calibrated and useless; the histogram of predicted probabilities and Brier skill versus the base rate expose it.
- **Block bootstrap:** resampling runs of days keeps volatility clustering; the up/down outcome itself is nearly uncorrelated, so the block length changed the CI width very little here.
- **Pre-registration and selection bias:** write the feature set down before running it, and state that a set chosen after looking at the folds makes those folds optimistic; only a locked holdout stays unbiased.
- **Dataset artefacts can masquerade as signal:** per-day headline caps, a category spike in 2017, and a keyword ("GST") that only exists after 2017 would all let a model learn the era instead of the news.
- **Pooled AUC is not the mean of per-fold AUCs:** per-fold intercepts shift probability levels and blur the pooled ordering.

### Commands used
- `git ls-files`, `git status`, `git rm --cached`, `git log --stat` (before the instruction to stop using git).
- `curl` against the GitHub API and the Harvard Dataverse API (metadata, then a plain GET download).
- `venv/Scripts/python.exe -I` for scripts that read the untrusted downloaded file; `PYTHONPATH=src` for the harness scripts.
- `node scripts/validate_palette.js` (the dataviz skill) to check the chart colours.

### Approach/method followed
One module at a time with a self-test before the next: splitter, then baselines and models, then calibration, then bootstrap. Fixed documented defaults, no tuning. Every plan was shown first and approved. Negative results were reported as the result. Each decision went into `DECISIONS.md` (D19-D31) before the next step.

### Blockers hit and how each was resolved
- **GDELT 429s on every daily probe.** Not resolved. Deferred (D23); Saif will retry off-peak and the TOI archive became the plan B source.
- **Repo-root worry from Session 1.** Checked and found it was already fixed; the home-folder repo is unrelated.
- **Weekly chunks skipped a day.** The old `enddatetime` was 00:00 on the last day. Fixed by ending at 23:59:59.
- **Relative path failed after `cd src`.** Re-ran from the project root.
- **Misstated fold 16 result in chat** (called RF 61.4% below the 60.6% base; it is 0.8 above). Corrected; the wrong sentence was never on disk.
- **Chart text overflow and overlap.** Found by looking at the rendered PNG and fixed.
- **Early TOI rows showed category `unknown`.** Profiling showed this is limited to the early years, so the category filter alone is not the issue.

---


---

## Session 2 (2026-09-24)

### Concepts learned
- **A checkpointed/resumable batch job's correctness has to be tested at the boundary, not just the happy path.** The chunk-boundary infinite-loop bug (a zero-length final chunk recreating itself forever) only showed up because a live smoke test was actually watched end-to-end, including its final iteration — reading the code in isolation made the loop look obviously correct (`chunk_start = chunk_end` looks like harmless progress).
- **A "permanent" error and a "transient" error need different retry treatment, and conflating them is expensive.** GDELT's "Invalid query end date" response looks like any other non-200/non-JSON response on the surface, but retrying it is guaranteed to fail every time (no amount of backoff fixes a malformed request) — treating all errors as equally retryable meant the bug above wasted a full 5-attempt backoff cycle (~10+ minutes) every single time it recurred, instead of failing fast.
- **Comparing a cumulative counter against a per-run counter produces numbers that are individually correct but meaningless together.** `len(completed)` (all-time total) vs `n_chunks` (this run's chunk count) coincidentally matched in one test run, producing a false "2/2 completed" — the fix was tracking distinct per-run categories (`already_done`, `newly_completed`, `failed`) rather than trying to make one pair of numbers serve two purposes.
- **A documented hard API limit (GDELT's 250-record cap, no pagination) interacts badly with a `datedesc` sort.** When a query saturates the cap for a date range, the truncation isn't random — it systematically keeps the *most recent* matches and silently drops earlier ones, meaning a bigger, saturated date window doesn't just return "less data," it returns *structurally biased* data (concentrated toward the end of the window). This is the kind of thing that looks like a small sample-size trade-off but is actually a data-integrity problem.
- **Narrowing a keyword-OR query doesn't reliably reduce match volume against a large media corpus.** Tested three variants (broad → drop generic terms → events-only) against both a known-newsy week and a deliberately ordinary week; all landed at or near GDELT's 250-record cap regardless. The lesson: for a broad media index, almost any moderately-scoped set of terms about a widely-covered topic (Indian financial markets) will be high-volume — cutting a few terms doesn't move the needle when the corpus itself is the bottleneck.
- **Reframing a technical workaround as a feature-design decision can produce a better outcome than the original workaround goal.** The events-only query started as an attempt to reduce request volume (it didn't work for that purpose), but Saif's reasoning — that routine "Sensex closes at X" chatter is redundant with data already in the model (yesterday's Close/Change), while RBI/Budget/scandal news is genuinely new information — turned a failed optimization attempt into a genuinely better feature definition. Worth remembering: when a technical fix fails, it's worth asking whether the underlying goal was still worth pursuing on its own merits.
- **A shared sandbox egress IP's rate-limit behavior can visibly degrade over the course of a single long session.** Early tests saw some chunks succeed on the first or second attempt; by the end of the same session, chunks were failing 100% of 5 attempts each. This is consistent with cumulative load on a shared IP (from this session's own extensive testing, or from other unrelated traffic) rather than a fixed, predictable rate limit — meaning "wait a bit longer" isn't a reliable fix within a single sitting once the pattern starts trending this way.

### Commands used
- `Monitor` (not Bash `run_in_background`) to watch a script's stdout live, line by line, as a much better tool than polling a background task's output file for observing retry/backoff behavior in real time.
- `TaskStop` used repeatedly and deliberately mid-investigation (not just at session end) — stopping a running background job to inspect/fix code before committing to a longer re-run, rather than letting a known-buggy process keep running.
- `WebSearch` to verify GDELT's documented `maxrecords` limit and to research NewsAPI.org/GNews/Marketaux free-tier restrictions before making a build decision, rather than assuming or guessing at API limits.
- Direct `curl` and one-off inline Python (`requests.get` with manual retry loops) to test query variants against GDELT outside of the main script, faster to iterate on than editing and re-running the full module each time.

### Approach/method followed
- Every fix to `news_backfill.py` was verified by actually re-running it and watching the live output, not by reading the diff and assuming correctness — this is what caught both real bugs (boundary loop, misleading summary) this session, continuing the pattern from Session 1's MA-crossover bug.
- Treated "narrow the query" as a hypothesis to test empirically (three variants, two different weeks) rather than a one-shot guess — and was willing to report back "this didn't work" honestly rather than picking a plausible-sounding query and moving on unverified.
- Escalated to the user for a real strategic decision at each genuine fork (pilot scope, chunk size, query design, whether to keep pushing GDELT) rather than picking a direction unilaterally — these were all judgment calls with real trade-offs, not implementation details.

### Blockers hit and how each was resolved
1. **Chunk-boundary infinite loop + permanent-error mishandling** — caught live via Monitor, fixed with `chunk_end + 1 day` advancement and explicit permanent-error detection (see Session 2 summary in `memory.md` for full detail).
2. **Misleading progress-summary logging** — caught by manually cross-checking a reported "2/2 completed" against what was actually observed live (one chunk had failed). Fixed with separate per-run counters.
3. **GDELT rate limiting proved far more persistent than a backoff-tuning problem** — increased backoff (45s→300s cap) and spacing (30s baseline) helped somewhat but did not solve it; one chunk failed 10 consecutive attempts across two runs. **Not resolved** — this is now an accepted constraint to work around patiently across sessions, not a bug to fix.
4. **Monthly/bi-weekly chunking looked like an obvious speed fix but would have silently degraded data quality** — caught before implementing by checking GDELT's actual documented cap behavior and our own cached saturation data first, rather than assuming a bigger window just means "more data, fewer requests."
5. **Query-narrowing, tried as a three-variant empirical test, did not reduce volume enough to help** — resolved by accepting the negative result and pivoting the redesign's justification from "solve the speed problem" to "build a better feature regardless," which is now the actual reason for the change.
6. **GDELT appeared to saturate further as the session went on** (100% failure rate on relaunch vs. partial success earlier) — **not resolved**; session ended with the pilot backfill paused, to resume at a different time in a future session.

---

## Session 1 (2026-09-22 to 2026-09-23)

### Concepts learned

- **A "truncation test" is a cheap, reliable way to verify no-lookahead programmatically**, instead of just reading code and trusting it looks right: rerun the feature function on a prefix of the data (e.g. the first third), and confirm every overlapping row produces an identical value to the full run. If a feature secretly depends on future rows, this catches it immediately. Used for every Phase 3 feature (`PE_percentile`, `RSI`, `bear_market_flag`, `volatility_20d/60d`) — all passed with 0 mismatches.
- **The same real-world concept can need two different, incompatible implementations depending on whether it's used for description or prediction.** Phase 1's "bear market" regime table (peak date → recovery date) is perfectly valid for *describing* history, because by the time you're writing the report you already know when the recovery happened. But that same table would leak if reused as a live feature, because on any date *before* the recovery, the recovery date is future information. The fix was a completely independent, real-time-safe definition (expanding-max drawdown ≥20% *as of today*) — not a patch on the old one.
- **A pandas dtype pitfall**: `some_bool_series.shift(1)` inserts a `NaN` at the first position, which forces the whole Series to upcast from `bool` to `object` dtype (bool can't hold NaN). `~` (invert) on an *object*-dtype series containing Python `bool`s does Python's *bitwise* invert (`~True == -2`, `~False == -1`), not logical NOT — and since both results are truthy, an `&` against a proper bool Series silently degrades until it just returns the left operand unchanged. This produced a MA-crossover count off by ~280x (4,456 vs the correct 16) with no error or warning. Fix: `series.shift(1, fill_value=False).astype(bool)` — never let a boolean shift pass through an intermediate object-dtype state.
- **Overfitting and leakage look opposite, not the same.** Both can produce "something's wrong" results, but the tell is which accuracy number is suspiciously high. Leakage → suspiciously high *test* accuracy (the model is cheating by seeing future/target-derived info). Overfitting → very high *train* accuracy paired with baseline-or-worse *test* accuracy (the model just memorized training rows, generalizing to nothing). Random Forest hit 100% train / 51.83% test this session — that's overfitting, not leakage, and the two need different diagnoses.
- **Tree-based impurity feature importance is biased toward continuous/high-cardinality features.** In the Random Forest sanity check, the four continuous features (`RSI`, `PE_percentile`, `volatility_20d`, `volatility_60d`) dominated importance (~0.20 each) over every binary feature (all <0.02) — partly because continuous features simply offer more possible split points for a tree to exploit, not necessarily because they're 10x more predictive. A fair read would need permutation importance or SHAP (Phase 4 territory), not raw impurity importance.
- **VADER vs. LLM-based sentiment extraction is a real trade-off, not a free lunch.** VADER is a free, deterministic, offline lexicon-based scorer — no API key, no cost, fully reproducible — but it doesn't understand context, sarcasm, or financial-domain nuance. Confirmed directly: "Sensex surges to record high as RBI cuts rates" (clearly very bullish) only scored a mild +0.107, because VADER's general-purpose lexicon doesn't specially weight financial-jargon positivity.
- **GDELT's Doc 2.0 API is a free, no-signup historical news archive** (English coverage from ~2017 onward) — a good fit for this project's headline-retrieval needs without a paid news API subscription. But its documented "1 request per 5 seconds" rate limit appears to be enforced on a *shared* egress IP in this sandboxed environment: manual `curl` tests still got HTTP 429 even after waiting 20+ seconds, meaning our own request pacing alone doesn't guarantee compliance — this needs robust retry/backoff, not just a fixed `sleep()`.
- **Python buffers stdout differently depending on whether it's attached to a terminal or redirected to a file/pipe.** Interactive terminal output is line-buffered (each `print()` shows immediately); redirected output (e.g. a backgrounded process writing to a log file) is block-buffered by default, so `print()` statements can sit invisible in a buffer until the process exits or the buffer fills. This silently hid all progress output from the `news_backfill.py` smoke test, making a stuck process look identical to "no output has happened yet." Fix for next session: `print(..., flush=True)` on every progress line, or run the script with `python -u`.

### Commands used
- `python -m venv venv`, then `venv/Scripts/python.exe -m pip install ...` for pandas/numpy/matplotlib/seaborn/jupyter, later nbformat/scikit-learn/requests/vaderSentiment.
- `venv/Scripts/python.exe -m ipykernel install --user --name=ai-stock-predictor --display-name "..."` and `jupyter kernelspec list` — to diagnose and fix the wrong-environment kernel bug.
- `venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` — the repeated pattern for reproducibly re-running the whole EDA notebook after every edit.
- `curl` directly against the GDELT Doc 2.0 API to manually verify response shape and diagnose the 429 rate-limiting before trusting the Python script's behavior.
- `TaskStop` to cleanly terminate a stuck background task at session end, followed by a process list check to confirm nothing was orphaned.

### Approach/method followed
- Strict step-by-step, module-by-module workflow: build one feature/chart/script piece, run it, read the *actual* printed numbers, verify against expectations, only then move to the next piece. This is what caught both the wrong-kernel bug and the MA-crossover bug — neither would have surfaced from just reading the code.
- "Isolate one variable at a time" discipline, explicitly requested by Saif for the modeling sanity checks: technical features alone → add calendar/volatility → switch model type (Random Forest), each step changing exactly one thing so its individual contrib­ution could be attributed rather than conflated.
- Treated a counterintuitive result (RSI oversold "running backward") as a question to investigate, not an automatic bug or an automatic real-finding — the regime-conditional breakdown (bear-window overlap %, mean vs. median, tail/skew check) is what turned an overstated claim into an accurate, nuanced one.

### Blockers hit and how each was resolved
1. **Notebook silently ran under the wrong Python environment.** A generically-named `"python3"` Jupyter kernel (belonging to a different project's venv) was already registered on the machine and got picked up instead of this project's kernel. Resolved by renaming the registered kernel to a unique `ai-stock-predictor` name pointing explicitly at this project's venv, then doing a full clean restart-and-rerun and confirming `language_info.version` in the notebook metadata matched this venv's Python.
2. **MA50/MA200 crossover count was absurd (4,456 "golden crosses" over 26 years).** Root-caused to the object-dtype bitwise-invert pandas pitfall described above. Fixed with `.shift(1, fill_value=False).astype(bool)`; corrected count (16/16) is sane and matches typical crossover frequency for a 26-year daily series.
3. **RSI "oversold" appeared to run backward from the textbook mean-reversion interpretation.** Rather than accepting either "it's a bug" or "it's a genuine anomaly" at face value, ran a regime-conditional breakdown (69% of oversold days fall inside bear-market windows; forward returns are negative *inside* those windows but positive *outside* them) and a median-vs-mean / tail-skew check. Conclusion: real finding, but regime-dependent — the write-up was revised to be accurate instead of overstated.
4. **Phase 1's retrospective bear-market table would leak if reused as a Phase 3 feature.** Resolved by designing a separate, real-time-safe definition (expanding-max drawdown threshold) specifically for the live feature, keeping the retrospective definition only for descriptive Phase 1 analysis.
5. **No `ANTHROPIC_API_KEY` configured, blocking the CLAUDE.md-specified LLM-based sentiment design.** Resolved per Saif's explicit direction: redesigned the news-sentiment architecture around VADER (free, rule-based, offline), updating CLAUDE.md itself to document this as a deliberate v1 trade-off, while keeping the `get_sentiment()` interface swappable for an LLM-based scorer later.
6. **GDELT rate-limiting (HTTP 429) persisted even with generous manual wait times**, and a stdout-buffering issue hid all progress output from a backgrounded smoke test, making it look stuck with no diagnostic information. **Not yet resolved** — the smoke test was stopped cleanly at session end rather than left running, and both issues are logged as explicit next-session TODOs (see `memory.md`).

## Session 5 (2026-12-06)

### Concepts and method
- Verified the backend contract before building the pages. The API owns price retrieval, caching and inference. Pydantic defines the response fields consumed by the frontend.
- Tested two failure modes separately. A failed Yahoo fetch still produced a real, dated prediction from the CSV. Stopping the API exercised the dashboard's retry state. Repeating the fallback read also confirmed the 30-minute cache avoided a second provider call.
- Checked the production page against the live API, then checked that the chart created its canvas in a browser. After the UI polish, rebuilt both routes. The session date under the gauge is a weekday estimate because the UI has no exchange-holiday calendar.

### Commands used
Served FastAPI with `.\venv\Scripts\python -m uvicorn api.main:app --port 8173` and checked `curl.exe -fsS http://127.0.0.1:8173/api/read` and `curl.exe -fsS http://127.0.0.1:8173/api/history`. Used port 8000 for frontend integration. Ran `npm.cmd run build` in `frontend/` and `npm.cmd --prefix frontend run build` from the root after polishing the UI. The README records the local build and start sequence.

### Blockers and resolutions
- npm could not write to its Windows package cache (EPERM). Retried with approved cache access; installation and the production build succeeded.
- The first headless DOM dump did not confirm the chart. Waited for hydration through Edge DevTools and verified canvas elements alongside the API-backed 54.8% read.

## Session 6 (2026-12-07)

### Concepts and method
- A fresh response and a final close are different checks. Render returned `stale=false` while Yahoo still reported 84,199.85 for December 7. Even agreement on all 1,397 historical closes tested could not validate the newest bar.
- D40 moved issuance to 06:00 IST. Two uncached Yahoo fetches at least 120 seconds apart test stability. D41 adds a separate check for agreement between independent, permitted sources, since a single feed can repeat the same error.
- A prospective ledger preserves what was knowable at issuance. The December 7 void links the bad input to the original prediction and excludes it from scoring while leaving the published record intact.

### Commands used
Saif performed the deployment push manually. The session handoff records checks of the Render read, the live ledger and the source comparisons. Exact shell commands were unrecorded.

### Blockers and resolutions
- Google Finance, Upstox, ET, Moneycontrol and Mint corroborated 84,478.13. BSE returned HTTP 403, and the session's terms review ruled out Google Finance and Upstox for automation. D41 records the independent-source agreement and access requirements.
- The usage limit interrupted D41. Multi-source verification and live news remained in a local, unpushed WIP commit, with scheduled ledger writes disabled pending completion.

## Session 7 (2026-12-08)

### Concepts and method
- Compared unadjusted Yahoo prices by trading date against BSE's Close. November 8 had no Yahoo observation, so the disagreement rate uses 65 matched sessions: 1/65 (1.54%). On December 8 the official close and CTS VWAP differed enough to change the next return's sign relative to December 7.
- Measured the news fallback against the last five actual sessions. Published RSS items, a parsable closing level and two independent reports are three different coverage measures. Counted PTI syndications once and retained links for audit.
- Kept forecast issuance, outcome resolution and official price confirmation separate. Resolution supplies the observed outcome for scoring; confirmation audits the price used to issue the forecast. A void removes a forecast from scoring, including after resolution.
- Tested the prospective path by withholding the manual import during issuance, then making it available for a separate audit in a temporary directory. Repeating the audit produced no duplicate confirmation.

### Commands used
- `python -m src.live_prices` rebuilt the verified history. `python -m src.price_audit --export data/external/bse_sensex_sep_dec_2026.csv` produced the daily comparison and coverage tables.
- Used `src.forward_test.run` with `replay_session` and `audit_only=True` inside temporary directories. Ran `python -m unittest discover -s tests -v`, `python src/wf_splits.py`, `python -m src.predict` and `npm.cmd --prefix frontend run build`.

### Blockers and resolutions
- The September-to-December history gap initially prevented a 21-close feature window. Imported the BSE export and checked session continuity against its Points Change column.
- Rolling RSS feeds yielded at most one usable report on each sampled day. Used a disagreement veto at issuance and a later official audit. Business Standard's feed returned an HTTP error and GDELT timed out during replay; the remaining feeds supplied the ET reports.
