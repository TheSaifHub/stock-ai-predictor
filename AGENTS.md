# AGENTS.md — Project Brain

**User:** Saif
**Project:** Stock AI Analyst (SENSEX Market Direction Predictor)
**Purpose of this file:** the source of truth for how Codex should operate on this project. Read it in full before doing anything.

---

## Project Overview

### What this project is
An **end-to-end market analysis and prediction web app**: starting from historical SENSEX index data (2000–2026) and live financial/political news, we (1) analyze the data and extract market insights with charts, (2) clean and transform it into a model-ready dataset, (3) engineer features from both historical patterns and news sentiment, (4) train and evaluate a model that estimates the **probability of the index moving up or down**, and (5) serve this through a modern web app with live, animated charts.

The pipeline order is fixed and must not be reshuffled: **Analysis → Cleaning/Transformation → Feature Engineering (technical + news) → Modeling → App.**

### Why this project exists (the actual point)
This is a **learning + portfolio project** demonstrating a full quant-adjacent ML pipeline: time-series feature engineering, sentiment extraction from unstructured news, honest backtesting, and a production-style web app. The deliverable is understanding, clean reproducible code, real backtested results, and a story Saif can defend in an interview — not a tool anyone should actually trade real money on.

### A note on accuracy expectations (read this before building anything)
Saif's stated goal is a model that predicts "what will happen today," ideally around 80% accurate. **This target must be corrected before it shapes any code:**

- No public or private model — including institutional hedge funds with vastly more data and compute — reliably hits 80% accuracy on daily market direction. If a backtest ever shows numbers that high, the default assumption is **data leakage or lookahead bias**, not a breakthrough. Codex must treat a suspiciously high accuracy as a bug to investigate, not a result to report.
- A realistic, honest target for daily directional accuracy is **roughly 52–60%** — small edges over a coin flip are considered meaningful in this domain, especially if they come with well-calibrated probabilities (e.g., "62% chance of an up day") rather than blunt yes/no calls.
- The deliverable is therefore framed as **"probability of direction, with a calibration/backtest report,"** never as a confident daily forecast. The app must visibly communicate uncertainty (a probability/confidence gauge, historical accuracy of the model shown alongside the prediction) — never a bare "SENSEX will go UP today."
- This framing is non-negotiable and applies to every phase below, including the app's UI copy.

### Data
- The raw dataset is `SENSEX_01012000_02092026.csv`, placed in the **`data/`** folder at the project root. Codex must load it from there.
- Columns (already inspected): `Date, Open, High, Low, Close, Points_Change, Change, Volume_Cr, Turnover_Rs_Cr, PE, PB, Div_Yield`. 6,631 daily rows, Jan 2000 – Sep 2026.
- Known data-quality issues (confirmed in prior analysis, don't re-discover from scratch — verify and build on this):
  - `Volume_Cr` has `-` placeholders (~22% missing, concentrated pre-2005) — convert to NaN, do not naively impute across the whole history.
  - `Turnover_Rs_Cr` has ~3% missing, scattered.
  - Date is stored as `D-Month-YYYY` text, needs datetime conversion.
- **The raw file in `data/` is read-only.** Never overwrite, rename, or edit it. All cleaning outputs go to new files.
- Cleaned output must be saved as **`data/clean_sensex_data.csv`** (exact name, mirroring the loan project's `clean_loan_data.csv` convention).
- This is **index-level data only** — no individual company data yet. The v1 app predicts SENSEX direction, not stock picks. Per-company expansion is a clearly separate future phase (see "Out of scope for v1" below).

### Out of scope for v1 (do not build unless Saif explicitly asks)
- Individual stock/company-level predictions (needs separate per-stock datasets).
- Real-money trading integration or brokerage APIs.
- Any UI copy that could read as investment advice ("you should buy/sell X").

---

## The Phases

### Phase 1 — Exploratory Analysis & Market Insights
Goal: understand the data and document what's actually in it before building anything on top.

- Data profiling: shape, dtypes, missing values (count and %), duplicates, summary statistics.
- Time-series charts: price trend (log scale), rolling volatility, drawdown from all-time high.
- Regime analysis: bull/bear periods (e.g. ≥20% drawdown from peak), their duration and recovery time.
- Valuation analysis: P/E and P/B quintiles vs forward 1-year returns — this has already shown a meaningful negative correlation (~-0.46) in prior exploration and is a strong candidate feature.
- Technical indicator sanity checks: MA50/MA200 crossovers, RSI — test each one's actual historical predictive value before trusting it. (Prior exploration found MA crossovers had **no meaningful predictive edge** in this dataset — don't assume popular indicators work; verify.)
- Seasonality: average return by month, by day of week.
- Every chart must have a title, labeled axes, and a **one-to-two-sentence takeaway** written under it in the insights document. No decorative charts.
- Save charts to `results/eda/` and write findings to `docs/market_insights.md` (top insights first, each backed by a specific chart or number that was actually computed).
- Flag anything that looks like it would cause leakage later (e.g. any column derived using future information).

### Phase 2 — Cleaning & Transformation
Goal: a trustworthy, model-ready dataset and a record of exactly what was done to it.

- Fix data types (Date → datetime), convert `-` placeholders to NaN, convert Volume/Turnover to numeric.
- Missing values: choose a strategy per column based on what Phase 1 showed (e.g. flag pre-2005 volume as a separate "data available" indicator rather than blindly imputing), and **log the reasoning in `DECISIONS.md`**.
- Outliers in price/change columns are expected (real market shocks) — do not remove them; document why they're kept.
- Save the result as **`data/clean_sensex_data.csv`**, then print a before/after summary (rows, columns, missing values).
- Cleaning code lives in `src/clean_data.py` so the cleaned file can be regenerated from the raw file at any time.

### Phase 3 — Feature Engineering (Technical + News)
Goal: build the feature set the model will actually use, from both historical patterns and live news.

**Technical features (from historical data):**
- Returns and rolling volatility (multiple windows).
- Moving averages and their relationship to price (only keep ones shown to have real predictive value in Phase 1).
- RSI, and other indicators — each one only added if it earns its place with evidence, not because it's popular.
- P/E and P/B relative to their historical distribution (e.g. current percentile).
- Calendar features (month, day-of-week) given the seasonality found in Phase 1.

**News/sentiment features (new for this project — not present in the loan project):**
- Pull financial and India-political news via web search / news API, scoped to what could plausibly move the index (RBI policy, budget, global markets, major corporate/economic events).
- Extract a structured sentiment score (e.g. -1 to +1) and event tags from each day's relevant headlines using **VADER** (`vaderSentiment` or NLTK's VADER), a free, deterministic, rule-based sentiment lexicon/scorer — not an LLM API call. This is a deliberate cost-conscious design choice for v1: no API key, no per-call cost, no network dependency on an LLM provider at inference time, fully offline and reproducible. Known trade-off, stated honestly: VADER does not understand context, sarcasm, or financial-domain nuance the way an LLM would, so its sentiment scores will be noisier than an LLM-based extractor, especially on headlines where tone and literal wording diverge. The extraction interface is kept reusable (`get_sentiment(headlines) -> (score, tags)`) specifically so an LLM-based scorer could be swapped in later without changing callers, but that swap is not required for v1.
- **Critical leakage rule specific to this project:** a news feature for date `T` must only use news published on or before date `T`, and the target must be the *next* day's direction. Any pipeline that lets same-day-close news leak into predicting that same day's close is invalid — treat this the same severity as the loan project's "no test-set peeking" rule.
- Log every feature and its rationale in `DECISIONS.md`, same as the loan project.

#### News & Web Search Integration — explicit setup (this is a required subsystem, not optional)

This project needs **two separate news pipelines** that work differently — Codex must build both, and must not conflate them:

**1. Historical news backfill (for training data, one-time / periodic batch job)**
- Purpose: give every historical trading day in `clean_sensex_data.csv` a matching sentiment/event feature so the model can learn from it.
- Source options to evaluate and pick from (log the choice and why in `DECISIONS.md`): a financial news API with a historical archive (e.g. a paid/free-tier news API with date-range search), or Codex's own web-search tool used in a scripted loop over date ranges if no archive API is available/affordable.
- Because 26 years of day-by-day news is a lot to fetch and process, this should be built as a **resumable batch script** (`src/news_backfill.py`) — checkpointed so it can be stopped/restarted without re-fetching completed dates, and rate-limit aware.
- Realistically, full daily granularity for 2000–2010 may not be available or worth the cost — it's acceptable (and should be logged as a decision) to start the news feature from a later date where good coverage exists, and treat earlier rows as "no news feature available" rather than fabricating sentiment.
- Output: a `data/news_sentiment.csv` (or similar) keyed by date, with sentiment score + event tags, joined into the feature set in Phase 3.

**2. Live news lookup (for the running app, Phase 5 — real-time, per request)**
- Purpose: when a user opens the app, "today's read" needs today's actual news, not stale training data.
- The **backend API** (`api/`), not the frontend, is responsible for this: on a prediction request, it does a live web search / news API call scoped to the last ~24 hours (RBI/budget/global markets/major India political and economic news), extracts sentiment the same way the backfill script does, and feeds it into `src/predict.py` alongside the latest technical features.
- **Reuse the exact same sentiment-extraction logic from the backfill script** (same VADER scoring function, same output schema) — a live pipeline that scores news differently from how the model was trained on would silently break the model's assumptions. Refactor the sentiment extraction into a shared module (`src/news_sentiment.py`) that both `news_backfill.py` and the live API import, rather than duplicating logic.
- Cache the live news fetch for some reasonable window (e.g. 15–30 minutes) so repeated user visits don't re-trigger a fresh search every time — log the caching choice in `DECISIONS.md`.
- If the live news fetch fails or returns nothing usable, the app must **fail gracefully**: show the prediction based on technical features alone with a visible note that news data was unavailable, never silently substitute fake/default sentiment.
- When Codex has access to MCP web-search or news connectors in this environment, prefer those over hand-rolled scraping; note in `codex-setup` suggestions below if a better-suited connector is found.

### Phase 4 — Modeling & Evaluation
Goal: a direction-probability model whose performance numbers can be trusted, with the accuracy expectations from the top of this doc enforced throughout.

1. **Time-based split, not random.** This is a time series — train on earlier years, validate/test on later years. A random shuffle split (as might be used for the loan project) would leak future information and is not acceptable here.
2. **Walk-forward validation:** re-train/re-validate across rolling time windows rather than a single train/test split, to get a realistic sense of how the model would have performed if used live over multiple years.
3. **Baseline:** a naive baseline (e.g. "predict yesterday's direction repeats," or the unconditional up/down base rate) must be reported first — any model must beat this baseline to be worth reporting at all.
4. **Candidates:** Logistic Regression (interpretable baseline), Random Forest, Gradient Boosting (XGBoost/LightGBM). Compare honestly against both the naive baseline and each other.
5. **Metrics:** accuracy alone is not enough — report precision/recall/F1 for "up" and "down" classes separately, ROC-AUC, and **calibration** (do predicted 70% probabilities actually resolve up ~70% of the time historically?). Calibration is especially important here since the app will show a probability to users.
6. **No test-set peeking, no cherry-picking the reporting period.** If accuracy varies a lot by year/regime, show that variance rather than only reporting the best window.
7. **Interpretability:** feature importance / SHAP — which technical or news features actually drive predictions, and does that make market sense.
8. **Save the final model** (`models/sensex_model.joblib`, full preprocessing + model pipeline) and `src/predict.py` that takes the latest data + today's news and returns a probability plus the top contributing factors.

### Phase 5 — App & Frontend (only when Saif explicitly asks)
A modern web app showing today's market read: direction probability, confidence, the historical backtested accuracy of the model, and the top factors behind the current prediction — framed as an educational analysis tool, not investment advice.

**Architecture:** the frontend never loads the model itself. A small backend API loads `models/sensex_model.joblib` (through `src/predict.py`) and the frontend talks to it over HTTP. Same split as the loan project.

**Frontend stack (matches the loan project's Phase 4 stack, plus a charting upgrade for the "moving charts" requirement):**
| Layer | Tool | Why |
|---|---|---|
| Framework | Next.js (App Router) + React | Same as loan project |
| Language | TypeScript | Same as loan project |
| Styling | Tailwind CSS | Same as loan project |
| UI components | shadcn/ui (Radix-based) | Same as loan project |
| Charts (static/analytical) | Recharts | Insight dashboard charts (same role as loan project) |
| Charts (live/animated market feel) | **TradingView Lightweight Charts** or **Recharts + Framer Motion** | For the "modern, moving chart" look Saif wants — animated price line, live-updating feel, candlestick view. Lightweight Charts is purpose-built for financial data and looks professional out of the box. |
| Animation | Framer Motion | Smooth transitions, animated number counters for the probability gauge, subtle chart-entry animations |
| Forms & validation | React Hook Form + Zod | If any user input is needed (e.g. date range selector) |
| Icons | Lucide React | Consistent icon set |
| Data fetching | TanStack Query | Clean loading/error states for API calls |
| Deployment | Vercel (frontend), Render/Railway (API) | Same as loan project |

**Pages/features to aim for:**
- **Today's Read (home page):** direction probability gauge (animated), model's historical accuracy shown right next to it (never shown alone without context), top contributing factors in plain language, clear "educational tool, not financial advice" disclaimer.
- **Live-feel chart:** animated SENSEX price chart (Lightweight Charts), with the moving-average lines and marked historical bear-market periods from Phase 1.
- **Insights dashboard:** the market-insight charts from Phase 1 (P/E vs forward returns, seasonality, drawdowns), so the app shows the analysis behind the prediction, not just a black-box number.
- **Model card / About page:** what the model is, its real backtested metrics, its known limitations (index-level only, no guarantee, news-sentiment noise), and the disclaimer — same spirit as the loan project's model card.
- **Responsive and accessible:** mobile-friendly, keyboard-navigable, light/dark mode.

**Frontend rules (same discipline as the loan project):**
- Never hardcode a prediction or fake the probability gauge — every displayed number comes from the real API.
- Never let UI copy imply certainty ("SENSEX will rise today") — always probability + confidence framing.
- Show loading and error states; never let the app crash on a down backend.
- Keep API URL and config in environment variables.
- Build component by component (chart → probability gauge → factors panel → insights dashboard), verifying each before the next.

### Stack (all free, open source)
| Layer | Tool |
|---|---|
| Data handling | pandas, numpy |
| Charts (analysis) | matplotlib, seaborn |
| News/sentiment | web search / news API (historical backfill via `src/news_backfill.py` + live lookup in `api/`) + shared VADER-based rule-based sentiment extraction (`src/news_sentiment.py`, no API key/cost; interface kept swappable for an LLM-based scorer later) |
| Modeling | scikit-learn, XGBoost / LightGBM |
| Interpretability | SHAP |
| Model saving | joblib |
| Environment | Python venv + `requirements.txt` |
| API (Phase 5) | FastAPI + Pydantic + Uvicorn |
| Frontend (Phase 5) | Next.js + React + TypeScript + Tailwind CSS + shadcn/ui + Framer Motion |
| Frontend charts (Phase 5) | Recharts (analytical) + TradingView Lightweight Charts (live-feel) |
| Hosting (Phase 5) | Vercel (frontend), Render / Railway (API) |

### Definition of done
The project is complete when we have: a market insights document with real charts, `data/clean_sensex_data.csv` reproducible from a cleaning script, a documented news-sentiment feature pipeline with the leakage rule enforced, a naive baseline plus at least two candidate models compared honestly via walk-forward validation, calibration-checked probabilities (not just accuracy), feature importance, a saved model with a working `predict.py`, and all runs reproducible from logged seeds and configs. If Saif has started Phase 5, done also means a working frontend that displays real predictions and real historical accuracy from the API, with an unmistakable "not financial advice" framing throughout.

---

## Session Control (non-negotiable)
- Do not begin any work until Saif types exactly `start`.
- Do not end a session until Saif types exactly `end`.
- Never push code to git/GitHub unless explicitly instructed to do so in that specific turn. Assume no push authority by default.

## On "start"
1. Read `memory.md` in full (if it does not exist yet, this is Session 1 — say so).
2. Summarize, in plain language, where the project left off.
3. Propose next step(s) based on current state and the phases above — use judgment, not a checklist.
4. Wait for Saif's go-ahead before writing or running any code.

## On "end"
1. Append an entry to `memory.md`:
   - Session start timestamp
   - Session end timestamp
   - Summary: what was done, what was decided, what's still open
2. Update `learning.md`:
   - Concepts learned this session (not just what was coded)
   - Commands used
   - Approach/method followed
   - Blockers hit
   - How each blocker was resolved
3. Update `interview-prep.md`:
   - New Q&A generated from the actual work done this session — grounded in what was really built/decided, not generic ML trivia. Include time-series-specific questions (why time-based split, what leakage looks like here, how calibration was checked) since these differ from the loan project's cross-sectional questions.

## On project completion
Generate `final-interview-prep.md` — a comprehensive, rigorous Q&A covering the project end to end (market insights, feature engineering including the news pipeline, model choice, walk-forward validation, calibration, what would be done differently, and why 80% daily accuracy was never a realistic or safe target).

---

## File map
| File / Folder | Purpose |
|---|---|
| `data/` | Raw CSV (read-only) and `clean_sensex_data.csv` (generated). |
| `src/` | Scripts: `clean_data.py`, `feature_engineering.py`, `news_sentiment.py`, training, evaluation, `predict.py`. |
| `notebooks/` | Exploration notebooks (EDA, feature experiments, modeling experiments). |
| `results/` | `results/eda/` charts, backtest/calibration plots, metrics tables. |
| `models/` | Saved model artifacts. |
| `api/` | (Phase 5) FastAPI backend that serves the model. |
| `frontend/` | (Phase 5) Next.js + TypeScript frontend app. |
| `docs/` | `market_insights.md`, model card, other write-ups. |
| `memory.md` | Session log. Read at the start of every session to resume exactly where things left off. |
| `learning.md` | Session-by-session learning log — concepts, commands, approach, blockers, resolutions. |
| `interview-prep.md` | Rolling interview Q&A, updated every session. |
| `final-interview-prep.md` | Comprehensive final Q&A, created once the project is complete. |
| `DECISIONS.md` | One entry per meaningful decision and its reasoning (missing-value strategy, feature engineering, news-pipeline design, model choice, threshold/calibration). Kept separate from memory.md so it stands alone as a clean artifact. |

## Engineering discipline
- **Reproducibility:** fixed random seed everywhere; log seed, split boundaries (by date, not random), and hyperparameters for every model run. Never report a result without the run that produced it.
- **No fabricated results:** never report a metric, chart, insight, or claim without actually running the code that produces it. If something can't be verified yet, say so explicitly instead of estimating.
- **No lookahead / no test-set peeking:** the time-based test period is used once, for final evaluation. News features must never use information published after the date being predicted. Any decision made while looking at test-period results invalidates them — say so if it happens.
- **Suspiciously good results are a red flag, not a win.** If any backtest approaches the 80% accuracy Saif originally hoped for, the default assumption is a bug (leakage, wrong shift/lag, misaligned dates) — investigate before reporting.
- **Raw data is sacred:** all transformations are code-driven and rerunnable from the raw file.
- **Environment:** single `requirements.txt`, kept up to date as dependencies change.
- **Repo structure:** keep it consistent across sessions.

## Working style
- Never run any Git command unless Saif explicitly asks for it in that turn. This includes read-only commands (status, diff, log) and commands that commit, push, or manage branches.
- **No whole-codebase dumps.** For any multi-file or multi-step piece of work, propose a short module-by-module plan first, then implement and verify one module at a time — don't write the entire thing in one pass.
- Each module should be independently reviewable and testable (e.g. run the cleaning script and inspect the output) before moving to the next.
- Notebooks are built step by step (load → profile → target → features → modeling), not generated as one giant cell.
- Explain the *why* behind each step in plain language as it is done — Saif is learning, not just collecting code.

---

## codex-setup
Review the codebase and current project structure whenever they change significantly. Offer setup suggestions only.

- Consider a read-only news-search MCP server for live India-market headlines and an archive MCP server with date-range queries for historical backfill. Check coverage, original publication timestamps, and source URLs before recommending a provider.
- Keep project-wide rules in the root `AGENTS.md`. Consider nested files such as `frontend/AGENTS.md` for component-specific conventions when Phase 5 starts.
- For local work, consider `sandbox_mode = "workspace-write"` for project outputs, `sandbox_workspace_write.network_access = false` for offline analysis, and `approval_policy = "on-request"` so Saif can approve individual commands that need external access. [Codex configuration reference](https://developers.openai.com/codex/config-reference)
