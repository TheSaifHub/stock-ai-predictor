## Run locally

```powershell
# Terminal 1 — API
cd 'C:\Users\Saifi\Downloads\ai-stock-predictor'
.\venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2 — frontend
cd 'C:\Users\Saifi\Downloads\ai-stock-predictor\frontend'
$env:NEXT_PUBLIC_API_URL = 'http://127.0.0.1:8000'
npm.cmd ci
npm.cmd run build
npm.cmd start -- --port 3000
```

## Live forward test

Enable Actions on the default branch and grant the workflow Contents write access to the `ledger` branch. Weekday runs are scheduled for 06:00 and 07:00 IST. The workflow audits BSE exports in `data/official/bse_sensex*.csv` and uses the official session close when available. Otherwise, issuance requires two stable Yahoo readings at least two minutes apart and passes only if dated closing reports agree within tolerance. Forecast issuance closes at 09:15 IST. The workflow appends events to `ledger-v3.csv`. The dashboard reads `/api/ledger`, which combines this file with the earlier ledger segments and excludes void forecasts from evaluation.

GitHub disables public scheduled workflows after 60 days without repository activity. Its documentation does not guarantee that Actions bot commits on a separate branch reset this timer. Check **Actions → Live SENSEX ledger** monthly and use **Enable workflow** if disabled. Manual runs can resume collection within the issuance window. [GitHub schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

## Market assistant

Set `GROQ_API_KEY` and `TAVILY_API_KEY` in the API service environment. `GROQ_MODEL` optionally selects a Groq model that supports local tool calling. The browser uses only `NEXT_PUBLIC_API_URL`. Keep the API on one worker/instance for shared in-memory limits. Configure Uvicorn's `FORWARDED_ALLOW_IPS` with the trusted ingress proxy addresses for the deployment so the hourly limit uses the visitor IP. Visitors sharing an IP share a quota.
