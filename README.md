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

Create the `ledger` branch once and enable Actions on the default branch. The workflow needs Contents write access to `ledger`. It creates `ledger.csv` on its first eligible run. Until the file exists the panel shows “Ledger unavailable.” Subsequent runs append only to that file. The job runs weekdays at 13:00 UTC (18:30 IST). Check the Actions log for stale feeds or skipped runs. Predictions missed before the next 09:15 IST cutoff stay missing.

GitHub disables public scheduled workflows after 60 days without repository activity. Its documentation does not guarantee that Actions bot commits on a separate branch reset this timer. Check **Actions → Live SENSEX ledger** monthly and use **Enable workflow** if disabled. Manual runs can resume collection within the issuance window. [GitHub schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
