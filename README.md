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
