#!/usr/bin/env bash
# Starts BOTH services in one container (what Render runs):
#   1. FastAPI backend on 127.0.0.1:8000  (private - only Streamlit talks to it)
#   2. Streamlit frontend on $PORT        (the public site)
set -e

export API_URL="${API_URL:-http://127.0.0.1:8000}"

uvicorn main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Wait (up to 60s) until the API answers /health, so the first page load already sees it online.
python - <<'PY'
import time, urllib.request
for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
        print("API is up"); break
    except Exception:
        time.sleep(1)
else:
    print("WARNING: API did not become ready in 60s; Streamlit will use the direct engine")
PY

# If Streamlit exits, stop the API too.
trap 'kill $API_PID 2>/dev/null' EXIT

streamlit run main_app.py \
  --server.port "${PORT:-8501}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
