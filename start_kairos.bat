@echo off
setlocal
python ml\04_benchmark_baselines.py
start /b uvicorn backend.main:app --host 127.0.0.1 --port 8000
timeout /t 2 /nobreak >nul
curl -sf http://127.0.0.1:8000/api/v1/health
echo.
