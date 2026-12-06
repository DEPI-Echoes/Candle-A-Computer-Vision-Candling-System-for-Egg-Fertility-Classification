@echo off
REM Run from the repo root with your venv ACTIVATED. The new windows inherit it.
REM Uses the REAL model when weights\best.pt exists (otherwise it falls back to demo mode automatically).
REM To force fake predictions for UI work:  set CANDLE_MOCK=1   before running this file.
start "Candle API" cmd /k "python -m uvicorn api.main:app --reload --port 8000"
timeout /t 3 >nul
start "Candle UI" cmd /k "python -m streamlit run ui\app.py"
