@echo off
setlocal EnableExtensions
REM Candle local startup script (Windows)
REM Serves FastAPI + built React UI (frontend/dist) at http://127.0.0.1:8000
REM Uses real YOLO weights when weights\best.pt exists (set CANDLE_MOCK=1 for demo mode).

set "PY_CMD=python"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"
if exist ".venv-candle\Scripts\python.exe" set "PY_CMD=.venv-candle\Scripts\python.exe"

if not exist ".env" (
    echo [WARN] .env file not found. Copy .env.example to .env and add GEMINI_API_KEY for live Gemini answers.
)

if not exist "frontend\dist\index.html" (
    echo Building the React UI for the first time, this needs Node.js ...
    pushd frontend
    call npm.cmd install
    call npm.cmd run build
    popd
)
if not exist "frontend\dist\index.html" (
    echo [ERROR] The UI build failed. Read the messages above.
    pause
    exit /b 1
)

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if %ERRORLEVEL%==0 (
    echo [ERROR] Port 8000 is already in use. Stop the existing process or run:
    echo         %PY_CMD% -m uvicorn api.main:app --port 8008
    pause
    exit /b 1
)

echo Starting Candle (FastAPI + React UI) using %PY_CMD% ...
echo   App UI   : http://127.0.0.1:8000
echo   API Docs : http://127.0.0.1:8000/docs
echo   Health   : http://127.0.0.1:8000/health
echo.
start "Candle Server (:8000)" cmd /k "%PY_CMD% -m uvicorn api.main:app --port 8000"
echo Waiting for the models to load. If the page does not open, reload it.
timeout /t 20 >nul
start "" http://127.0.0.1:8000
