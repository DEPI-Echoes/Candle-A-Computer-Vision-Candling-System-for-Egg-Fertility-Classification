# 04 – Setup, run, test, troubleshoot (Windows)

## 1. One-time setup
```
git clone https://github.com/DEPI-Echoes/Candle-A-Computer-Vision-Candling-System-for-Egg-Fertility-Classification
cd Candle-A-Computer-Vision-Candling-System-for-Egg-Fertility-Classification
py -3.12 -m venv .venv-candle
.venv-candle\Scripts\activate
pip install -r requirements-app.txt          # web app (FastAPI, Streamlit, live camera libs, OpenCV...)
pip install -r requirements-model.txt        # ultralytics + PyTorch (needed for the real model)
pip install -r requirements-dev.txt          # pytest, httpx (tests)
```
- Python **3.12** is the tested version (3.14 had library-availability risk).
- Copy `.env.example` to `.env` and fill `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, `CANDLE_CONF`). `.env` is git-ignored – check with `git status`.
- Put the trained weights at `weights/best.pt` (ask the model track; the file is ~6.5 MB).
- `requirements-app.txt` is deliberately **not** `requirements.txt` (that file belongs to the training side).

## 2. Run
Always from the repo root with the venv active.
```
run_dev.bat            # opens two windows: API (:8000) and UI (:8501) - uses the real model if weights\best.pt exists
```
Manual: `python -m uvicorn api.main:app --reload --port 8000` and `python -m streamlit run ui\app.py`.
Single process (no API): `set CANDLE_EMBEDDED=1` then `python -m streamlit run ui\app.py`.
Force fake predictions (UI work): `set CANDLE_MOCK=1` before starting.
Interactive API docs: http://localhost:8000/docs. The first page load can take 10+ s (model + knowledge base load).
Sidebar must say **"API online – model loaded."** (green). "DEMO mode" = mock predictions.

## 3. Tests
```
python -m pytest                 # 10 tests, ~15 s, no key, no camera needed (real-weights test auto-skips without weights)
python -m pytest tests/test_rag.py
```
Optional browser test of the live camera with a fake webcam (needs `pip install playwright` + `playwright install chromium`):
`python tests/e2e_live_browser.py --image path\to\candled_egg.jpg` (start the app first; see the script header).
Real camera tests must be done by a human: open http://localhost:8501, choose "Live Camera", press START, allow the camera.

## 4. Troubleshooting
| Symptom | Likely cause / fix |
|---|---|
| Sidebar says DEMO mode | `weights\best.pt` missing, or `CANDLE_MOCK=1` set in the shell/.env. (Older `run_dev.bat` set it; use the current one.) |
| "API offline" | The API window crashed; read its error; make sure port 8000 is free |
| Chat answers "AI writer offline" | No/invalid `GEMINI_API_KEY`, quota used up, or all models failed: run `python -m src.rag.check_gemini` |
| Chat answers cut off | Fixed (token budget); if it returns, see 03 §4.5 |
| Live video never starts / "Looking for an egg…" forever | Camera permission blocked (browser address-bar icon); another app uses the camera; on a hosted site: network needs a TURN server (05) |
| Live shows "Too bright" | Brightness check: dim the room; or lower `CANDLE_MIN_DARK_FRAC` (0 disables) |
| `No module named src...` | Run commands from the repo root |
| Port already in use | Close old windows or change the port |
| Config change ignored | Env vars are read at import; restart both processes |
| pip install fails | Use Python 3.12; upgrade pip; read the first error line |
| Windows says `.venv` not found | The venv is named `.venv-candle` |
