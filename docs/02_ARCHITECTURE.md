# 02 – Architecture

## 1. Big picture
```
Browser ──(camera/upload)──► Streamlit UI (ui/app.py, port 8501)
                                 │
              ┌──────────────────┴──────────────────────────┐
   API mode (local dev, Docker)                 Embedded mode (CANDLE_EMBEDDED=1, free hosting)
   HTTP ► FastAPI (api/main.py, :8000)          direct Python calls (no HTTP)
          /predict /chat /health                      │
              └──────────────────┬──────────────────────┘
                                 ▼
   src/pipeline/service.py  ► brightness check ► src/pipeline/inference.py (YOLO weights/best.pt)
   src/rag/chatbot.py       ► retriever (BM25 over knowledge/index.json.gz) ► Gemini (REST)

Live camera (🎥 mode): Browser ═WebRTC═► ui/live.py LiveProcessor (always runs the model INSIDE the Streamlit process)
```
`ui/backend.py` hides which mode is active: it exposes `health()`, `predict(bytes, name)`, `chat(msg, history, last_scan)`,
`get_detector()` and both modes return identical dictionaries.

## 2. File map
```
api/main.py              FastAPI app: /health, /predict, /chat (thin; logic lives in src/)
api/schemas.py           Pydantic request/response models  (the API contract)
ui/app.py                Streamlit page: sidebar (theme toggle, input mode, status), tabs Scanner / Assistant / About
ui/backend.py            API-mode vs embedded-mode switch; loads .env / Streamlit secrets at import time
ui/live.py               WebRTC live classification (background inference thread + vote smoothing)
ui/styles.py             Light/dark CSS injected into Streamlit
src/serving_config.py    All web-app settings (env-overridable); imports CLASS_NAMES from src/config.py and guards its order
src/pipeline/inference.py  EggDetector (real YOLO or mock), drawing, image decode/encode
src/pipeline/service.py  run_prediction(): bytes -> result dict; brightness check; shared by API and embedded mode
src/rag/build_index.py   PDFs + curated notes -> knowledge/index.json.gz
src/rag/retriever.py     BM25 search with topic weights
src/rag/llm.py           Gemini REST client with model fallback + retry
src/rag/chatbot.py       Orchestration: query rewrite, retrieval, prompt, fallback, rate limit, citations
src/rag/check_gemini.py  Diagnostic: which Gemini models work for your key
knowledge/curated/*.md   Hand-written notes (3 files -> 12 chunks)
knowledge/index.json.gz  Built index (1,857 chunks) – ships with the app
deploy/build_space.py    Builds a clean deployment folder (Streamlit Cloud or Hugging Face Docker)
Dockerfile, start.sh     Docker image for Hugging Face Spaces (API + UI in one container)
tests/                   test_api.py, test_rag.py, test_live.py, e2e_live_browser.py (manual browser test)
weights/best.pt          YOLO weights (not part of the RAG track)
src/config.py            Shared paths + constants (dataset/runs/weights dirs, CLASS_NAMES, training settings) - used by BOTH sides
src/data/, src/models/, src/evaluation/, src/tracking/   training/evaluation side (other tracks)
```

## 3. API contract (do not break without updating ui/backend.py and tests)
### `GET /health` → `{status, mode: "mock"|"model", model_loaded, knowledge_chunks, gemini_key}`
### `POST /predict` (multipart field `file`: jpg/png, ≤10 MB) →
```json
{ "detected": true, "prediction": "Fertile", "confidence": 0.94, "box_xyxy": [x1,y1,x2,y2],
  "image_width": 640, "image_height": 480, "inference_ms": 85.2, "mock": false,
  "message": "Fertile (94% confidence)", "annotated_image_b64": "<jpeg base64>" }
```
`detected=false` (prediction/confidence null) when no egg was found **or** the image failed the brightness check
(then `message` explains). Errors: 400 unreadable image/empty, 413 too large.
### `POST /chat` body `{message (1-2000 chars), history: [{role, content}], last_scan: {detected, prediction, confidence}|null}` →
`{answer: str, sources: [str], rag_ready: bool}`. `rag_ready=false` means the fallback (best passage, no LLM) was used.

## 4. Request flows
**Static/snapshot:** UI → `backend.predict` → `service.run_prediction`: decode (EXIF-rotated) → brightness check
(`looks_like_candling`) → `EggDetector.predict` (stretch to 640x640, YOLO, take highest-confidence box, map box back to the original
size, class id → `CLASS_NAMES`) → annotate → JSON. The UI caches results per image hash and stores a small `last_scan`
(`detected, prediction, confidence`) in `st.session_state` for the chatbot.

**Live:** `webrtc_streamer` streams frames to `LiveProcessor.recv` (fast: draws the latest result). A background thread runs the model on
the newest frame at ≤ 8 fps; the shown label only appears when ≥ 3 of the last 5 results agree. `live_panel` (a Streamlit
fragment, refreshes every 0.5 s) reads `processor.snapshot()`, shows badge/confidence, and updates `last_scan`.

**Chat:** `Chatbot.answer`: (optional) LLM rewrites the question to short English keywords → BM25 top-5 passages → prompt = rules +
scan line + numbered excerpts + recent chat → Gemini → citations renumbered → `{answer, sources}`. Any LLM failure → fallback
passage. Details in 03_RAG_GUIDE.md.

## 5. Configuration (environment variables or `.env`; Streamlit Cloud: app Secrets)
| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | Gemini key. Without it the chatbot uses fallback mode |
| `GEMINI_MODEL` | tries `gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.8-flash` | Preferred model; others are fallbacks |
| `CANDLE_MODEL_PATH` | `weights/best.pt` | YOLO weights |
| `CANDLE_MOCK` | 0 | 1 = fake predictions. Mock is also automatic when the weights file is missing |
| `CANDLE_CONF` | 0.25 | Minimum detection confidence |
| `CANDLE_MIN_DARK_FRAC` | 0.10 | Reject images with a smaller share of dark pixels (gray<40); 0 = disable |
| `CANDLE_CHAT_RPM` | 20 | Max Gemini-backed answers per minute for the whole app (quota protection) |
| `CANDLE_API_URL` | http://127.0.0.1:8000 | Where the UI finds FastAPI (API mode) |
| `CANDLE_EMBEDDED` | 0 | 1 = run model+chatbot inside Streamlit |
| `CANDLE_ICE_SERVERS_JSON` | Google STUN | JSON list of WebRTC ICE servers (add a TURN server for strict networks) |
| `CANDLE_WEIGHTS_DIR` / `CANDLE_DATASET_DIR` / `CANDLE_RUNS_DIR` | `<repo>/weights`, `<repo>/data/datasets_clean`, `<repo>/runs` | From `src/config.py` (`python -m src.config` prints the resolved paths) |
Settings are read **once at import time**; restart the process after changing them.

## 6. Design constraints worth knowing
- **Mock mode** exists so UI work never waits for weights. The sidebar says "DEMO mode" and every result carries a placeholder
  warning. If you see that while you expect the real model, the weights were not found or `CANDLE_MOCK=1` is set.
- **One prediction at a time** per process: `EggDetector` holds a lock (live thread and snapshot may overlap).
- **Brightness check** is a heuristic; a dim photo of a non-egg object can still pass.
- **Public site = public quota:** anyone can chat; the global rate limit protects the free Gemini quota.
