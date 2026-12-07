# Candle — Intelligence Through Light

Candle is an AI-powered computer vision candling system for **chicken egg fertility classification**, backed by a bilingual (English, Modern Standard Arabic, Egyptian Arabic) Hybrid RAG scientific assistant and verified dataset/model intelligence. Developed for the Digital Egypt Pioneers Initiative (DEPI).

## Highlights
- **Modern React + TypeScript + Vite Frontend (`frontend/`):** 7 integrated workspaces (`Overview`, `Scan Studio`, `AI Assistant`, `Scan History`, `Analytics`, `Model & Dataset`, `Settings`) with custom SVG brand identity, Obsidian Dark & Daylight themes, English/Arabic RTL support, Framer Motion transitions, and Recharts telemetry. Served directly by FastAPI from `frontend/dist`.
- **YOLOv8n Candling Detector (`weights/best.pt`):** 640×640 RGB detection with bounding-box overlay, dark-background candling gate (`CANDLE_MIN_DARK_FRAC`), OpenCV image quality diagnostics, real vs. mock mode transparency, and explicit disclosure of provisional class mapping.
- **Multilingual Hybrid RAG (`src/rag/`, `src/assistant/`):** `intfloat/multilingual-e5-small` CPU embeddings + Arabic-normalized BM25 fused via Reciprocal Rank Fusion over 1,868 chunks, combined with deterministic Python tools for exact dataset (`3,527` cleaned / `4,396` original) and model evaluation facts, grounded Gemini generation, citation validation, and safety guardrails.
- **Legacy Streamlit UI (`ui/app.py`):** CSS startup crash fixed via static [ui/assets/styles.css](ui/assets/styles.css) + [ui/styles.py](ui/styles.py) CSS variables; kept functional for embedded/Streamlit deployments.

## Quick Start (Windows)

```bat
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt -r requirements-model.txt -r requirements-dev.txt
copy .env.example .env
```

Set `GEMINI_API_KEY` in `.env` (never commit `.env`), build the frontend if modified, and start the server:

```bat
cd frontend && npm.cmd install && npm.cmd run build && cd ..
run_dev.bat
```

Or start manually:
```bat
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000
```
- **Web App (React UI):** `http://127.0.0.1:8000`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Endpoint:** `http://127.0.0.1:8000/health`
- **Optional Legacy Streamlit UI:** `.\.venv\Scripts\python.exe -m streamlit run ui/app.py`

## Tests & Evaluations

```bat
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m evaluation.evaluate_model
.\.venv\Scripts\python.exe -m evaluation.generate_contact_sheet
.\.venv\Scripts\python.exe -m evaluation.evaluate_retrieval
.\.venv\Scripts\python.exe -m evaluation.evaluate_heldout_retrieval
.\.venv\Scripts\python.exe -m evaluation.evaluate_chatbot
.\.venv\Scripts\python.exe -m evaluation.evaluate_live_gemini
.\.venv\Scripts\python.exe -m evaluation.evaluate_conversations
```

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — End-to-end backend, RAG, CV, and frontend architecture
- [docs/UI_REDESIGN_REPORT.md](docs/UI_REDESIGN_REPORT.md) — Frontend decision, design tokens, pages, and motion system
- [docs/CHATBOT_IMPLEMENTATION.md](docs/CHATBOT_IMPLEMENTATION.md) — Hybrid RAG, tools, guardrails, and evaluation details
- [docs/FINAL_VALIDATION_REPORT.md](docs/FINAL_VALIDATION_REPORT.md) — Measured test, model, Gemini, and retrieval benchmarks
- [docs/USER_GUIDE.md](docs/USER_GUIDE.md) — End-user guide for scanning, AI chat, and troubleshooting
