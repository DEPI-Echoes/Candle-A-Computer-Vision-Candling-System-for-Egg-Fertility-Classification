# Candle — System Architecture

## 1. High-Level Architecture

```text
Browser (React 18 + TypeScript + Vite SPA, served from frontend/dist or :5173)
   │  Typed REST Client (frontend/src/api/client.ts)
   ▼
FastAPI Backend (api/main.py, :8000)
   ├── GET  /health           -> Detector mode, RAG mode, chunk count, Gemini key bool, dataset readiness
   ├── POST /predict          -> Exif-safe decode -> Dark gate -> YOLOv8n -> Image Quality -> ScanContext
   ├── POST /chat             -> AssistantOrchestrator -> SessionManager -> IntentRouter -> Tools + Hybrid RAG -> Gemini
   ├── POST /api/chat/reset   -> Clears session-isolated chat & scan state
   ├── GET  /api/model-info   -> Checkpoint metadata, SHA-256, test eval metrics, limitations
   ├── GET  /api/dataset-info -> Verified dataset profile, splits, raw classes, cleaning report
   └── GET  /*                -> Serves built React SPA (frontend/dist/index.html)
```

> Legacy Streamlit UI ([ui/app.py](file:///C:/Projects/Candle/ui/app.py)) remains operational (with CSS crash fixed via [ui/assets/styles.css](file:///C:/Projects/Candle/ui/assets/styles.css)) for `CANDLE_EMBEDDED=1` Streamlit Cloud bundles.

## 2. Backend & AI Modules
- **Computer Vision (`src/pipeline/` & `src/explainability/`):**
  - `inference.py`: `EggDetector` (YOLOv8n `weights/best.pt` or deterministic mock fallback), thread-safe prediction lock, 640×640 stretch resize, bounding-box scaling and annotation.
  - `service.py`: `run_prediction()` computes OpenCV `assess_image_quality()` metrics, dark-background gate (`CANDLE_MIN_DARK_FRAC=0.10`), unique `scan_id`, `raw_class_id`, `mapping_verified=False`, and `mapping_warning`.
- **Multilingual Hybrid RAG (`src/rag/`):**
  - `embeddings.py`: lazy singleton CPU `intfloat/multilingual-e5-small` (`query: ` / `passage: ` prefixes, normalized float32).
  - `index_manager.py`: merges 7 curated markdown files (`knowledge/curated/*.md`) with 1,845 preserved research chunks (`knowledge/index.json.gz`), validates SHA-256 cache (`knowledge/indexes/e5_small_embeddings.npz`, 1.29 MB).
  - `hybrid_search.py`: English + Arabic-normalized BM25 + E5 cosine similarity fused via RRF (`k=60`), freshness filtering (`allow_freshness=False` by default), source deduplication (`max_per_source=2`).
  - `citations.py`: strips nonexistent `[n]` IDs, deduplicates repeated papers, maps sequential indices.
  - `llm.py`: Gemini REST client with thread-safe RPM limiter, 25s request timeout, 40s deadline, bounded retries, `MAX_TOKENS` retry, safe `LLMError` codes.
- **Assistant Orchestrator (`src/assistant/`):**
  - `intent_router.py`: 18-intent deterministic bilingual router + prompt-injection filter + follow-up resolver.
  - `context_manager.py`: thread-safe `SessionManager` isolating history (10 turns) and scans (10 scans) per `session_id`.
  - `prompts.py` & `guardrails.py`: separates model prediction, verified facts, research evidence, biological possibilities, and unknowns; enforces mock disclosure and blocks visual hallucinations / fabricated accuracy figures.
  - `orchestrator.py`: single orchestrator with deterministic fast-paths for exact data/eval/comparison/app-help/out-of-scope queries and language-matched offline fallbacks.
- **Deterministic Tools (`src/tools/`):**
  - `dataset_tools.py`, `model_tools.py`, `scan_tools.py`, `project_tools.py`.

## 3. API Contracts
- `POST /predict`: returns `detected`, `prediction`, `confidence`, `box_xyxy`, `image_width`, `image_height`, `inference_ms`, `mock`, `message`, `annotated_image_b64`, plus optional `scan_id`, `model_identifier`, `scan_timestamp`, `image_quality_status`, `image_quality`, `raw_class_id`, `mapping_verified`, `mapping_warning`.
- `POST /chat`: accepts `{message, history, last_scan, session_id, scan_history}` and returns `{answer, sources, rag_ready, intent, scan_id, provider_status, retrieval_mode, warnings, structured_sources, response_time_ms}`.
