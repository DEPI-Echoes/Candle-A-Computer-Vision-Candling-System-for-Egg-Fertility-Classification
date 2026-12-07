# Candle AI Assistant — Implementation & Verification Report

## 1. Overview & Problems Fixed

The previous Candle chatbot (`src/rag/`) relied on English-only BM25 keyword retrieval, triggered an extra LLM query-rewriting call on every non-ASCII or follow-up turn, lacked structured dataset/model tools, leaked freshness papers into fertility answers, had minimal scan context (`detected`, `prediction`, `confidence` only), lacked session isolation and follow-up/comparison memory, and had no evaluation suite.

The rebuilt AI Assistant addresses all of these gaps with a lightweight single-orchestrator architecture:

- **Multilingual Hybrid RAG:** Combines `intfloat/multilingual-e5-small` normalized CPU embeddings with bilingual (English + Arabic/Egyptian Arabic) BM25 using Reciprocal Rank Fusion (RRF), persistent versioned caching (`knowledge/indexes/`), topic/freshness filtering, and source deduplication.
- **Zero Extra Rewrite LLM Call:** Arabic and Egyptian Arabic questions retrieve directly via multilingual E5 embeddings and Arabic-normalized BM25, saving latency and Gemini quota.
- **Deterministic Dataset & Model Intelligence:** Exact counts, split statistics, class distributions, cleaning report, and model metadata are served directly from verified repository artifacts (`data/datasets_clean.zip`, `data/dataset_profile.json`, `weights/best.pt`, `src/serving_config.py`).
- **Full Scan Context & Session Memory:** Integrates `scan_id`, `mock`, `box_xyxy`, image dimensions, `inference_ms`, `model_identifier`, `scan_timestamp`, `image_quality_status`, and session-isolated `scan_history` for follow-ups and scan comparisons.
- **Grounding, Citations & Guardrails:** Validates and deduplicates `[n]` citations, strips nonexistent citation IDs, enforces mock-mode disclosures, blocks unsupported visual/biological observations inside user photos, and rejects fabricated model accuracy claims.
- **Language-Matched Offline Fallbacks:** Handles missing/invalid Gemini keys, rate limits, timeouts, unavailable models, network errors, and disabled embeddings gracefully — returning natural Arabic fallbacks to Arabic users without dumping English excerpts.

---

## 2. Architecture & Execution Flow

```text
User Question (+ session_id, history, last_scan, scan_history)
  -> SessionManager (src/assistant/context_manager.py)
  -> IntentRouter (src/assistant/intent_router.py) [18 intents + prompt-injection guard]
  -> Deterministic Tools (src/tools/{dataset,model,scan,project}_tools.py)
     + Multilingual Hybrid RAG (src/rag/{retriever,hybrid_search,index_manager,embeddings}.py)
  -> Evidence Aggregation
  -> Deterministic Fast-Path (exact dataset stats, cleaning, eval policy, scan compare, app help, out-of-scope)
     OR Single Gemini REST Call (src/rag/llm.py)
  -> Citation Validation (src/rag/citations.py) + Guardrails (src/assistant/guardrails.py)
  -> Final Answer + Structured Metadata
```

---

## 3. Repository File Structure

- `src/assistant/`
  - `schemas.py` — 18 `Intent` categories and `RouteDecision`.
  - `intent_router.py` — deterministic bilingual (English, MSA Arabic, Egyptian Arabic) router, follow-up resolver, and prompt-injection filter.
  - `context_manager.py` — thread-safe session-isolated conversation and scan history store (bounded to 10 turns / 10 scans).
  - `prompts.py` — grounded system prompt separating prediction, verified facts, research evidence, general possibilities, and unknowns.
  - `guardrails.py` — post-generation checks for mock disclosure, unsupported visual claims, and fabricated accuracy figures.
  - `orchestrator.py` — single lightweight orchestrator + bilingual deterministic/offline fallback renderers.
- `src/rag/`
  - `embeddings.py` — lazy singleton CPU `intfloat/multilingual-e5-small` client with `query: ` / `passage: ` prefixes.
  - `index_manager.py` — normalizes curated + paper chunks, hashes content, and persists `knowledge/indexes/e5_small_embeddings.npz` (1.29 MB) and `e5_small_meta.json`.
  - `hybrid_search.py` — Arabic/English tokenizer + BM25 + E5 cosine similarity + RRF + freshness exclusion + source deduplication.
  - `citations.py` — excerpt formatting, invalid citation stripping, source deduplication, sequential renumbering.
  - `llm.py` — hardened Gemini REST client with thread-safe RPM rate limiter, per-request timeout, 40s deadline, bounded retries, and classified `LLMError` codes.
  - `retriever.py` & `chatbot.py` — backward-compatible facades.
- `src/tools/`
  - `dataset_tools.py` — inspects `data/datasets_clean.zip`, builds `data/dataset_profile.json`, exposes `get_dataset_summary`, `get_dataset_split_statistics`, `get_class_distribution`, `get_dataset_sources`, `get_dataset_cleaning_report`, `get_dataset_quality_information`.
  - `model_tools.py` — `get_model_information`, `get_training_configuration`, `get_available_model_metrics`, `get_model_limitations`.
  - `scan_tools.py` — `summarize_scan`, `compare_scans`.
  - `project_tools.py` — `get_project_capabilities`.
- `src/explainability/image_quality.py` — lightweight OpenCV technical quality check (`brightness_mean`, `contrast_std`, `blur_laplacian_var`, `dark_fraction`, `overexposed_fraction`, `underexposed_fraction`, `status`, `issues`). Never treated as biological evidence.
- `knowledge/curated/` — 7 curated markdown files (`01`–`07`), `knowledge/index.json.gz` (preserved 1,845 paper chunks), `knowledge/indexes/` (cached E5 embeddings for 1,868 total chunks).
- `api/schemas.py`, `api/main.py`, `src/pipeline/service.py` — backward-compatible `/health`, `/predict`, `/chat` contracts with extended `ScanContext`, `PredictResponse`, `ChatRequest`, `ChatResponse`, and `HealthResponse`.
- `ui/app.py`, `ui/backend.py`, `ui/styles.py` — enhanced Chat tab (active scan banner, mock warning, suggested questions, clear chat button, RTL Arabic support, session scan history) in both API and embedded modes.
- `evaluation/` — `questions.json` (55 questions), `evaluate_retrieval.py`, `evaluate_chatbot.py`.
- `tests/` — `test_api.py`, `test_api_v2.py`, `test_rag.py`, `test_hybrid_rag.py`, `test_dataset_model_tools.py`, `test_assistant.py`, `test_live.py`.

---

## 4. Verified Model & Class-Mapping Findings

Inspected `weights/best.pt` (6,507,370 bytes) directly using Ultralytics (`8.4.228`):
- **Task / Architecture:** `detect` (`yolov8n.pt`, 2 classes, `imgsz=640` stretched RGB).
- **Checkpoint Metadata:** `date=2026-12-05T03:30:06.824340+02:00`, Ultralytics `8.4.227`, `train_args={'model': 'yolov8n.pt', 'data': 'F:\\DEPI_GP\\...\\data\\datasets_clean\\data.yaml', 'epochs': 50, 'imgsz': 640, 'batch': 8, 'seed': 42, 'optimizer': 'AdamW'}`.
- **Class Mapping Discrepancy:**
  - `weights/best.pt` embedded names and `datasets_clean/data.yaml` / `src/config.py` list `{0: 'Fertile', 1: 'Infertile'}`.
  - `src/serving_config.py` uses `CLASS_NAMES = ('Infertile', 'Fertile')` (`0=Infertile`, `1=Fertile`).
  - Representative inference on 8 test images read in-memory from `data/datasets_clean.zip` (4 class-0 and 4 class-1) confirmed `id=0` crops have brighter yellow/orange glow (`crop_mean_BGR` G=98.9–150.5, R=186.6–219.0) and `id=1` crops are darker/redder (`G=29.1–87.5`), consistent with `serving_config.py`. However, this mapping has **not** been independently validated by a poultry expert against the original labeling protocol; the assistant explicitly discloses this caveat.
- **Metrics Policy:** Independent, leakage-free test precision, recall, F1, mAP, and confusion matrix metrics are **unavailable** in the repository.

---

## 5. Verified Dataset Statistics (`data/dataset_profile.json`)

| Version | Total Images | Train | Valid / Val | Test | Notes |
|---|---:|---:|---:|---:|---|
| **Cleaned Archive** (`data/datasets_clean.zip`, verified) | **3,527** | 3,149 | 189 | 189 | 1 box/image, 0 empty, 0 multi-box, 1,255 groups (`hamming=3`, `seed=42`) |
| **Original Documented** (`docs/01_PROJECT_OVERVIEW.md`) | **4,396** | 3,077 | 879 | 440 | Roboflow `egg-candling` v1 (CC BY 4.0); split leakage across base filenames & 16 conflicting groups |

Raw class counts in `data/datasets_clean.zip`:
- `class 0`: 1,828 total (1,616 train / 106 val / 106 test)
- `class 1`: 1,699 total (1,533 train / 83 val / 83 test)
- Interpreted per `data.yaml`: Fertile 1,828 / Infertile 1,699; interpreted per `serving_config.py`: Infertile 1,828 / Fertile 1,699.

---

## 6. Windows Setup & Commands

### Virtual Environment Setup (Windows)
> Note: On systems with Windows Application Control / WDAC, `transformers>=5.0` pulls `kernels` whose `_rust.pyd` may be blocked, and `streamlit-webrtc`'s `pylibsrtp._binding` may be blocked. Pinning `transformers>=4.44,<5` and `sentence-transformers>=3.0,<4` avoids the `kernels` block completely while keeping Hybrid RAG working on CPU.

```bat
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt -r requirements-model.txt -r requirements-dev.txt
copy .env.example .env
```

### Run the Application
```bat
run_dev.bat
```
Or manually:
```bat
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```
Embedded single-process mode:
```bat
set CANDLE_EMBEDDED=1
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```

### Rebuild Embedding Cache & Dataset Profile
```bat
.\.venv\Scripts\python.exe -m src.rag.index_manager --rebuild
.\.venv\Scripts\python.exe -m src.tools.dataset_tools
```

### Verify Gemini Connectivity
```bat
.\.venv\Scripts\python.exe -m src.rag.check_gemini
```
Verified working models on configured key: `gemini-3.5-flash-lite` (HTTP 200), `gemini-3.5-flash` (HTTP 200). (`gemini-3.8-flash` timed out in baseline check and was replaced in `FALLBACK_MODELS` with `gemini-2.5-flash-lite` and `gemini-2.5-flash`).

---

## 7. Measured Test & Evaluation Results

### Automated Tests (`pytest`)
- **Complete Suite (`.\.venv\Scripts\python.exe -m pytest -v`):** **33 passed, 0 failed, 0 skipped** in `24.86s` (`test_api.py`, `test_api_insights.py`, `test_api_v2.py`, `test_assistant.py`, `test_dataset_model_tools.py`, `test_hybrid_rag.py`, `test_live.py`, `test_rag.py`, `test_ui_styles.py`).
- **Dependency Check (`pip check`):** `No broken requirements found.`

### Retrieval Evaluation
- **In-domain (`evaluation/evaluate_retrieval.py`, 35 questions):** `BM25_Baseline` Hit@5 = `82.86%` (MRR `0.7429`) → **`Hybrid_RAG` Hit@5 = `100.00%` (MRR `0.8810`)**, freshness leaks = `0`, warm mean latency = `20.58 ms`.
- **Held-out paraphrased (`evaluation/evaluate_heldout_retrieval.py`, 16 questions):** `Original_English_BM25` Hit@5 = `50.00%` (`11.11%` AR) → `Current_Bilingual_BM25` Hit@5 = `62.50%` (`33.33%` AR) → **`Hybrid_RAG` Hit@5 = `93.75%` (`88.89%` AR, `100.00%` EN)**, freshness leaks = `0`, mean latency = `26.53 ms`.

### Chatbot, Live Gemini & Multi-Turn Evaluations
- **55-Question Deterministic Evaluation (`evaluation/evaluate_chatbot.py`):** Intent accuracy `100.0%` (55/55), dataset numerical accuracy `100.0%` (8/8), invalid citations `0`, mock-as-real `0`, unsupported accuracy claims `0`, unsupported visual observations `0`, cold init `229.3 ms`, mean response `222.49 ms`.
- **25-Question Live Gemini Evaluation (`evaluation/results/live_gemini_eval.json`):** `19` Gemini `ok` + `6` deterministic `ok`, `0` fallbacks/errors, `0` invalid citations, mean latency `3,402.6 ms`.
- **Multi-Turn Real Conversations (`evaluation/results/conversations_eval.json`):** Conversations A (Egyptian Arabic), B (English), C (Multiple Scans), and D (Topic Switching) all routed with 100% expected intents (`['current_scan', 'current_scan', 'embryo_development', 'current_scan', 'recommendations']`, etc.); 3 transient Gemini timeout/model_unavailable bursts were caught cleanly by fallbacks.

---

## 8. Remaining Limitations & Future Improvements

- **Manual Scientific & Arabic Review:** Automated metrics verify retrieval, routing, citations, and guardrails, but full manual grading by a poultry specialist and native Arabic reviewer has not yet been performed on all 55 live Gemini answers.
- **Class Mapping Audit:** `src/serving_config.py` (`0=Infertile, 1=Fertile`) vs `data.yaml` (`0=Fertile, 1=Infertile`) still awaits independent poultry-expert confirmation against the original Roboflow labeling guide.
- **Live WebRTC Streaming on Locked-Down Windows:** `pylibsrtp` inside `streamlit-webrtc` is blocked by Windows Application Control on this machine; Snapshot and Static Image modes work normally.
- **Paper Metadata:** Research chunks from `knowledge/index.json.gz` carry PDF-derived titles without authors, publication years, or DOIs (left `null` rather than fabricated).
