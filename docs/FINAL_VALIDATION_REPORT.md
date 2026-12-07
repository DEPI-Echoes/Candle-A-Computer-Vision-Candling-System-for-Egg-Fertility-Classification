# Candle — Final Validation Report

## 1. Automated Test Suite (`pytest`)
Executed via `.\.venv\Scripts\python.exe -m pytest -v`:
- **Result:** **33 passed, 0 failed, 0 skipped** in `24.86s`.
- Suites covered:
  - `tests/test_api.py` (1): legacy `/health`, `/predict`, `/chat` mock-mode contract.
  - `tests/test_api_insights.py` (1): `/api/model-info`, `/api/dataset-info`, `/api/chat/reset`, `mapping_verified=False`, `raw_class_id`.
  - `tests/test_api_v2.py` (1): extended `ScanContext`, `image_quality_status`, validation errors.
  - `tests/test_assistant.py` (9): 18-intent routing, exact offline dataset stats, no invented metrics, citation stripping/deduplication, guardrails (mock disclosure, visual hallucination, accuracy claims), low confidence, all Gemini error modes, previous scan comparison & session isolation, prompt injection.
  - `tests/test_dataset_model_tools.py` (4): verified zip count recalculation (`3,527`), tool outputs, missing weights graceful handling, model metrics policy.
  - `tests/test_hybrid_rag.py` (5): Arabic/English tokenization, freshness exclusion/inclusion, source deduplication, missing embeddings fallback, bilingual retrieval.
  - `tests/test_live.py` (4): class mapping, live WebRTC processor mock & bright rejection, ICE config, real weights guard. *(Note: in an earlier run before dependency stabilization, `test_live_stable_result_and_bright_rejection` failed due to Windows Application Control blocking `pylibsrtp._binding`; in the final 33-test run it passed. `test_live_with_real_weights` globs `/tmp/b/test/images/*.jpg` which is empty on Windows.)*
  - `tests/test_rag.py` (6): retrieval, offline fallback, fake LLM, Gemini model fallback, truncation retry, latest-message language enforcement.
  - `tests/test_ui_styles.py` (2): light/dark CSS generation + Streamlit `AppTest` smoke & rerun test.
- Dependency integrity check (`.\.venv\Scripts\python.exe -m pip check`): **No broken requirements found.**

## 2. YOLO Model Verification & Evaluation (`evaluation/results/model/eval_report.json`)
- **Checkpoint:** `weights/best.pt` (`6,507,370` bytes)
- **SHA-256:** `47f008f0d68a3a79f75ba9d032c2af2e327fe6dee6f02c519e6bb085453a1fed`
- **Metadata:** `YOLOv8n`, task=`detect`, `imgsz=640`, `epochs=50`, `batch=8`, `seed=42`, `optimizer=AdamW`, `date=2026-12-05T03:30:06.824340+02:00`, Ultralytics `8.4.227` (evaluated under `8.4.228`, CPU `torch 2.15.0+cpu`).
- **Dataset Evaluated:** `data/datasets_clean.zip` `test` split (**189 images**, `0` exact base-stem overlap with `train` or `val`).
- **Measured Raw-Class-ID Metrics (`conf=0.25`, `iou=0.50`, `imgsz=640`):**
  - **Precision:** `0.9828` | **Recall:** `0.9771` | **F1:** `0.9800`
  - **mAP50:** `0.9695` | **mAP50-95:** `0.9295`
  - **Top-1 Raw-ID Agreement:** `97.35%` (`184 / 189`, `0` detection failures)
  - **Confusion Matrix (raw IDs):** `GT 0 -> {0: 102, 1: 4, missed: 0}` | `GT 1 -> {0: 1, 1: 82, missed: 0}`
  - **Confidence Distribution:** min `0.7896`, median `0.9448`, mean `0.9437`, max `0.9886`, below `0.60`: `0`
  - **CPU Inference Latency:** mean `40.87 ms`, median `39.09 ms`, p95 `53.16 ms`
- **Class-Mapping Evidence (`evaluation/results/model/class_mapping_contact_sheet.png`):**
  - Visual inspection of 12 test images confirms `gt_id=0` tiles show uniform bright yellow/orange glowing eggs (`serving_config` = `Infertile`), while `gt_id=1` tiles show dark embryo masses / blood vessels (`serving_config` = `Fertile`), conflicting with `data.yaml` / checkpoint names (`0=Fertile, 1=Infertile`). Independent poultry-expert verification remains pending; all UI and chatbot outputs preserve this disclosure.

## 3. Retrieval Benchmarks
### In-Domain Set (`evaluation/evaluate_retrieval.py`, 35 questions)
| System | Hit@1 | Hit@3 | Hit@5 | MRR | Freshness Leaks | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| `BM25_Baseline` (bilingual tokenizer) | 65.71% | 82.86% | 82.86% | 0.7429 | 0 | 2.71 ms |
| **`Hybrid_RAG (hybrid)`** | **77.14%** | **100.00%** | **100.00%** | **0.8810** | **0** | **20.58 ms** |

### Held-Out Paraphrased Set (`evaluation/evaluate_heldout_retrieval.py`, 16 questions)
| System | Hit@1 | Hit@3 | Hit@5 | MRR | Freshness Leaks | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| `Original_English_BM25` (overall) | 43.75% | 50.00% | 50.00% | 0.4688 | 0 | 2.08 ms |
| `Current_Bilingual_BM25` (overall) | 50.00% | 62.50% | 62.50% | 0.5521 | 0 | 4.07 ms |
| **`Hybrid_RAG (hybrid)` (overall)** | **31.25%** | **81.25%** | **93.75%** | **0.5594** | **0** | **26.53 ms** |
| `Original_English_BM25_AR` (9 AR) | 0.00% | 11.11% | 11.11% | 0.0556 | 0 | 0.23 ms |
| **`Hybrid_RAG_AR` (9 AR)** | **0.00%** | **66.67%** | **88.89%** | **0.3463** | **0** | **24.47 ms** |
| **`Hybrid_RAG_EN` (7 EN)** | **71.43%** | **100.00%** | **100.00%** | **0.8333** | **0** | **23.01 ms** |

## 4. Chatbot, Live Gemini & Multi-Turn Evaluations
- **55-Question Deterministic Evaluation (`evaluation/evaluate_chatbot.py`):** Intent accuracy `100.0%` (55/55), dataset numerical accuracy `100.0%` (8/8), invalid citations `0`, mock-as-real `0`, unsupported accuracy claims `0`, unsupported visual claims `0`, cold init `229.3 ms`, mean response `222.49 ms`.
- **25-Question Live Gemini Evaluation (`evaluation/results/live_gemini_eval.json`):** `19` Gemini `ok` + `6` deterministic `ok`, `0` fallbacks/errors, `0` invalid citations, mean latency `3,402.6 ms`. *(Automated checks only; formal human poultry-specialist & native-Arabic review not yet performed.)*
- **Multi-Turn Real Conversations (`evaluation/results/conversations_eval.json`):**
  - Conversation A (Egyptian Arabic, 5 turns): intents `['current_scan', 'current_scan', 'embryo_development', 'current_scan', 'recommendations']`; 4 Gemini `ok`, 1 transient `model_unavailable` handled cleanly via Arabic fallback.
  - Conversation B (English, 5 turns): intents `['current_scan', 'infertility_causes', 'current_scan', 'current_scan', 'recommendations']`; 5/5 Gemini `ok`.
  - Conversation C (Multiple Scans, 3 turns): intents `['current_scan', 'current_scan', 'previous_scan']`; 1 Gemini `ok`, 1 deterministic comparison, 1 transient `timeout` handled via fallback.
  - Conversation D (Topic Switching, 4 turns): intents `['current_scan', 'dataset_stats', 'model_training', 'current_scan']`; 2 Gemini `ok`, 1 deterministic, 1 transient `timeout` handled via fallback.

## 5. Live End-to-End Server & Browser Verification
- **Live HTTP Verification (`uvicorn api.main:app --port 8008` + built `frontend/dist`):**
  - `GET /` (React SPA): HTTP `200`
  - `GET /health`: HTTP `200`, `mode: "model"`, `model_loaded: true`, `knowledge_chunks: 1868`, `retrieval_mode: "hybrid"`, `gemini_key: true`, `dataset_profile_ready: true`
  - `GET /api/model-info`: HTTP `200` (`mAP50: 0.9695`)
  - `GET /api/dataset-info`: HTTP `200` (`cleaned total_images: 3527`)
  - `POST /predict` (`sample_egg_0.jpg`): HTTP `200`, `Infertile`, `raw_class_id: 0`, `conf: 0.9444`, `roundtrip: 102.7 ms`
  - `POST /predict` (`sample_egg_1.jpg`): HTTP `200`, `Fertile`, `raw_class_id: 1`, `conf: 0.9692`, `roundtrip: 54.8 ms`
  - `POST /chat` (Arabic scan explanation): HTTP `200`, `intent: current_scan`, `provider_status: ok`, `3,181.6 ms`
  - `POST /api/chat/reset`: HTTP `200`
- **Real Chrome Browser Testing:** Blocked on this host because `chrome_devtools` MCP could not locate `C:\Users\omari\AppData\Local\Google\Chrome\User Data\DevToolsActivePort (ENOENT)`. No fabricated screenshots were saved.
