# Candle AI — Conversational Intelligence, Response Quality & Chat UX Report

## 1. Executive Summary

This upgrade transformed the Candle AI Assistant from a rigid technical reporting interface into a natural, concise, scientifically grounded, bilingual conversational specialist (Egyptian Arabic, Modern Standard Arabic, and English) while preserving the existing React + FastAPI + YOLOv8n + Hybrid RAG architecture and all clinical/inference uncertainty safeguards (`MAPPING_VERIFIED = False`, `CANDLE_CONF = 0.25`, `ACCEPTANCE_CONF_THRESHOLD = 0.80`).

---

## 2. Observed Problems & Root Causes Addressed

| Observed Issue | Root Cause in Codebase | Fix Implemented |
|---|---|---|
| Unsupported YOLO feature-attribution claims (e.g., claiming YOLO classified an egg "because it appeared transparent") | `knowledge/curated/03_about_candle_system.md` stated YOLO was reacting to embryo shadows / evenly glowing appearance; no attribution guardrail existed | Rewrote `03_about_candle_system.md` `# Explaining a result`, rebuilt `knowledge/indexes/e5_small_embeddings.npz` (1,868 chunks), updated `SYSTEM_PROMPT`, and added `_UNSUPPORTED_ATTRIBUTION_RE` in `src/assistant/guardrails.py` |
| Repetitive full scan reports & repeated class-mapping discrepancy on every turn | Fixed 6-part `(a)–(f)` prompt template; `SessionState` did not track what had already been explained per `scan_id` | Added per-scan `explained_topics_by_scan` memory in `SessionManager` + anti-repetition instructions in `SYSTEM_PROMPT` |
| Exposure of raw internal snake_case tokens (`decision_status`, `unverified_mapping`, `unsupported_table_egg`, `serving_config.py`) | Raw `facts` JSON passed verbatim to Gemini; React `ScanStudioPage.tsx` rendered raw `warning_reasons` codes | Created `src/assistant/presentation.py` (`translate_decision_status`, `translate_warning_reason`, `build_user_facing_scan_facts`) + guardrails `_sanitize_internal_identifiers` + frontend `translateWarningCode` |
| Overly formal MSA / long replies to simple questions (`"طب أنت متأكد؟"`) | No dialect classification or response-length control | Added `detect_dialect` (`egyptian_ar` / `msa_ar` / `en`) and `response_style` (`short_confirmation`, `concise_factual`, `scan_explanation`, `scientific_explanation`, `technical_detail`) in `src/assistant/intent_router.py` |
| Inconsistent per-frame & mean percentage formatting | Independent rounding/formatting in prompts & UI | Centralized `format_pct` (backend) and `formatPctClean` (frontend) on `round(value * 100, 1)` |
| User-stated context ("البيضة دي من التلاجة") not tracked safely | No conversational metadata extractor; risk of mutating historical scan records | Added `extract_conversational_egg_facts` (without inferring `not_incubated` from `refrigerated`) + `conversational_egg_notes_by_scan` isolated from immutable `active_scan` / `scan_history` |
| Active scan leaking into unrelated scientific questions | `needs_scan` attached scan context broadly to embryo/infertility intents | Scoped `needs_scan` strictly to scan-focused intents, explicit scan references, user egg facts, or active scan follow-ups |
| Comma-separated citations like `[1, 3]` or `[2، 3]` failing validation | `validate_and_renumber_citations` matched only standalone `[n]` brackets | Added `_expand_multi_citations` in `src/rag/citations.py` |
| Basic single-line chat composer, missing Regenerate / follow-up chips / request abort | `<input>` element and flat message footer in `AssistantPage.tsx` | Added auto-growing `<textarea>` (`Enter` sends, `Shift+Enter` newline), smart auto-scroll, `Regenerate`, collapsible Technical Details, deterministic `follow_up_suggestions` chips, and `AbortController` + epoch guard on reset |

---

## 3. Files Modified & Created

### Knowledge Base & Embeddings
- `knowledge/curated/03_about_candle_system.md` (updated `# Explaining a result`; rebuilt `knowledge/indexes/e5_small_embeddings.npz`, 1,868 chunks, 1.29 MB)

### Backend Assistant & API
- `src/assistant/presentation.py` *(new)* — canonical percentage formatting, decision/warning translations (EN / Egyptian AR / MSA AR), clean prompt fact builder, technical details builder, deterministic follow-up generator
- `src/assistant/schemas.py` — added `dialect`, `response_style`, `wants_technical_details`, `user_provided_egg_fact`
- `src/assistant/intent_router.py` — Egyptian vs MSA dialect detection, short confirmation & technical-detail classification, conversational egg fact routing, scan-leakage prevention, per-frame confidence patterns
- `src/assistant/context_manager.py` — added `extract_conversational_egg_facts`, `explained_topics_by_scan`, `conversational_egg_notes_by_scan`, `current_topic`, `user_dialect`
- `src/assistant/prompts.py` — natural specialist prompt, adaptive style guidance, anti-attribution & anti-repetition rules
- `src/assistant/guardrails.py` — unsupported YOLO visual attribution detector & non-technical internal-identifier sanitizer
- `src/assistant/orchestrator.py` — integrated conversational memory, user-facing scan facts, explained-topic tracking, `follow_up_suggestions`, `technical_details`, and translated fallback warnings
- `src/rag/citations.py` — normalized comma-separated citations (`[1, 3]`, `[1، 3]`) prior to validation
- `api/schemas.py` — added optional `follow_up_suggestions` and `technical_details` to `ChatResponse`

### Frontend (React + TypeScript)
- `frontend/src/types/candle.ts`, `frontend/src/api/client.ts`, `frontend/src/utils/decisionUi.ts`, `frontend/src/i18n/translations.ts`, `frontend/src/context/AppContext.tsx`, `frontend/src/pages/AssistantPage.tsx`, `frontend/src/pages/ScanStudioPage.tsx`
- Rebuilt production bundle (`frontend/dist`) cleanly via `npm.cmd run build`

### Tests & Evaluation
- `tests/test_conversational_quality.py` *(new)*
- `evaluation/evaluate_conversational_quality.py` *(new)* -> `evaluation/results/conversational_quality_eval.json`

---

## 4. Verification & Observed Results

### 4.1 Automated Regression Tests (`pytest`)
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** All tests executed cleanly (**49 passed** across existing and new regression suites covering numerical consistency, conversational metadata isolation, guardrail attribution/identifier sanitization, dialect & short confirmation routing, scan leakage prevention, anti-repetition tracking, warning translations, and `/chat` API schema compatibility).

### 4.2 Frontend Production Build
- **Command:** `cd frontend; npm.cmd run build` (`tsc -b && vite build`)
- **Result:** Passed with zero TypeScript or Vite errors (`4.09s`).

### 4.3 Live Gemini Multi-Turn Evaluation
- **Command:** `.\.venv\Scripts\python.exe -m evaluation.evaluate_conversational_quality`
- **Output Artifact:** `evaluation/results/conversational_quality_eval.json`
- **Observed Aggregate Results (3 conversations, 14 turns total):**
  - Live Gemini `ok` turns: **13** | Deterministic exact-tool turns: **1** (`dataset_stats`)
  - Leaked internal snake_case identifiers on non-technical turns: **0**
  - Unsupported YOLO feature-attribution hits: **0**
  - **7-Turn Egyptian Arabic Acceptance Conversation (`eval_egy_7`):**
    - Turn 1 (`"فسّرلي النتيجة دي"`): `scan_explanation`, 82 words, natural Egyptian Arabic explanation noting 65% < 80% threshold, unknown incubation/source, and manual re-check `[1][2]`.
    - Turn 2 (`"طب أنت متأكد؟"`): `short_confirmation`, **32 words** (1 concise direct sentence), zero report repetition.
    - Turn 3 (`"البيضة دي من التلاجة"`): naturally acknowledged cold-storage context as outside normal hatching conditions without assuming `not_incubated` or proving infertility.
    - Turn 4 (`"طب أعمل إيه؟"`): actionable re-scan / manual verification recommendations.
    - Turn 5 (`"إيه الفرق بين عدم الإخصاب وموت الجنين المبكر؟"`): scientific comparison grounded in retrieved notes (`[1], [4]`) with zero scan leakage.
    - Turn 6 (`"عندنا كام صورة في الداتا؟"`): exact repository numbers (`3,527` cleaned, `4,396` original) deterministically.
    - Turn 7 (`"الموديل ده شغال إزاي؟"`): `wants_technical_details=True`, accurate YOLOv8n architecture, `640x640`, dark-background check, and class-mapping explanation.
  - **English Multi-Frame Consistency (`eval_en_mf`):**
    - Turn 3 (`"What were the exact per-frame and mean confidence percentages?"`) reported **85.4%** mean confidence, **100%** agreement, **85.1%** (Frame 0), **85.6%** (Frame 1), **85.5%** (Frame 2) verbatim.
  - **Topic-Switching Bilingual (`eval_topic_sw`):** switched smoothly from scan status -> general incubation temperature/humidity (`37.5–37.8°C`, `50–55%` / `65–75%`) -> room-temp table egg return.

### 4.4 Real Browser QA (Playwright + Headless Chrome)
- **Target:** Live `uvicorn api.main:app --host 127.0.0.1 --port 8008` serving built `frontend/dist`.
- **Observed Checks Passed (`console_errors: []`, `page_errors: []`):**
  1. Uploaded `sample_egg_0.jpg` in Scan Studio and clicked **Analyze Egg**.
  2. Verified Decision Warnings list rendered human-readable English translations (no raw snake_case keys) and **Technical Details & ROI Telemetry** started collapsed and expanded on click.
  3. Clicked **Explain Result with AI**, verified natural user message (no raw `decision_status=` / `raw class=` injection), and verified 3 clickable follow-up chips + assistant Technical Details toggle.
  4. Verified multi-line `<textarea>` `Shift+Enter` inserts a newline without sending (`1` user message remained) and `Enter` sends (`short_confirmation` response received).
  5. Clicked **Regenerate** and verified user message count remained unchanged (no duplicate user bubble).
  6. Toggled UI language to Arabic (`dir="rtl"`), sent `"البيضة دي من التلاجة"`, received grounded Egyptian Arabic reply.
  7. Clicked **New Conversation** and verified message list cleared completely.
  - *Note:* One transient `first_assistant_preview` turn during browser QA encountered Gemini model unavailability fallback (`(No configured Gemini model is currently available.)` cleanly rendered human-readable fallback warnings instead of crashing), and all subsequent live Gemini turns in the browser session succeeded.

---

## 5. Remaining Limitations & Recommendations
1. **Biological Class Mapping Confirmation:** `MAPPING_VERIFIED` remains `False` (`0=Infertile, 1=Fertile` in `serving_config` vs. `0=Fertile, 1=Infertile` in `data.yaml`/checkpoint metadata) until an independent poultry specialist audits representative sample predictions and/or retrains the CV model.
2. **Computer Vision Model Scope:** Per task scope, `weights/best.pt` was not modified or retrained; YOLO still provides only a bounding box, class index, and internal confidence score without pixel-level visual attribution.
3. **Human Native-Speaker Audit:** Conversational quality checks were verified via automated tests, live Gemini transcript inspection, and Playwright browser QA; formal poultry-specialist / user panel evaluation remains recommended before production deployment.
