# Candle — Two-Stage Integration, Live Camera, UI/UX & RAG Upgrade Report

**Branch:** `feature/live-camera-rag` (starting HEAD `7c54a56`, uncommitted working-tree changes ready for review)

---

## 1. Root Causes of Bugs Fixed

### Image Replacement Bug (`frontend/src/pages/ScanStudioPage.tsx`)
1. `handleFileSelect` revoked the old `previewUrl` and updated `selectedFile`, **but never cleared `lastResult`**. Because `activeImageSrc` gave precedence to `lastResult.annotated_image_b64` / `original_image_b64`, uploading Image B continued displaying Image A, its bounding box, and its prediction panel.
2. `<input type="file">` never reset `e.target.value = ''`, preventing re-selection of the same file.
3. `activeScanId` in `AppContext` was never cleared on new file selection or removal, causing stale scan context to persist across navigation and AI Assistant queries.
4. **Fix:** Added a monotonic `inputGenRef` generation counter, `AbortController` cancellation (`predictAbortRef`), immediate clearing of `lastResult`, `activeScanId`, `error`, and `fileInputRef.current.value`, and stale-response discarding when `gen !== inputGenRef.current`.

### Broken Live Camera Mode (`frontend/src/pages/ScanStudioPage.tsx`)
1. `mode === 'live'` rendered a static placeholder notice referencing legacy Streamlit `pylibsrtp` WebRTC blocking and explicitly stopped the camera when switching away from `snapshot`.
2. `startCamera` attached `stream` inside an arbitrary `50ms` `setTimeout` instead of a reactive `useEffect`, never called `video.play()`, and `stopCamera` never cleared `video.srcObject = null`.
3. **Fix:** Implemented real browser-native `navigator.mediaDevices.getUserMedia` streaming with a `useEffect` stream-attachment lifecycle, camera device selector, mirror toggle, Start/Stop Camera, Start/Pause/Resume Live Analysis, Capture/Save Frame, and full track cleanup on stop/mode-switch/unmount.

---

## 2. Two-Stage Model Architecture, Paths, Hashes & Loading Verification

| Stage | Role | Architecture | Default Path | Size (bytes) | SHA-256 |
|---|---|---|---|---|---|
| **Stage 1 (Detector)** | Egg localization (`box_xyxy`, `detection_confidence`) | `YOLOv8n` (`DetectionModel`, `task=detect`) | `weights/best.pt` | `31,791,143` | `f285b0fb3c82867f47619be5d35214e559e7f0ad48780c02b924e769f7a6a278` |
| **Stage 2 (Classifier)** | Fertility classification (`Fertile` / `Infertile`, `classification_confidence`) | `EfficientNet-B0` (`torchvision.models.efficientnet_b0`) | `effnet_best.pt` | `16,339,986` | `c813183c4e145e4b412eb93e537cfecac6dd3bdb30e435e59048ddba106a8500` |

### Path Resolution & Loading Fix
- `src/serving_config.py` previously defaulted `CLASSIFIER_PATH` to `weights/classifier.pt` (which does not exist), causing EfficientNet-B0 to be skipped.
- Fixed `src/serving_config.py` to default `CLASSIFIER_PATH` to `PROJECT_ROOT / "effnet_best.pt"` (with `CANDLE_CLASSIFIER_PATH` override resolved relative to `PROJECT_ROOT`) and updated `.env.example` and `README.md`.
- Verified `EggDetector` loads both `weights/best.pt` (`detector_loaded=True`) and `effnet_best.pt` (`classifier_loaded=True`) once at startup with warm-up, and returns `decision_status="classification_unavailable"` (never falling back to YOLO fertility labels) if the classifier is missing or fails.

### Missing / Pending Model Artifacts
- `weights/best.pt` is the 2-class `train_yolov8n_50ep_v3-2` checkpoint (`{0: 'Infertile', 1: 'Fertile'}`) currently acting as the Stage-1 egg localizer (its class labels are ignored in final fertility output). **A dedicated 1-class egg-only detector checkpoint (`egg` only) is not present in `weights/`.**
- No saved JSON/CSV evaluation report or `data/crops/test` folder is stored for `effnet_best.pt`; the `93.36%` test accuracy reported in commit `69d1f73` (`src/data/evaluate_classifier.py`) is disclosed with this provenance limitation.

---

## 3. Class Mapping & Confidence Separation

- **Classifier Class Mapping (`effnet_best.pt`):** Verified directly from `ckpt['classes'] == ['fertile', 'infertile']` → **`0 = Fertile`, `1 = Infertile`**, matching `src/data/classifier_cropping.py` and `torchvision.datasets.ImageFolder` alphabetical order. `MAPPING_VERIFIED` remains `False` pending independent poultry-expert biological validation.
- **Classifier Preprocessing (`src/pipeline/inference.py`):** 5% bbox ROI padding → `BGR2RGB` → `Resize((224, 224))` → `ToTensor()` → `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`.
- **Separate Confidences:** API schemas (`api/schemas.py`), `service.py`, `decision_engine.py`, and frontend types (`frontend/src/types/candle.ts`) expose `detection_confidence` and `classification_confidence` separately without averaging or inflating scores.

---

## 4. Removed Multiple-Eggs Features

- Removed user-facing Single Egg / Multiple Eggs toggles and multi-egg selectors from `ScanStudioPage.tsx`, `SettingsPage.tsx`, `AppContext.tsx` (schema v3 migration), `client.ts`, `HistoryPage.tsx`, `AnalyticsPage.tsx`, and `translations.ts`.
- Enforced single-egg-only selection in `src/pipeline/service.py` (`normalize_egg_scan_mode` always returns `"single"`, selecting the top detection-confidence egg after class-agnostic NMS; secondary candidates appear only in diagnostics).
- Preserved multi-frame analysis of the same single egg (`POST /predict/multiframe`).

---

## 5. Live Camera & UI/UX Improvements

- **Bounded Live Inference Loop:** Single-flight request guard (`liveInFlightRef`), `AbortController` (`liveAbortRef`), session generation counter (`liveSessionRef`), adaptive frame delay (~3–5 FPS target adjusted by measured latency), `include_annotated=false` to skip redundant server JPEG encoding, and 2-miss bounding-box clearing. Continuous live frames are never auto-saved to History.
- **Aligned Bounding Box Overlay:** Added `frontend/src/components/BoundingBoxOverlay.tsx` using `ResizeObserver` and `object-contain` geometry with `dir="ltr"` isolation and `mirrored` support.
- **Scan Studio & Localization:** Redesigned Scan Studio around compact header + input tabs (`Upload Image`, `Camera Snapshot`, `Live Camera`), unified visual stage, separate Classification & Detection confidence bars, image-quality summary, collapsible Technical Details, Framer Motion transitions honoring `useReducedMotion()`, and complete English + Arabic (RTL) translations.

---

## 6. RAG & Assistant Updates

- Updated `src/tools/model_tools.py`, `src/tools/scan_tools.py`, `src/tools/project_tools.py`, and `src/tools/dataset_tools.py` for separate Stage-1 detector and Stage-2 classifier reporting.
- Updated `src/assistant/intent_router.py`, `prompts.py`, `guardrails.py`, `presentation.py`, and `orchestrator.py` to explain the two-stage pipeline, dual confidences, `classification_unavailable`, and historical YOLO metrics accurately in Egyptian Arabic, MSA, and English.
- Updated `knowledge/curated/03_about_candle_system.md`, `06_dataset_and_model_docs.md`, and `07_faq_and_troubleshooting.md`, and rebuilt the persistent E5 index (`python -m src.rag.index_manager --rebuild`: **1,868 chunks**, `(1868, 384)` float32 embeddings).

---

## 7. Automated, Browser & Performance Verification Results

- **Real Two-Stage Inference Benchmark:**
  - `EggDetector(WEIGHTS_PATH)` loaded both `weights/best.pt` and `effnet_best.pt` (`detector_loaded=True`, `classifier_loaded=True`).
  - Synthetic candled-egg inference: `detector_ms=102.74 ms`, `classifier_ms=34.71 ms`, `total_ms=195.0 ms` (`detection_confidence=0.7949`, `classification_confidence=0.654`).
  - Missing-classifier test: `classification_status="unavailable"`, `decision_status="classification_unavailable"`, `prediction=None`.
- **Hybrid RAG Benchmark:** `retrieval_mode="hybrid"`, `1,868` chunks; warm deterministic fast-path chatbot latency `87.6 ms` (cold E5 init + first query `11.48 s`).
- **`pip check`:** `No broken requirements found.`
- **Backend Regression Suite (`pytest -q`):** **`71 passed, 1 skipped in 14.07s`** (1 skipped: `test_dataset_profile_matches_actual_zip_counts` because `data/datasets_clean.zip` is not in the workspace; `data/dataset_profile.json` is present and verified). Includes new `tests/test_two_stage_upgrade.py`.
- **Frontend Build (`npm.cmd run build`):** `tsc -b && vite build` passed with 0 errors (`dist/assets/index-B8otFlk-.js`, `dist/assets/index-DM4wk0p4.css`).
- **Playwright End-to-End Browser Validation (Chrome headless, simulated camera via `--use-fake-ui-for-media-stream --use-fake-device-for-media-stream` — *note: physical webcam hardware was not used*):**
  - Image A upload & predict (`det=61.7%`, `clf=60.7%`) → Image B upload immediately cleared Image A, old prediction, and old bbox → Image B predicted independently.
  - Multiple Eggs controls confirmed absent in Scan Studio and Settings.
  - Simulated Live Camera (`videoWidth=1280`): **9** live `/predict` requests in ~2.5s (~3.6 FPS), Pause/Resume/Stop verified, `srcObject` released (`null`), History remained at **2** scans (not flooded).
  - Explain with AI + YOLO vs EfficientNet Q&A (`POST /chat` 200 OK), Arabic RTL & English LTR, Desktop (`1440x900`) & Mobile (`390x844`) zero horizontal overflow (`<= 2px`), zero console/page errors.

---

## 8. Exact Windows Startup Commands

```powershell
# 1. Build frontend (if needed)
cd C:\Projects\Candle\frontend
npm.cmd run build
cd C:\Projects\Candle

# 2. Start FastAPI + React UI (PowerShell)
C:\Projects\Candle\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Or double-click / run `run_dev.bat` and open `http://127.0.0.1:8000` (verify `/health` shows `"mode": "model"`, `"detector_loaded": true`, `"classifier_loaded": true`).
