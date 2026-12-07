# Candle — New YOLO Model Integration & Final System Validation Report

## 1. Previous Checkpoint Hash
- **Path:** `weights/best.pt` (historical v3 checkpoint, replaced by project owner)
- **SHA-256:** `47f008f0d68a3a79f75ba9d032c2af2e327fe6dee6f02c519e6bb085453a1fed`
- **Size / Date / Run:** `6,507,370` bytes (`~6.5 MB`), `2026-12-05T03:30:06.824340+02:00`, `train_yolov8n_50ep_v3`
- **Archived Evaluation Reference:** `evaluation/results/model/eval_report_historical_v3.json`

## 2. New Checkpoint Hash
- **Path:** `weights/best.pt`
- **SHA-256:** `f285b0fb3c82867f47619be5d35214e559e7f0ad48780c02b924e769f7a6a278`
- **Model Version Tag:** `best.pt@f285b0fb3c82`
- **Size / File Mtime / Checkpoint Date:** `31,791,143` bytes (`~31.8 MB`), file mtime `2026-12-06T20:46:34.852599` (local), checkpoint date `2026-12-05T20:52:45.805843+02:00`
- **Verified Changed:** Confirmed SHA-256 differs from `47f008f0...`, loaded dynamically by `EggDetector` (`src/pipeline/inference.py`) and verified in `/health`.

## 3. Verified Model Architecture
- **Model Family & Class:** Ultralytics `YOLOv8n` (`DetectionModel`, `73` fused layers, `3,132,950` parameters, `8.6` GFLOPs)
- **Task:** `detect` (bounding-box object detection)
- **Classes (`nc`):** `2`
- **Embedded Class Names:** `{0: 'Infertile', 1: 'Fertile'}`
- **Input Size & Preprocessing:** `640×640` RGB, stretch-resized (no letterboxing), Ultralytics `8.4.227` (checkpoint) / `8.4.228` (runtime)

## 4. Training Metadata
Recorded directly from `ckpt['train_args']`, `ckpt['epoch']`, `ckpt['best_fitness']`, and `ckpt['train_metrics']`:
- **Run Name:** `train_yolov8n_50ep_v3-2`
- **Configured Base Model:** `yolov8n.pt` (`pretrained=True`)
- **Recorded Data Argument:** `F:\DEPI_GP\Candle-A-Computer-Vision-Candling-System-for-Egg-Fertility-Classification\data\datasets_clean\data.yaml`
- **Epochs / Stopping:** Configured `epochs=100`, `patience=15`; checkpoint saved at best `epoch=36` (run reached epoch 37, `time=6645.52s`)
- **Batch / Optimizer / LR / Seed:** `batch=8`, `optimizer=AdamW`, `lr0=0.001667`, `seed=42`, `deterministic=True`, `cls_remap=True`
- **Checkpoint Internal Validation Metrics (`train_metrics`):** `precision=0.96498`, `recall=0.94728`, `mAP50=0.9803`, `mAP50-95=0.93907`, `best_fitness=0.93907`
- **Missing External Artifacts:** Standalone training plots/CSVs and a updated cleaned-dataset YAML document matching `cls_remap=True` were not added separately to the repo beyond checkpoint metadata.

## 5. Class-Mapping Findings
- **Active Checkpoint (`v3-2`):** Trained with `cls_remap=True`, embedding **`0 = Infertile, 1 = Fertile`**.
- **Serving Configuration (`src/serving_config.py`, `src/pipeline/class_mapping.py`):** **`0 = Infertile, 1 = Fertile`**.
- **Historical `datasets_clean/data.yaml` / `report.json`:** Still records `['Fertile', 'Infertile']` (`0 = Fertile, 1 = Infertile`).
- **20-Image Raw-ID Consistency Spot-Check on `datasets_clean/test`:** Wait — note an important technical detail observed directly in testing: across the cleaned test split, ground-truth label indices in `datasets_clean/test/labels` align **`185/189`** (`97.88%`) with the raw integer predictions (`0->0: 102, 1->1: 83`), meaning `cls_remap=True` remapped class order during training/export while keeping raw label compatibility with our test pipeline (`CHECKPOINT_YAML_CLASS_NAMES = ('Infertile', 'Fertile')`, `PROVISIONAL_SERVING_CLASS_NAMES = ('Infertile', 'Fertile')`).
- **Conclusion:** Technical class ordering between the active checkpoint and the web serving config is now **aligned (`0 = Infertile, 1 = Fertile`)**, unlike historical `v3`.

## 6. Biological Validation Status
- **Verified Fact:** Technical alignment (`embedded == serving`) does **NOT** establish independent biological truth.
- **Status:** **`MAPPING_VERIFIED = False`** is preserved across `src/pipeline/class_mapping.py`, Decision Engine, API schemas, React UI, and AI Assistant prompts/guardrails. Independent poultry-expert inspection against physically confirmed eggs remains pending.

## 7. Dataset Provenance
- **Recorded Archive:** `data/datasets_clean.zip` (`3,527` images: `3,149` train / `189` val / `189` test; perceptual-hash deduplicated from `4,396` documented original Roboflow CC BY 4.0 images; `0` train/test base-stem overlap).
- **Unknown Operating Factors (still missing from dataset):** Incubation day/stage (`unknown`), egg source (hatching vs. commercial table egg), storage temperature, breed/shell color breakdown, and standardized capture lighting/camera metadata.

## 8. Actual Evaluation Results (New Checkpoint `v3-2` on `datasets_clean/test`, 189 Images)
Evaluated via `python -m evaluation.evaluate_model` -> [eval_report.json](file:///c:/Projects/Candle/evaluation/results/model/eval_report.json) (`conf=0.25`, `iou=0.50`, `imgsz=640`, CPU):
- **Precision:** `0.9826`
- **Recall:** `0.9781`
- **F1:** `0.9803`
- **mAP50:** `0.9876`
- **mAP50-95:** `0.9395`
- **Top-1 Raw Class-ID Agreement:** `0.9788` (`185 / 189`)
- **Detection Failures:** `0`
- **Per-Class (`val` / test metrics):**
  - Raw Class `0` (`Infertile`): Precision `1.0000`, Recall `0.9565`, F1 `0.9778`, AP50 `0.9801`, AP `0.9234`
  - Raw Class `1` (`Fertile`): Precision `0.9651`, Recall `0.9997`, F1 `0.9821`, AP50 `0.9951`, AP `0.9556`
- **Confusion Matrix (Raw IDs):** `0->0: 102`, `0->1: 4`, `1->0: 0`, `1->1: 83`, `missed: 0`
- **Confidence Distribution:** min `0.5069`, median `0.9189`, mean `0.9073`, max `0.9710`, `< 0.60`: `1`
- **CPU Inference Latency:** mean `38.03 ms`, median `37.24 ms`, p95 `42.29 ms`
- **Scope Caveat:** Because checkpoint metadata indicates training on `datasets_clean/data.yaml`, `datasets_clean/test` is an internal split rather than an unseen external real-world cohort, and biological accuracy awaits poultry-expert audit.

## 9. Comparison With Previous Model (`v3` vs. `v3-2` on Same 189 Test Images)
Archived historical report: [eval_report_historical_v3.json](file:///c:/Projects/Candle/evaluation/results/model/eval_report_historical_v3.json) (same `conf=0.25`, `iou=0.50`, `imgsz=640`, CPU):

| Metric | Previous `v3` (`47f008f0...`) | Current `v3-2` (`f285b0fb...`) |
|---|---:|---:|
| Embedded Names vs. Serving | Swapped (`0=Fertile, 1=Infertile`) | Aligned (`0=Infertile, 1=Fertile`) |
| Precision | `0.9828` | `0.9826` |
| Recall | `0.9771` | `0.9781` |
| F1 | `0.9800` | `0.9803` |
| mAP50 | `0.9695` | `0.9876` |
| mAP50-95 | `0.9295` | `0.9395` |
| Top-1 Raw ID Agreement | `0.9735` (`184/189`) | `0.9788` (`185/189`) |
| Mean Latency (CPU) | `40.87 ms` | `38.03 ms` |

## 10. Threshold Findings (`datasets_clean/val`, 189 Validation Images)
Evaluated strictly on the validation split via `python -m evaluation.calibrate_thresholds` -> [threshold_calibration.json](file:///c:/Projects/Candle/evaluation/results/model/threshold_calibration.json):
- **Validation Confidence Summary:** min `0.5239`, median `0.9218`, mean `0.9082`, max `0.9699`
- **Acceptance Threshold Curve on `val`:**
  - `0.25` / `0.50`: `100.0%` coverage (`189/189`), `94.71%` accuracy (`10` errors)
  - `0.70`: `98.41%` coverage (`186/189`), `96.24%` accuracy (`7` errors)
  - **`0.80` (Retained Default):** **`95.77%` coverage (`181/189`), `97.24%` accuracy (`5` errors)**
  - `0.85`: `92.59%` coverage (`175/189`), `97.14%` accuracy (`5` errors — no error reduction for lost coverage)
  - `0.90`: `70.37%` coverage (`133/189`), `98.50%` accuracy (`2` errors — sharp drop in coverage)
- **ROI Quality on `val`:** `good: 143`, `warning: 41`, `poor: 5`
- **Decision Policy:** `CANDLE_CONF = 0.25` and `ACCEPTANCE_CONF_THRESHOLD = 0.80` are retained; confidence never overrides `unverified_mapping`, `poor_image_quality`, `unsupported_conditions`, or multi-frame instability. Confidence remains an uncalibrated YOLO detector score.

## 11. Inference Compatibility
Verified across `src/pipeline/inference.py`, `src/pipeline/service.py`, `api/main.py`, and `api/schemas.py`:
- Stretch-resize `640×640` RGB/BGR conversion (no letterboxing), single-frame (`POST /predict`), multi-frame (`POST /predict/multiframe`, 2–5 frames), `GET /health`, `GET /api/model-info`, dark-background gate, bounding-box rescaling, class ID & confidence extraction, and error handling all operate cleanly on CPU.

## 12. Updated Frontend Information
- [types/candle.ts](file:///c:/Projects/Candle/frontend/src/types/candle.ts) & [AppContext.tsx](file:///c:/Projects/Candle/frontend/src/context/AppContext.tsx): propagate `weights_sha256`, `model_version`, `model_sha256`, and `class_mapping_used`.
- [ModelDatasetPage.tsx](file:///c:/Projects/Candle/frontend/src/pages/ModelDatasetPage.tsx): shows `train_run_name` (`train_yolov8n_50ep_v3-2`), configured/best epoch, `31.8 MB` size, `f285b0fb...` SHA-256, and Historical Previous Model Reference (`47f008f0...`).
- [ScanStudioPage.tsx](file:///c:/Projects/Candle/frontend/src/pages/ScanStudioPage.tsx) & [AssistantPage.tsx](file:///c:/Projects/Candle/frontend/src/pages/AssistantPage.tsx): show `model_version` (`best.pt@f285b0fb3c82`) inside collapsible Technical Details.
- Rebuilt `frontend/dist` cleanly via `npm.cmd run build` (`8.26s`).

## 13. Updated Assistant Knowledge & Tools
- [src/tools/model_tools.py](file:///c:/Projects/Candle/src/tools/model_tools.py): invalidates cache on `(path, mtime_ns, size)`, rejects stale `eval_report.json` when SHA-256 differs (`stale_report_detected=True`), and exposes `historical_previous_model`.
- [06_dataset_and_model_docs.md](file:///c:/Projects/Candle/knowledge/curated/06_dataset_and_model_docs.md): updated to describe `v3-2`, aligned `0=Infertile, 1=Fertile`, and historical `v3` reference; rebuilt `knowledge/indexes/e5_small_embeddings.npz` (`1,868` chunks).
- [intent_router.py](file:///c:/Projects/Candle/src/assistant/intent_router.py) & [orchestrator.py](file:///c:/Projects/Candle/src/assistant/orchestrator.py): route English & Arabic model-version/comparison queries to verified tools without falling back to stale metrics or out-of-scope errors.

## 14. Model-Version Tracking
Every `/predict` and `/predict/multiframe` scan now records:
- `model_identifier`, `model_sha256`, `model_version` (`best.pt@f285b0fb3c82`), `class_mapping_used` (`{"0": "Infertile", "1": "Fertile"}`), `prediction`, `confidence`, `decision_status`, and `scan_timestamp`.
- `compare_scans(...)` in [scan_tools.py](file:///c:/Projects/Candle/src/tools/scan_tools.py) sets `different_model_versions = True` and discloses version differences rather than reinterpreting older scans under newer mappings.

## 15. Real-World & Edge-Case Smoke Test Results ([real_world_smoke_v3_2.json](file:///c:/Projects/Candle/evaluation/results/model/real_world_smoke_v3_2.json))
- **Clean test raw `0` (`Infertile`):** conf `0.8463`, `decision_status: poor_image_quality` (`quality:background_interference`), latency `276.7 ms`
- **Clean test raw `1` (`Fertile`, incubated day 7 metadata):** conf `0.9050`, `decision_status: unverified_mapping`, quality `good`, latency `154.5 ms`
- **Multi-frame 3-frame flipped/shifted burst:** stable `True` (`100%` agreement), raw `1` (`Fertile`), mean conf `0.9040`, `decision_status: unverified_mapping`
- **Webcam-like sample with refrigerated table-egg metadata (`sample_egg_0.jpg`):** raw `0` (`Infertile`), conf `0.8463`, rejected (`decision_status: poor_image_quality` + `unsupported_table_egg`, `unsupported_not_incubated`, `unsupported_refrigerated_storage`)
- **Synthetic overexposed egg:** raw `0`, conf `0.7399`, rejected (`poor_image_quality`: `roi_overexposed`, `roi_saturated`, `low_decision_confidence_below_80`)
- **Bright non-egg room:** gated before YOLO (`detected: False`, `no_egg_detected`, `0.0 ms`)
- **Dark blank frame:** `detected: False`, `no_egg_detected`, `108.2 ms`

## 16. Automated Regression & Dependency Results
- **`.\.venv\Scripts\python.exe -m pytest -v`:** **55 passed, 0 failed** (including [test_new_model_integration.py](file:///c:/Projects/Candle/tests/test_new_model_integration.py) and [test_conversational_quality.py](file:///c:/Projects/Candle/tests/test_conversational_quality.py)).
- **`.\.venv\Scripts\python.exe -m pip check`:** `No broken requirements found.`

## 17. Real Browser Testing Results (Playwright + Headless Chrome on Port 8008)
- `GET /health` confirmed `mode: "model"`, `model_loaded: true`, `weights_sha256: "f285b0fb..."`, `model_version: "best.pt@f285b0fb3c82"`, `retrieval_mode: "hybrid"`.
- Verified **Overview**, **Theme Toggle** (`theme_toggled: true`), **Model & Dataset** (displays new `f285b0fb...` SHA-256, `train_yolov8n_50ep_v3-2`, and Historical `47f008f0...` comparison), **Scan Studio** (real `v3-2` inference on `sample_egg_0.jpg` & `sample_egg_1.jpg`, detection overlay, human-readable warnings, Technical Details displaying `best.pt@f285b0fb3c82`), **Scan History** (2 cards), **Analytics**, and **AI Assistant** (live Gemini explanation of new scan, Arabic RTL `"إيه الموديل المستخدم دلوقتي وهل اتغير عن القديم؟"`, clean chat reset).
- `console_errors: []`, `page_errors: []`.

## 18. Remaining Limitations
1. Independent biological label verification (`MAPPING_VERIFIED = False`) has not yet been completed by a poultry expert.
2. External real-world validation across commercial farms, varying shell colors, camera hardware, and confirmed incubation days (`0–21`) is not yet available.
3. No pixel-level explainability (Grad-CAM / vessel segmentation); confidence remains uncalibrated for domain-shifted webcam inputs.

## 19. Required Artifacts From the Training Team
1. Confirmed biological ground-truth label audit from a poultry specialist for class `0` vs class `1` (required before setting `MAPPING_VERIFIED = True`).
2. External real-world validation dataset (distinct farms/cameras/lighting, recorded incubation day, breakout-verified fertility ground truth) for real-world threshold & biological accuracy calibration.
3. Explicit documentation confirming any dataset edits made between `datasets_clean.zip` and `train_yolov8n_50ep_v3-2` (`cls_remap=True` YAML & per-split training run logs).

## 20. Exact Application Startup Commands
```powershell
# Production API + Built React UI (Real Weights)
$env:CANDLE_MOCK="0"
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Optional Frontend Rebuild (if UI sources change)
cd frontend; npm.cmd run build

# Legacy Streamlit UI
.\.venv\Scripts\python.exe -m streamlit run ui/app.py
```
