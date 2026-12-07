# Candle — Real-World Inference Reliability & Scientific Correctness Report

## 1. Root Causes of Identified Real-World Issues
A real-world webcam test on a refrigerated commercial table egg produced `Prediction: Fertile`, `Raw Class ID: 1`, `Confidence: 65%`, `Image Quality: Good`, `Class mapping: Unverified`. Auditing the pipeline exposed five root causes:

1. **No separation between raw detection and application decision:** `run_prediction()` previously treated any detection above `CONF_THRESHOLD=0.25` as a definitive `Fertile` or `Infertile` result, allowing a `65%` prediction on an unverified mapping and unvalidated egg conditions to render as a green `Fertile` badge.
2. **Full-frame-only image quality checks:** `assess_image_quality()` previously checked global brightness/blur only and ignored egg-ROI overexposure, multi-channel highlight clipping, border clipping (`partial_visibility`), small bounding boxes, and bright background interference outside the egg.
3. **Missing egg & incubation context:** Neither the UI nor `/predict` captured egg source (`table_egg` vs. `hatching_egg`), incubation status/day, or storage condition, so out-of-domain pre-incubation or refrigerated eggs could not be flagged as `unsupported_conditions`.
4. **No multi-frame stability verification:** Single webcam snapshots could fluctuate across frames without detecting contradictory predictions.
5. **UI & Analytics mixed accepted and uncertain predictions:** Overview and Analytics counted every raw YOLO detection toward `Fertile`/`Infertile` totals even when confidence was low or mapping was unverified.

---

## 2. Dataset Provenance Findings
- **Source:** Roboflow `"egg-candling"` v1 (`CC BY 4.0`, 640×640 stretched RGB, 1 box/image).
- **Cleaned archive (`data/datasets_clean.zip`):** 3,527 images (3,149 train / 189 val / 189 test) across 1,255 perceptual-hash groups (`hamming=3`, `seed=42`), with `0` train/test base-stem overlap.
- **Incubation Stage & Acquisition Provenance:** **Unknown.** Neither the Roboflow metadata, `data.yaml`, `report.json`, nor repository docs record the egg breed, shell color distribution, lighting rig, or incubation day/stage (whether pre-incubation, day 5–7, or mixed).
- **Visual Dataset Bias Observation:** As documented in [class_mapping_contact_sheet.png](file:///C:/Projects/Candle/evaluation/results/model/class_mapping_contact_sheet.png), `gt_id=0` samples (`20220623_*`) share one cardboard-box capture setup while `gt_id=1` samples (`IMG20231218_*`) include white-tray setups—creating a real domain-shift risk on household webcams and backgrounds.

---

## 3. Class-Mapping Findings
- **Centralized Module:** [src/pipeline/class_mapping.py](file:///C:/Projects/Candle/src/pipeline/class_mapping.py) is now the single source of truth imported by `serving_config.py`, `service.py`, `api/`, and UI/assistant outputs.
- **Discrepancy:**
  - `datasets_clean/data.yaml`, `src/config.py`, and `weights/best.pt` embedded metadata: `0 = Fertile`, `1 = Infertile`.
  - Serving configuration (`src/serving_config.py`): `0 = Infertile`, `1 = Fertile` (reversed by the web team based on visual inspection of orange/clear vs. dark/embryo-like crops).
- **Status:** `MAPPING_VERIFIED = False`. Because independent poultry-expert verification against the original labeling protocol has not been completed, raw class IDs (`0`/`1`), provisional serving labels, checkpoint labels, and `mapping_warning` are explicitly preserved and propagated everywhere.

---

## 4. Decision-Engine Implementation ([src/pipeline/decision_engine.py](file:///C:/Projects/Candle/src/pipeline/decision_engine.py))
Separates raw YOLO inference (`CONF_THRESHOLD=0.25`) from application-level acceptance (`ACCEPTANCE_CONF_THRESHOLD=0.80`, configurable via `CANDLE_ACCEPT_CONF`).

Seven explicit `DecisionStatus` states:
1. `no_egg_detected` — failed dark-background gate or no YOLO box above `0.25`.
2. `poor_image_quality` — severe frame or egg-ROI quality failure.
3. `inconclusive` — contradictory multi-frame predictions or confidence `< 0.80` (including the reported `65%` case).
4. `unsupported_conditions` — `egg_source == "table_egg"`, `incubation_status == "not_incubated"`, `storage_condition == "refrigerated"`, or `incubation_day < 5`.
5. `unverified_mapping` — passes quality, conditions, stability, and `>= 0.80`, but `MAPPING_VERIFIED` is `False`.
6. `fertile_prediction` / 7. `infertile_prediction` — accepted ONLY when all checks pass AND `MAPPING_VERIFIED=True`.

Confidence alone **never** overrides poor image quality, unsupported conditions, multi-frame instability, or unverified class mapping, and all simultaneous `warning_reasons` and actionable `recommendations` are preserved.

---

## 5. Quality Thresholds, Calibration & Limitations ([src/explainability/image_quality.py](file:///C:/Projects/Candle/src/explainability/image_quality.py))
- **Frame + Egg ROI Metrics:** Measures full-frame luminance/contrast/blur/dark-fraction plus ROI overexposure (`gray > 245`), ROI multi-channel highlight clipping (`>=2` BGR channels `>= 245`), ROI underexposure, ROI contrast, ROI Laplacian blur, `bbox_area_ratio` (`< 0.03` -> `egg_too_small`), `partial_visibility` (box within `3px` of border), and `background_interference_fraction` (non-egg pixels `> 75`: warn `> 0.25`, poor `> 0.45`).
- **Dataset Calibration on `datasets_clean/test` (189 images, [threshold_calibration.json](file:///C:/Projects/Candle/evaluation/results/model/threshold_calibration.json)):**
  - Initial single-channel saturation & whole-frame underexposure checks falsely marked 38/189 normal candled eggs `poor`.
  - After calibrating to multi-channel clipping and ROI-aware underexposure: **`good: 147`, `warning: 36`, `poor: 6`**.
- **Accuracy-vs-Coverage on `datasets_clean/test` (189 images, raw class IDs):**
  - `0.25–0.70`: 189/189 accepted (`100.0%` coverage), `97.35%` raw-ID accuracy, 5 errors.
  - **`0.80` (default):** 188/189 accepted (`99.47%` coverage), 1 inconclusive, `97.87%` raw-ID accuracy, 4 errors.
  - `0.85`: 184/189 (`97.35%`), `98.37%`, 3 errors.
  - `0.90`: 175/189 (`92.59%`), `99.43%`, 1 error.
  - `0.95`: 84/189 (`44.44%`), `100.0%`, 0 errors.
- **Limitation:** Quality metrics assess photographic suitability only—never biological fertility. Real-world domain shift may require further tuning of `CANDLE_ACCEPT_CONF`.

---

## 6. Camera Guidance & Multi-Frame Analysis
- **Camera Guidance (`ScanStudioPage.tsx`):** Added an interactive SVG egg-centering oval, crosshairs, and dark-room/lighting/stability guidance pills over the `<video>` preview in Snapshot mode without altering any raw video pixels sent to YOLO.
- **Multi-Frame Analysis (`POST /predict/multiframe`, `run_multiframe_prediction`):** Analyzes 2–5 frames (bounded to keep CPU fast), checks `agreement_ratio` and `stable` (`all_detected_agree`), rejects contradictory/missed bursts as `inconclusive` (`multiframe_unstable`), and stores one unified scan entry in history. Frame agreement measures prediction stability only, not verified biological accuracy.

---

## 7. Actual Test & Live Verification Results
- **Full `pytest -v` (after final code edit):** **41 passed, 0 failed, 0 skipped** in `24.32s` (33 existing tests + 8 new tests in [tests/test_reliability_upgrade.py](file:///C:/Projects/Candle/tests/test_reliability_upgrade.py) covering the 65% refrigerated table-egg case, unverified mapping, ROI overexposure/saturation/clipping/background interference, multi-frame contradictions/limits, upload-vs-snapshot encoding consistency on real `weights/best.pt`, chatbot uncertainty rules, and API endpoints).
- **React Build (`cd frontend && npm.cmd run build`):** `tsc -b && vite build` passed with 0 errors (`dist/` built in `4.04s`).
- **Live Server Check (`uvicorn` on port 8008 + real `weights/best.pt` + live Gemini):**
  - `POST /predict` (with `table_egg`, `not_incubated`, `refrigerated`): `raw_class_id=1`, `provisional_prediction=Fertile`, `confidence=0.9692`, `decision_status=unsupported_conditions`, `decision_accepted=False`, `warning_reasons=['unsupported_table_egg', 'unsupported_not_incubated', 'unsupported_refrigerated_storage', 'unverified_class_mapping']`.
  - `POST /predict/multiframe` (3 frames, `hatching_egg`, day 7): `multiframe_stable=True`, `agreement_ratio=1.0`, `decision_status=unverified_mapping`, `decision_accepted=False`.
  - `POST /chat` (English `2,696.3 ms`, Egyptian Arabic `3,442.5 ms`): `provider_status=ok`, accurately separated raw YOLO prediction, `unsupported_conditions` status, mapping caveat, and refrigeration limitations.
- **Browser Testing:** Real Chrome DevTools inspection remains blocked on this host (`DevToolsActivePort ENOENT`), so interactive React UI visuals were not inspected in Chrome.

---

## 8. Remaining Scientific Limitations & Reproducible Real-World Validation Protocol
### Remaining Limitations
- Biological class labels remain provisional (`MAPPING_VERIFIED=False`) until audited against the original dataset labeling guide or independently verified eggs.
- Household table eggs are NOT validated biological ground truth for infertility (commercial eggs may be unfertilized or from mixed flocks, and lack incubation development).
- Real-world generalization across camera sensors, brown/white shells, and early incubation days (`< 5`) is unmeasured.

### Reproducible Real-World Validation Protocol
1. **Cohort Construction:** Collect >= 100 hatching eggs from known mated vs. unmated breeder flocks (verified fertile vs. verified infertile by breakout or day-14/hatch outcome; never assume grocery table eggs = infertile ground truth).
2. **Stratified Capture:** Photograph at days `0`, `3`, `5`, `7`, `10`, `14`, across white and brown shells, at least 2 smartphone/webcam sensors, dark vs. dim ambient rooms, and 2 backgrounds/angles; record `egg_metadata` per sample.
3. **Separate Measurements:**
   - *Prediction Stability:* 3-frame burst agreement rate per egg/angle.
   - *Quality Filter Performance:* Correlation of ROI warnings (`roi_overexposed`, `background_interference`, `partial_visibility`) with unstable/erroneous scans.
   - *Raw Class-ID vs. Biological Accuracy:* Confusion matrix against breakout ground truth (`0`/`1` direction confirmed once and for all).
   - *Threshold Calibration:* Accuracy-vs-coverage curve across `0.50–0.95` on the independent cohort before promoting `CANDLE_ACCEPT_CONF`.

---

## 9. Is Model Retraining Justified?
**Yes — for a future phase, NOT without first resolving two prerequisites:**
1. **Why retraining is justified:** Visual audit of `datasets_clean.zip` shows capture-environment confounds (cardboard box vs. white egg trays across classes), unknown incubation-day coverage, and real-world domain shift (as seen when a refrigerated table egg triggered raw class 1).
2. **Prerequisites before retraining:**
   - First, resolve and lock the biological ground-truth class mapping (`0` vs `1`) with poultry-expert verification.
   - Second, collect a multi-environment, incubation-stage-labeled dataset (including negative/non-egg and pre-incubation controls) split strictly by egg/flock ID. Retraining on the existing 3,527-image archive alone would not fix domain shift or unrecorded incubation stages.
