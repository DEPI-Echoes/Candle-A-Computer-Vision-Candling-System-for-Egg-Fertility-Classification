# Candle — Flexible Real-World Image Inference & Restriction Relaxation Report

## 1. Previously Excessive Restrictions Audited
1. **Pre-YOLO Dark-Room Gate (`looks_like_candling`):** Rejected every image with fewer than 10% dark pixels (`gray < 40`) before running YOLO, blocking bright-room photos, normal indoor lighting, hands holding eggs, phones, and trays (`inference_ms = 0.0`).
2. **Strict ROI Quality Rejections:** Flagged `bright_background`, `background_interference > 0.45`, `egg_too_small < 3%`, and moderate `roi_overexposed` as `status = "poor"`, blocking acceptance even on valid eggs.
3. **Single-Box Truncation (`argmax`):** Discarded all detections except the top-1 confidence box, preventing multi-egg inspection in cartons or trays.
4. **Rigid 3-Frame Capture & Strict All-Frames-Agree Gate:** Defaulted camera capture to 3-frame bursts and collapsed any 2-of-3 majority into `inconclusive` without showing provisional majority predictions.
5. **UI & Decision Presentation:** Prominently exposed `decision_status` error/warning banners (`Poor Quality`, `Inconclusive`) and raw snake_case tags instead of showing the actual model prediction, confidence level, and collapsible advisory guidance.
6. **High Initial Detection Gate (`0.25`) & Inflexible Settings:** Lacked user-selectable Flexible vs. Scientific vs. Debug analysis modes and configurable detection thresholds in Settings.

---

## 2. Analysis Modes & Relaxed Configuration
Implemented across [serving_config.py](file:///c:/Projects/Candle/src/serving_config.py), [decision_engine.py](file:///c:/Projects/Candle/src/pipeline/decision_engine.py), [service.py](file:///c:/Projects/Candle/src/pipeline/service.py), [api/main.py](file:///c:/Projects/Candle/api/main.py), and [SettingsPage.tsx](file:///c:/Projects/Candle/frontend/src/pages/SettingsPage.tsx):

| Mode | Default? | Pre-YOLO Dark Gate | Detection Threshold | Image Quality Handling | UI Telemetry Display |
|---|---|---|---|---|---|
| **Flexible Mode** (`flexible`) | **Yes** | Disabled (runs YOLO on full valid image) | `0.15` (user-configurable `0.05–0.85`) | Background clutter, brightness, hands, off-center eggs, and small scale converted to advisory `warning` notices | Simplified main result card (Prediction, Confidence %, Confidence Band, Egg count) + collapsible panels |
| **Scientific Mode** (`scientific`) | No | Enabled (`MIN_DARK_FRAC = 0.10`) | `0.25` (user-configurable) | Strict `poor_image_quality` rules preserved (`background_interference > 0.45`, `bright_background`, `egg_too_small`) | Strict scientific acceptance & mapping gating |
| **Debug Mode** (`debug`) | No | Disabled (Flexible capture) | `0.15` (user-configurable) | Flexible advisory warnings + full diagnostics | Automatically expands Technical & Debug Telemetry (`raw_detections`, boxes, preprocessing, latency) |

---

## 3. Confidence Bands & Scientific Separation
- **Separation of Concerns:** Every scan cleanly separates `image_valid`, `detected`, `prediction` (`Fertile`/`Infertile`), `confidence` (unmodified YOLO score), `confidence_level`, `quality_status` + `quality_warnings`, `decision_status`, `decision_accepted`, and `scientifically_verified`.
- **Confidence Bands (`classify_confidence_level`):**
  - `high`: `>= 80%`
  - `moderate`: `50%` to `< 80%`
  - `low`: `>= detection_threshold` (default `15%`) to `< 50%`
  - `none`: no detection above the configured detection threshold
- **Integrity Safeguard:** Flexible Mode displays raw model predictions and confidence bands honestly without inflating scores or setting `decision_accepted = True` / `scientifically_verified = True` while `MAPPING_VERIFIED = False`.

---

## 4. Image Quality, Multi-Egg, Multi-Frame & Camera Upgrades
- **Image Quality (`src/explainability/image_quality.py`):** In Flexible/Debug modes, ambient brightness, clutter, off-center framing, and small bounding boxes remain diagnostic metrics and produce advisory `warning` recommendations rather than blocking workflow. Only extreme ROI corruption (`roi_overexposed > 0.75`, `roi_saturated > 0.65`, `roi_underexposed > 0.85` & mean < 10) marks `status = "poor"`, and predictions still display with strong caveats.
- **Full-Frame & Multi-Egg (`src/pipeline/inference.py`):** Added `EggDetector.predict_all` and `annotate_multiple` running on the complete `640×640` stretch-resized RGB image (verified on `50` `val` images: `1.0` raw-ID agreement for both stretch and letterbox) and returning all detections (`detections` list + `detected_count`) with per-egg selector buttons (`#1`, `#2`, ...) in [ScanStudioPage.tsx](file:///c:/Projects/Candle/frontend/src/pages/ScanStudioPage.tsx).
- **Multi-Frame Relaxation (`src/pipeline/service.py`):** Optional in Flexible Mode (`multiframeMode` defaults to `false` in Flexible, `true` in Scientific). Supports 2-of-3 provisional majority predictions (`majority_prediction`, `contradictory = True`, averaging confidence only across frames matching the winning class rather than across opposing classes).
- **Camera Experience:** Positioning oval guide is now optional via the `"Show Camera Guide"` toggle (default `false`); capture works in bright rooms, dark rooms, and handheld scenes.

---

## 5. AI Assistant, History & Analytics Updates
- **AI Assistant:** Prompts ([prompts.py](file:///c:/Projects/Candle/src/assistant/prompts.py)), presentation ([presentation.py](file:///c:/Projects/Candle/src/assistant/presentation.py)), and routing ([intent_router.py](file:///c:/Projects/Candle/src/assistant/intent_router.py)) explain low/moderate-confidence predictions clearly, handle real-world lighting/hand-in-frame questions (`"لازم أصورها في الضلمة؟"`, `"في إيدي حاجة جنب البيضة، ده عادي؟"`), support selected eggs in multi-egg scans, and keep `analysis_mode` + `confidence_level` visible in Scan Context.
- **History & Analytics ([HistoryPage.tsx](file:///c:/Projects/Candle/frontend/src/pages/HistoryPage.tsx), [AnalyticsPage.tsx](file:///c:/Projects/Candle/frontend/src/pages/AnalyticsPage.tsx)):** Track per-scan `analysis_mode`, `detected_count`, and distinguish Total Scans, Detected Eggs, Provisional Fertile Predictions, Provisional Infertile Predictions, High / Moderate / Low Confidence Bands, Scientifically Accepted Decisions, and No Detections without conflating provisional outputs with verified biological statistics.

---

## 6. Actual Real-World Comparison Results ([flexible_inference_eval.json](file:///c:/Projects/Candle/evaluation/results/model/flexible_inference_eval.json))
Evaluated with the active `v3-2` checkpoint (`best.pt@f285b0fb3c82`, SHA-256 `f285b0fb3c82867f47619be5d35214e559e7f0ad48780c02b924e769f7a6a278`) across **8 egg scenarios** (dark candled egg, bright indoor background + egg, hand + phone clutter + egg, off-center small egg, diagonal rotated egg, 2-egg tray composite, low-res blurry webcam egg, high-res external light non-candled egg) and **3 no-egg scenes** (blank white wall, noisy indoor scene, dark blank frame):

| Metric | Scientific Mode (`0.25`, dark gate) | Flexible Mode (`0.15`, no dark gate) |
|---|---:|---:|
| Egg Detection Rate (8 scenarios) | `50.0%` (`4/8`) | **`100.0%` (`8/8`)** |
| Prediction Display Rate | `50.0%` (`4/8`) | **`100.0%` (`8/8`)** |
| Scientific Acceptance Rate | `0.0%` (`MAPPING_VERIFIED=False`) | `0.0%` (`MAPPING_VERIFIED=False`) |
| False-Positive Rate on 3 No-Egg Scenes | `0.0%` (`0/3`) | **`0.0%` (`0/3`)** |
| Mean Detected Confidence | `0.8092` | `0.7853` |
| Mean CPU Latency | `19.84 ms` (4 skipped pre-gate) | `41.75 ms` |
| Multi-Frame 2-of-3 Partial Agreement | Rejected (`no_egg_detected`) | Displayed majority `Infertile` (`0.8462` conf, `66.67%` agreement, `contradictory=True`) |

**Key Scenario Takeaways:**
- Bright room (`0.8462` conf), hand + phone clutter (`0.7658`), off-center small egg (`0.6055`), and external light (`0.8282`) were ALL blocked in Scientific Mode (`detected=False`) and ALL analyzed cleanly in Flexible Mode.
- Multi-egg tray (`multi_egg_tray_2eggs`) accurately returned `detected_count = 2`!
- *Note on False-Positive & Domain Risk:* Lowering detection confidence to `0.15` without a dark-room pre-gate increases susceptibility to false-positive egg boxes on textured round non-egg objects in cluttered real rooms (even though blank white, uniform noise, and dark scenes produced `0/3` false positives here) and detects eggs lacking transmitted candling light (`highres_external_light_no_candling`, `0.8282` conf), which cannot physically reveal internal embryonic structures.

---

## 7. Automated Regression & Real Browser Verification
- **`.\.venv\Scripts\python.exe -m pytest -v`:** **62 passed, 0 failed** in `29.15s` (including 7 new tests in [test_flexible_inference.py](file:///c:/Projects/Candle/tests/test_flexible_inference.py)).
- **`.\.venv\Scripts\python.exe -m pip check`:** `No broken requirements found.`
- **Frontend Build (`cd frontend; npm.cmd run build`):** Passed cleanly in `4.06s`.
- **Playwright Real Chrome QA (`uvicorn api.main:app --port 8008`, `CANDLE_MOCK=0`):**
  - Verified Settings mode selector, threshold slider (`50%`), Reset to Defaults (`15%`), optional `Show Camera Guide` toggle (default off), bright cluttered off-center egg detection (`Infertile`, `High confidence`, collapsible Quality Warnings / Technical Details / Scientific Limitations), History & Analytics provisional vs accepted labels, live Gemini scan explanation of multi-egg scan (`Egg #1`, `88.1%`), Arabic RTL query (`"لازم أصورها في الضلمة؟"`), and `console_errors: []`, `page_errors: []`.

---

## 8. Remaining Limitations
1. Because the underlying YOLO training dataset lacks real-world uncandled bright-room eggs, commercial table eggs, and ground-truth labels with recorded incubation day (`0–21`), Flexible Mode improves usability and prediction visibility—NOT verified biological fertility accuracy under non-candling lighting.
2. Independent poultry-expert biological confirmation of `0=Infertile, 1=Fertile` remains pending (`MAPPING_VERIFIED = False`).
3. Ordinary external photos without transmitted candling light do not show internal embryo/vessel anatomy, regardless of detector confidence.
