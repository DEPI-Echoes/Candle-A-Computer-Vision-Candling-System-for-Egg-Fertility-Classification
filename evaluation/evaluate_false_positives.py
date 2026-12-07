"""Evaluate detection thresholds [0.15, 0.25, 0.40, 0.50, 0.60, 0.70] on positives and hard negatives.

Run:
    python -m evaluation.evaluate_false_positives
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from src.config import PROJECT_ROOT
from src.pipeline.inference import EggDetector, deduplicate_detections
from src.pipeline.service import run_prediction
from src.serving_config import WEIGHTS_PATH

OUT_PATH = PROJECT_ROOT / "evaluation" / "results" / "model" / "false_positive_eval.json"
ZIP_PATH = PROJECT_ROOT / "data" / "datasets_clean.zip"
THRESHOLDS = [0.15, 0.25, 0.40, 0.50, 0.60, 0.70]


def _encode(bgr: np.ndarray, q: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def build_hard_negatives() -> List[Dict[str, Any]]:
    """Construct diverse hard-negative scenes containing zero eggs."""
    rng = np.random.default_rng(7)
    negatives: List[Dict[str, Any]] = []

    # 1. Human fingers & hand against indoor background
    fingers = np.full((480, 640, 3), (185, 190, 195), np.uint8)
    for x in (200, 260, 320, 380):
        cv2.ellipse(fingers, (x, 220), (26, 95), 5, 0, 360, (145, 175, 225), -1)
    cv2.rectangle(fingers, (170, 290), (420, 460), (140, 170, 220), -1)
    negatives.append({"name": "hard_neg_hands_fingers", "bytes": _encode(fingers)})

    # 2. Smartphone lying on table + warm lamp reflection
    phone = np.full((480, 640, 3), (165, 160, 155), np.uint8)
    cv2.rectangle(phone, (210, 90), (430, 410), (35, 38, 42), -1)
    cv2.rectangle(phone, (225, 110), (415, 390), (70, 95, 140), -1)
    cv2.circle(phone, (320, 170), 34, (130, 180, 235), -1)
    negatives.append({"name": "hard_neg_smartphone", "bytes": _encode(phone)})

    # 3. Oval face-like portrait in room
    face = np.full((480, 640, 3), (175, 180, 185), np.uint8)
    cv2.ellipse(face, (320, 210), (75, 105), 0, 0, 360, (145, 175, 215), -1)
    cv2.circle(face, (295, 190), 8, (40, 40, 40), -1)
    cv2.circle(face, (345, 190), 8, (40, 40, 40), -1)
    cv2.ellipse(face, (320, 245), (22, 10), 0, 0, 360, (110, 110, 180), -1)
    negatives.append({"name": "hard_neg_face_portrait", "bytes": _encode(face)})

    # 4. Orange & lemon fruit (yellow/orange smooth ovals)
    fruit = np.full((480, 640, 3), (140, 155, 145), np.uint8)
    cv2.ellipse(fruit, (220, 240), (75, 78), 10, 0, 360, (30, 150, 245), -1)
    cv2.ellipse(fruit, (430, 240), (65, 90), -25, 0, 360, (40, 220, 240), -1)
    negatives.append({"name": "hard_neg_fruit_orange_lemon", "bytes": _encode(fruit)})

    # 5. Smooth oval stone / lightbulb props on dark desk
    ovals = np.full((480, 640, 3), (35, 38, 45), np.uint8)
    cv2.ellipse(ovals, (210, 240), (68, 92), 15, 0, 360, (210, 215, 225), -1)
    cv2.ellipse(ovals, (440, 240), (70, 95), -10, 0, 360, (195, 220, 250), -1)
    negatives.append({"name": "hard_neg_oval_objects_dark_bg", "bytes": _encode(ovals)})

    # 6. Direct flashlight / LED light source without egg
    light = np.full((480, 640, 3), 12, np.uint8)
    cv2.circle(light, (320, 240), 90, (160, 220, 255), -1)
    cv2.circle(light, (320, 240), 45, (255, 255, 255), -1)
    light = cv2.GaussianBlur(light, (25, 25), 8.0)
    negatives.append({"name": "hard_neg_flashlight_source", "bytes": _encode(light)})

    # 7. Empty molded cardboard egg tray (cups without eggs)
    tray = np.full((480, 640, 3), (125, 135, 145), np.uint8)
    for r in range(3):
        for c in range(4):
            cx, cy = 110 + c * 140, 100 + r * 140
            cv2.circle(tray, (cx, cy), 48, (90, 100, 110), -1)
            cv2.circle(tray, (cx, cy), 34, (70, 78, 86), 3)
    negatives.append({"name": "hard_neg_empty_egg_tray", "bytes": _encode(tray)})

    # 8. Noisy empty room scene
    noisy = rng.integers(80, 200, size=(480, 640, 3), dtype=np.uint8)
    negatives.append({"name": "hard_neg_empty_noisy_scene", "bytes": _encode(noisy)})

    # 9. Blank bright white wall
    negatives.append({"name": "hard_neg_blank_white_wall", "bytes": _encode(np.full((480, 640, 3), 235, np.uint8))})

    # 10. Dark blank frame
    negatives.append({"name": "hard_neg_dark_blank", "bytes": _encode(np.zeros((480, 640, 3), np.uint8))})

    return negatives


def build_positives(zip_path: Path) -> List[Dict[str, Any]]:
    """50 real annotated validation eggs + bright/cluttered positive egg scenes."""
    positives: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        val_imgs = sorted(n for n in zf.namelist() if n.startswith("datasets_clean/val/images/") and n.endswith(".jpg"))[:50]
        for idx, entry in enumerate(val_imgs):
            raw_bytes = zf.read(entry)
            positives.append({"name": f"val_{idx:02d}_{Path(entry).name}", "bytes": raw_bytes})
            if idx == 0:
                egg0 = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            elif idx == 5:
                egg1 = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)

    # Unconstrained positive #51: Bright room + hand clutter + off-center egg
    bright_clutter = np.full((600, 800, 3), (210, 215, 220), np.uint8)
    cv2.rectangle(bright_clutter, (40, 230), (240, 560), (145, 175, 220), -1)
    bright_clutter[90:310, 440:660] = cv2.resize(egg1, (220, 220))
    positives.append({"name": "unconstrained_bright_clutter_egg", "bytes": _encode(bright_clutter)})

    # Unconstrained positive #52: Off-center small egg on indoor backdrop
    small_oc = np.full((640, 640, 3), (185, 190, 195), np.uint8)
    small_oc[30:190, 30:190] = cv2.resize(egg0, (160, 160))
    positives.append({"name": "unconstrained_off_center_small_egg", "bytes": _encode(small_oc)})

    return positives


def evaluate() -> Dict[str, Any]:
    det = EggDetector(WEIGHTS_PATH, force_mock=False)
    if det.mock:
        raise RuntimeError("Real weights/best.pt required.")

    positives = build_positives(ZIP_PATH)
    negatives = build_hard_negatives()

    # Decode once for fast, reproducible latency timing
    pos_imgs = [(p["name"], cv2.imdecode(np.frombuffer(p["bytes"], np.uint8), cv2.IMREAD_COLOR)) for p in positives]
    neg_imgs = [(n["name"], cv2.imdecode(np.frombuffer(n["bytes"], np.uint8), cv2.IMREAD_COLOR)) for n in negatives]

    # Audit duplicate suppression before vs after deduplicate_detections on positives
    raw_box_counts = 0
    dedup_suppressed_total = 0
    for _, bgr in pos_imgs:
        resized = cv2.resize(bgr, (det.img_size, det.img_size), interpolation=cv2.INTER_LINEAR)
        res_no_agn = det.model.predict(resized, imgsz=det.img_size, conf=0.15, iou=0.45, agnostic_nms=False, verbose=False)[0]
        raw_n = len(res_no_agn.boxes) if res_no_agn.boxes is not None else 0
        raw_box_counts += raw_n
        kept = det.predict_all(bgr, conf_override=0.15, iou_override=0.45)
        if raw_n > len(kept):
            dedup_suppressed_total += (raw_n - len(kept))

    sweep: List[Dict[str, Any]] = []
    for thr in THRESHOLDS:
        tp = 0
        fn = 0
        fp_images = 0
        fp_boxes = 0
        lats: List[float] = []
        fp_details: List[Dict[str, Any]] = []

        for _, bgr in pos_imgs:
            t0 = time.perf_counter()
            dets = det.predict_all(bgr, conf_override=thr)
            lats.append((time.perf_counter() - t0) * 1000)
            if dets:
                tp += 1
            else:
                fn += 1

        for name, bgr in neg_imgs:
            t0 = time.perf_counter()
            dets = det.predict_all(bgr, conf_override=thr)
            lats.append((time.perf_counter() - t0) * 1000)
            if dets:
                fp_images += 1
                fp_boxes += len(dets)
                fp_details.append(
                    {
                        "name": name,
                        "boxes": len(dets),
                        "top_conf": round(dets[0].confidence, 4),
                        "top_label": dets[0].label,
                    }
                )

        recall = tp / max(len(pos_imgs), 1)
        precision = tp / max(tp + fp_images, 1)
        fp_rate = fp_images / max(len(neg_imgs), 1)

        sweep.append(
            {
                "threshold": thr,
                "positives_total": len(pos_imgs),
                "hard_negatives_total": len(neg_imgs),
                "true_positives": tp,
                "missed_detections": fn,
                "false_positive_images": fp_images,
                "false_positive_boxes": fp_boxes,
                "egg_recall": round(recall, 4),
                "image_precision": round(precision, 4),
                "false_positive_rate": round(fp_rate, 4),
                "mean_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
                "false_positive_examples": fp_details,
            }
        )

    # Also test Single vs Multiple egg mode on finger+phone+egg composite (synthetic repro)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        val_imgs = sorted(n for n in zf.namelist() if n.startswith("datasets_clean/val/images/") and n.endswith(".jpg"))
        sample_egg = cv2.imdecode(np.frombuffer(zf.read(val_imgs[0]), np.uint8), cv2.IMREAD_COLOR)
    repro = np.full((480, 640, 3), (175, 180, 185), np.uint8)
    cv2.ellipse(repro, (150, 250), (35, 110), 10, 0, 360, (140, 170, 220), -1)  # finger-like oval
    cv2.rectangle(repro, (45, 290), (205, 450), (38, 40, 44), -1)               # smartphone corner
    repro[110:350, 310:550] = cv2.resize(sample_egg, (240, 240))
    repro_bytes = _encode(repro)
    single_res = run_prediction(det, repro_bytes, analysis_mode="flexible", egg_scan_mode="single", conf_threshold=0.50)
    multi_res = run_prediction(det, repro_bytes, analysis_mode="flexible", egg_scan_mode="multiple", conf_threshold=0.50)
    debug_res = run_prediction(det, repro_bytes, analysis_mode="debug", egg_scan_mode="single", conf_threshold=0.50)

    report = {
        "checkpoint_sha256": det.weights_sha256,
        "model_version": det.model_version,
        "nms_duplicate_audit_at_0_15": {
            "positives_tested": len(pos_imgs),
            "raw_boxes_without_agnostic_nms": raw_box_counts,
            "duplicate_boxes_suppressed_by_agnostic_nms_and_iou": dedup_suppressed_total,
        },
        "threshold_sweep": sweep,
        "single_vs_multiple_vs_debug_repro": {
            "single_detected_count": single_res["detected_count"],
            "single_top_conf": single_res["confidence"],
            "multiple_detected_count": multi_res["detected_count"],
            "debug_low_conf_candidates": debug_res["debug_telemetry"]["low_confidence_candidates"],
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate()
    print(json.dumps(rep, indent=2))
