"""Evaluate Flexible Mode vs Scientific Mode on real-world and unconstrained egg scenes, plus preprocessing comparison.

Run:
    python -m evaluation.evaluate_flexible_inference
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

from src.config import PROJECT_ROOT
from src.pipeline.inference import EggDetector
from src.pipeline.service import run_multiframe_prediction, run_prediction
from src.serving_config import WEIGHTS_PATH

OUT_PATH = PROJECT_ROOT / "evaluation" / "results" / "model" / "flexible_inference_eval.json"
ZIP_PATH = PROJECT_ROOT / "data" / "datasets_clean.zip"


def _encode(bgr: np.ndarray, q: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def _letterbox(bgr: np.ndarray, size: int = 640) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def build_test_scenarios(zip_path: Path) -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        imgs = sorted(n for n in zf.namelist() if n.startswith("datasets_clean/test/images/") and n.endswith(".jpg"))
        raw0 = cv2.imdecode(np.frombuffer(zf.read(imgs[0]), np.uint8), cv2.IMREAD_COLOR)
        raw1 = None
        for n in imgs[:25]:
            lbl = n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            gt = int(zf.read(lbl).decode().strip().splitlines()[0].split()[0])
            if gt == 1:
                raw1 = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                break
        if raw1 is None:
            raw1 = raw0

    h, w = raw1.shape[:2]
    # 1. Dark candling egg (reference)
    scenarios.append({"name": "dark_candled_egg", "has_egg": True, "bytes": _encode(raw1)})

    # 2. Bright indoor background + egg paste
    bright_room = np.full((600, 800, 3), (210, 215, 220), np.uint8)
    egg_crop = cv2.resize(raw1, (220, 220))
    bright_room[180:400, 290:510] = egg_crop
    scenarios.append({"name": "bright_room_with_egg", "has_egg": True, "bytes": _encode(bright_room)})

    # 3. Normal indoor lighting + hand/object clutter next to egg
    clutter = np.full((600, 800, 3), (155, 165, 170), np.uint8)
    cv2.rectangle(clutter, (40, 220), (260, 560), (140, 175, 215), -1)  # hand-like skin region
    cv2.rectangle(clutter, (580, 60), (750, 380), (45, 50, 60), -1)     # phone/flashlight prop
    clutter[180:400, 270:490] = egg_crop
    scenarios.append({"name": "hand_and_phone_clutter_with_egg", "has_egg": True, "bytes": _encode(clutter)})

    # 4. Off-center top-left egg + small scale
    off_center = np.full((640, 640, 3), (185, 190, 195), np.uint8)
    small_egg = cv2.resize(raw1, (140, 140))
    off_center[25:165, 25:165] = small_egg
    scenarios.append({"name": "off_center_small_egg", "has_egg": True, "bytes": _encode(off_center)})

    # 5. Rotated diagonal egg
    m_rot = cv2.getRotationMatrix2D((w // 2, h // 2), 38, 0.9)
    rotated = cv2.warpAffine(raw1, m_rot, (w, h), borderValue=(160, 165, 170))
    scenarios.append({"name": "diagonal_rotated_egg", "has_egg": True, "bytes": _encode(rotated)})

    # 6. Multi-egg carton/tray composite (2 eggs side by side)
    tray = np.full((480, 720, 3), (140, 130, 120), np.uint8)
    e0 = cv2.resize(raw0, (240, 240))
    e1 = cv2.resize(raw1, (240, 240))
    tray[120:360, 80:320] = e0
    tray[120:360, 400:640] = e1
    scenarios.append({"name": "multi_egg_tray_2eggs", "has_egg": True, "bytes": _encode(tray)})

    # 7. Low-res blurry webcam image + egg
    low_blur = cv2.GaussianBlur(cv2.resize(raw1, (200, 160)), (7, 7), 1.5)
    scenarios.append({"name": "low_res_blurry_webcam_egg", "has_egg": True, "bytes": _encode(low_blur, q=65)})

    # 8. High-resolution unincubated/untransmitted table-egg shape (external light)
    ext = np.full((1200, 1600, 3), (200, 200, 195), np.uint8)
    cv2.ellipse(ext, (800, 600), (190, 250), 0, 0, 360, (195, 215, 235), -1)
    scenarios.append({"name": "highres_external_light_no_candling", "has_egg": True, "bytes": _encode(ext)})

    # 9-11. No-egg scenes (false-positive check)
    blank_white = np.full((480, 640, 3), 235, np.uint8)
    noisy_room = np.random.default_rng(42).integers(90, 200, size=(480, 640, 3), dtype=np.uint8)
    dark_blank = np.zeros((480, 640, 3), np.uint8)
    scenarios.append({"name": "no_egg_blank_white_wall", "has_egg": False, "bytes": _encode(blank_white)})
    scenarios.append({"name": "no_egg_noisy_indoor_scene", "has_egg": False, "bytes": _encode(noisy_room)})
    scenarios.append({"name": "no_egg_dark_blank", "has_egg": False, "bytes": _encode(dark_blank)})
    return scenarios


def compare_stretch_vs_letterbox(detector: EggDetector) -> Dict[str, Any]:
    """Compare verified 640x640 stretch-resize vs 640x640 letterbox on 50 val images."""
    stretch_agree, letterbox_agree, count = 0, 0, 0
    with zipfile.ZipFile(ZIP_PATH) as zf:
        val_imgs = sorted(n for n in zf.namelist() if n.startswith("datasets_clean/val/images/") and n.endswith(".jpg"))[:50]
        for entry in val_imgs:
            lbl = entry.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            gt = int(zf.read(lbl).decode().strip().splitlines()[0].split()[0])
            bgr = cv2.imdecode(np.frombuffer(zf.read(entry), np.uint8), cv2.IMREAD_COLOR)
            d_stretch = detector.predict(bgr, conf_override=0.25)
            d_letter = detector.predict(_letterbox(bgr, 640), conf_override=0.25)
            if d_stretch and d_stretch.class_id == gt:
                stretch_agree += 1
            if d_letter and d_letter.class_id == gt:
                letterbox_agree += 1
            count += 1
    return {
        "val_images_checked": count,
        "stretch_raw_id_agreement": round(stretch_agree / max(count, 1), 4),
        "letterbox_raw_id_agreement": round(letterbox_agree / max(count, 1), 4),
        "note": "Training used stretch-resize 640x640 RGB; preserve stretch-resize in serving.",
    }


def evaluate() -> Dict[str, Any]:
    det = EggDetector(WEIGHTS_PATH, force_mock=False)
    if det.mock:
        raise RuntimeError("Real weights/best.pt required.")

    scenarios = build_test_scenarios(ZIP_PATH)
    per_mode: Dict[str, List[Dict[str, Any]]] = {"scientific": [], "flexible": []}
    for mode in ("scientific", "flexible"):
        for sc in scenarios:
            res = run_prediction(det, sc["bytes"], analysis_mode=mode)
            per_mode[mode].append(
                {
                    "scenario": sc["name"],
                    "has_egg": sc["has_egg"],
                    "detected": res["detected"],
                    "detected_count": res["detected_count"],
                    "prediction": res["prediction"],
                    "confidence": res["confidence"],
                    "confidence_level": res["confidence_level"],
                    "decision_status": res["decision_status"],
                    "decision_accepted": res["decision_accepted"],
                    "quality_status": res["quality_status"],
                    "inference_ms": res["inference_ms"],
                }
            )

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        egg_rows = [r for r in rows if r["has_egg"]]
        no_egg_rows = [r for r in rows if not r["has_egg"]]
        confs = [r["confidence"] for r in egg_rows if r["detected"] and r["confidence"] is not None]
        lats = [r["inference_ms"] for r in rows]
        return {
            "egg_scenarios": len(egg_rows),
            "detection_rate": round(sum(1 for r in egg_rows if r["detected"]) / max(len(egg_rows), 1), 4),
            "prediction_display_rate": round(sum(1 for r in egg_rows if r["prediction"] is not None) / max(len(egg_rows), 1), 4),
            "scientific_acceptance_rate": round(sum(1 for r in egg_rows if r["decision_accepted"]) / max(len(egg_rows), 1), 4),
            "no_egg_scenarios": len(no_egg_rows),
            "false_positive_rate_on_no_egg": round(sum(1 for r in no_egg_rows if r["detected"]) / max(len(no_egg_rows), 1), 4),
            "mean_confidence_detected": round(sum(confs) / len(confs), 4) if confs else None,
            "mean_latency_ms": round(sum(lats) / max(len(lats), 1), 2),
        }

    # Test 2-of-3 multi-frame disagreement in Flexible vs Scientific
    bright_bytes = next(s["bytes"] for s in scenarios if s["name"] == "bright_room_with_egg")
    dark_bytes = next(s["bytes"] for s in scenarios if s["name"] == "no_egg_dark_blank")
    mf_flex = run_multiframe_prediction(det, [bright_bytes, bright_bytes, dark_bytes], analysis_mode="flexible")
    mf_sci = run_multiframe_prediction(det, [bright_bytes, bright_bytes, dark_bytes], analysis_mode="scientific")

    report = {
        "checkpoint_sha256": det.weights_sha256,
        "model_version": det.model_version,
        "summary_comparison": {
            "scientific_mode": _agg(per_mode["scientific"]),
            "flexible_mode": _agg(per_mode["flexible"]),
        },
        "multiframe_partial_agreement_test": {
            "flexible": {
                "prediction": mf_flex.get("prediction"),
                "confidence": mf_flex.get("confidence"),
                "agreement_ratio": mf_flex.get("multiframe", {}).get("agreement_ratio"),
                "majority_prediction": mf_flex.get("multiframe", {}).get("majority_prediction"),
                "contradictory": mf_flex.get("multiframe", {}).get("contradictory"),
            },
            "scientific": {
                "prediction": mf_sci.get("prediction"),
                "confidence": mf_sci.get("confidence"),
                "decision_status": mf_sci.get("decision_status"),
            },
        },
        "preprocessing_comparison": compare_stretch_vs_letterbox(det),
        "scenario_details": per_mode,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate()
    print(json.dumps({k: v for k, v in rep.items() if k != "scenario_details"}, indent=2))
