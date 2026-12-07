"""Calibrate acceptance confidence threshold and ROI image-quality distributions on datasets_clean/val.

Runs accuracy-vs-coverage analysis across candidate confidence thresholds
[0.25, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95] on the validation split in
data/datasets_clean.zip (avoiding tuning on the test split) and records ROI quality percentiles.

Run:
    python -m evaluation.calibrate_thresholds
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from src.config import PROJECT_ROOT
from src.explainability.image_quality import assess_image_quality
from src.pipeline.inference import EggDetector
from src.serving_config import WEIGHTS_PATH

ZIP_PATH = PROJECT_ROOT / "data" / "datasets_clean.zip"
OUT_PATH = PROJECT_ROOT / "evaluation" / "results" / "model" / "threshold_calibration.json"


def run_calibration() -> Dict[str, Any]:
    detector = EggDetector(WEIGHTS_PATH, force_mock=False)
    if detector.mock:
        raise RuntimeError("Real weights/best.pt required for threshold calibration.")

    records: List[Dict[str, Any]] = []
    with zipfile.ZipFile(ZIP_PATH) as zf:
        all_names = zf.namelist()
        test_imgs = sorted(n for n in all_names if n.startswith("datasets_clean/val/images/") and not n.endswith("/"))
        for img_entry in test_imgs:
            stem = Path(img_entry).stem
            lbl_entry = f"datasets_clean/val/labels/{stem}.txt"
            gt_raw = int(zf.read(lbl_entry).decode("utf-8").strip().splitlines()[0].split()[0])
            bgr = cv2.imdecode(np.frombuffer(zf.read(img_entry), np.uint8), cv2.IMREAD_COLOR)
            det = detector.predict(bgr)
            iq = assess_image_quality(bgr, box_xyxy=det.box_xyxy if det else None)
            records.append(
                {
                    "file": Path(img_entry).name,
                    "gt_raw_id": gt_raw,
                    "detected": det is not None,
                    "pred_raw_id": det.class_id if det else None,
                    "confidence": float(det.confidence) if det else 0.0,
                    "correct_raw": (det is not None and det.class_id == gt_raw),
                    "quality_status": iq["status"],
                    "quality_issues": iq["issues"],
                    "roi_overexposed": iq["roi_overexposed_fraction"],
                    "roi_saturated": iq["roi_saturated_fraction"],
                    "bg_interference": iq["background_interference_fraction"],
                    "bbox_area_ratio": iq["bbox_area_ratio"],
                }
            )

    thresholds = [0.25, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    curve = []
    n = len(records)
    for thr in thresholds:
        accepted = [r for r in records if r["detected"] and r["confidence"] >= thr]
        inconclusive = [r for r in records if r["detected"] and r["confidence"] < thr]
        missed = [r for r in records if not r["detected"]]
        acc_correct = sum(1 for r in accepted if r["correct_raw"])
        curve.append(
            {
                "threshold": thr,
                "accepted_count": len(accepted),
                "inconclusive_count": len(inconclusive),
                "no_detection_count": len(missed),
                "coverage": round(len(accepted) / max(n, 1), 4),
                "accepted_raw_id_accuracy": round(acc_correct / len(accepted), 4) if accepted else None,
                "accepted_errors": len(accepted) - acc_correct,
            }
        )

    q_counts = {
        "good": sum(1 for r in records if r["quality_status"] == "good"),
        "warning": sum(1 for r in records if r["quality_status"] == "warning"),
        "poor": sum(1 for r in records if r["quality_status"] == "poor"),
    }

    confs = [r["confidence"] for r in records if r["detected"]]
    sorted_confs = sorted(confs)
    report = {
        "dataset": "data/datasets_clean.zip (val split)",
        "split": "val",
        "checkpoint_sha256": detector.weights_sha256,
        "model_version": detector.model_version,
        "total_images": n,
        "confidence_summary": {
            "count": len(confs),
            "min": round(min(confs), 4) if confs else None,
            "median": round(sorted_confs[len(sorted_confs) // 2], 4) if confs else None,
            "mean": round(sum(confs) / len(confs), 4) if confs else None,
            "max": round(max(confs), 4) if confs else None,
        },
        "note": (
            "Raw class-ID accuracy-vs-coverage on the internal cleaned validation split (val). "
            "Because real-world domain shift (household cameras, ambient light, varied shells/stages) lowers confidence "
            "and biological mapping awaits independent poultry-expert validation, threshold=0.80 is retained as an initial "
            "conservative acceptance gate subject to real-world validation."
        ),
        "accuracy_vs_coverage": curve,
        "quality_status_distribution": q_counts,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_calibration(), indent=2))
