"""Evaluate weights/best.pt on the compatible cleaned test split (data/datasets_clean.zip).

Records checkpoint SHA-256, hardware info, Ultralytics validation metrics (mAP50,
mAP50-95, Precision, Recall), per-image confusion matrix on raw class IDs (0/1),
confidence distribution, inference latency, and train/test stem overlap.

Run:
    python -m evaluation.evaluate_model
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from src.config import PROJECT_ROOT
from src.serving_config import CLASS_NAMES as SERVING_CLASS_NAMES, CONF_THRESHOLD, IMG_SIZE, WEIGHTS_PATH

ZIP_PATH = PROJECT_ROOT / "data" / "datasets_clean.zip"
OUT_PATH = PROJECT_ROOT / "evaluation" / "results" / "model" / "eval_report.json"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _base_stem(filename: str) -> str:
    stem = Path(filename).stem
    if "_jpg_rf_" in stem:
        return stem.split("_jpg_rf_")[0]
    if ".rf." in stem:
        return stem.split(".rf.")[0]
    return stem


def evaluate() -> Dict[str, Any]:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {WEIGHTS_PATH}")
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {ZIP_PATH}")

    ckpt_sha256 = file_sha256(WEIGHTS_PATH)
    model = YOLO(str(WEIGHTS_PATH))
    ckpt = getattr(model, "ckpt", None) or {}
    train_args = ckpt.get("train_args") if isinstance(ckpt, dict) else {}

    with zipfile.ZipFile(ZIP_PATH) as zf:
        all_names = zf.namelist()
        train_imgs = [n for n in all_names if n.startswith("datasets_clean/train/images/") and not n.endswith("/")]
        val_imgs = [n for n in all_names if n.startswith("datasets_clean/val/images/") and not n.endswith("/")]
        test_imgs = sorted(n for n in all_names if n.startswith("datasets_clean/test/images/") and not n.endswith("/"))
        test_lbls = sorted(n for n in all_names if n.startswith("datasets_clean/test/labels/") and n.endswith(".txt"))

        train_bases = {_base_stem(n) for n in train_imgs}
        val_bases = {_base_stem(n) for n in val_imgs}
        test_bases = {_base_stem(n) for n in test_imgs}

        with tempfile.TemporaryDirectory(prefix="candle_eval_") as tmpdir:
            tmp = Path(tmpdir)
            img_dir = tmp / "test" / "images"
            lbl_dir = tmp / "test" / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for entry in test_imgs:
                (img_dir / Path(entry).name).write_bytes(zf.read(entry))
            for entry in test_lbls:
                (lbl_dir / Path(entry).name).write_bytes(zf.read(entry))

            yaml_path = tmp / "eval_data.yaml"
            yaml_path.write_text(
                f"path: {tmp.as_posix()}\n"
                "train: test/images\n"
                "val: test/images\n"
                "test: test/images\n"
                "nc: 2\n"
                "names: ['raw_class_0', 'raw_class_1']\n",
                encoding="utf-8",
            )

            # 1. Standard Ultralytics detection metrics on test split
            val_res = model.val(
                data=str(yaml_path),
                split="test",
                imgsz=IMG_SIZE,
                conf=CONF_THRESHOLD,
                iou=0.50,
                device="cpu",
                verbose=False,
                plots=False,
            )

            # 2. Per-image single-egg classification confusion & latency
            # Warm-up once
            model.predict(np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8), imgsz=IMG_SIZE, conf=CONF_THRESHOLD, verbose=False)

            cm = {"0": {"0": 0, "1": 0, "missed": 0}, "1": {"0": 0, "1": 0, "missed": 0}}
            confs: List[float] = []
            latencies_ms: List[float] = []
            false_positives: List[Dict[str, Any]] = []
            false_negatives: List[Dict[str, Any]] = []
            detection_failures: List[str] = []

            for img_path in sorted(img_dir.iterdir()):
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                gt_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                gt_cls = int(gt_lines[0].split()[0])

                bgr = cv2.imread(str(img_path))
                resized = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
                t0 = time.perf_counter()
                pred = model.predict(resized, imgsz=IMG_SIZE, conf=CONF_THRESHOLD, verbose=False)[0]
                latencies_ms.append((time.perf_counter() - t0) * 1000)

                if pred.boxes is None or len(pred.boxes) == 0:
                    cm[str(gt_cls)]["missed"] += 1
                    detection_failures.append(img_path.name)
                    continue

                best_i = int(pred.boxes.conf.argmax())
                pred_cls = int(pred.boxes.cls[best_i])
                conf = float(pred.boxes.conf[best_i])
                confs.append(conf)
                cm[str(gt_cls)][str(pred_cls)] += 1

                if gt_cls != pred_cls:
                    rec = {"file": img_path.name, "gt_raw_id": gt_cls, "pred_raw_id": pred_cls, "confidence": round(conf, 4)}
                    if pred_cls == 1:
                        false_positives.append(rec)
                    else:
                        false_negatives.append(rec)

    box = getattr(val_res, "box", None)
    mp = float(getattr(box, "mp", 0.0)) if box is not None else 0.0
    mr = float(getattr(box, "mr", 0.0)) if box is not None else 0.0
    map50 = float(getattr(box, "map50", 0.0)) if box is not None else 0.0
    map50_95 = float(getattr(box, "map", 0.0)) if box is not None else 0.0
    f1 = (2 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0

    per_class = {}
    if box is not None and hasattr(box, "p") and hasattr(box, "r"):
        for cid in range(min(2, len(box.p))):
            p_c = float(box.p[cid])
            r_c = float(box.r[cid])
            f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
            per_class[f"raw_class_{cid}"] = {
                "raw_class_id": cid,
                "checkpoint_name": str(model.names.get(cid, cid)),
                "serving_name": SERVING_CLASS_NAMES[cid] if cid < len(SERVING_CLASS_NAMES) else str(cid),
                "precision": round(p_c, 4),
                "recall": round(r_c, 4),
                "f1": round(f1_c, 4),
                "ap50": round(float(box.ap50[cid]), 4) if hasattr(box, "ap50") else None,
                "ap": round(float(box.ap[cid]), 4) if hasattr(box, "ap") else None,
            }

    total_test = len(test_imgs)
    correct_raw = cm["0"]["0"] + cm["1"]["1"]
    sorted_lat = sorted(latencies_ms)
    sorted_conf = sorted(confs)

    embedded_names = {str(k): str(v) for k, v in (model.names or {}).items()}
    serving_names = {str(i): n for i, n in enumerate(SERVING_CLASS_NAMES)}
    names_match = embedded_names == serving_names
    mapping_desc = (
        f"checkpoint and serving_config both align on {serving_names} (historical data.yaml listed 0=Fertile,1=Infertile)"
        if names_match
        else f"checkpoint embeds {embedded_names} whereas serving_config uses {serving_names}"
    )

    report = {
        "schema_version": "1.1",
        "scope_warning": (
            f"Metrics below measure raw class-ID agreement on datasets_clean/test ({total_test} images). "
            f"Biological classification accuracy remains provisional until independent poultry-expert validation is completed "
            f"({mapping_desc})."
        ),
        "checkpoint": {
            "path": "weights/best.pt",
            "sha256": ckpt_sha256,
            "size_bytes": WEIGHTS_PATH.stat().st_size,
            "task": getattr(model, "task", "detect"),
            "embedded_names": embedded_names,
            "serving_names": serving_names,
            "checkpoint_date": ckpt.get("date") if isinstance(ckpt, dict) else None,
            "checkpoint_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
            "train_args": train_args,
        },
        "dataset": {
            "name": "data/datasets_clean.zip",
            "split": "test",
            "images": total_test,
            "train_test_base_stem_overlap": len(train_bases & test_bases),
            "val_test_base_stem_overlap": len(val_bases & test_bases),
            "leakage_note": (
                "Perceptual-hash deduplication (hamming=3, seed=42) produced zero exact base-stem overlap between train and test."
                if len(train_bases & test_bases) == 0
                else f"Detected {len(train_bases & test_bases)} shared base stems between train and test."
            ),
        },
        "evaluation_config": {
            "imgsz": IMG_SIZE,
            "conf": CONF_THRESHOLD,
            "iou": 0.50,
            "preprocessing": "stretch_resize_640x640",
            "device": "cpu",
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cpu_count": os.cpu_count(),
        },
        "metrics_raw_class_ids": {
            "precision": round(mp, 4),
            "recall": round(mr, 4),
            "f1": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "top1_raw_id_accuracy": round(correct_raw / max(total_test, 1), 4),
            "correct_predictions": correct_raw,
            "total_images": total_test,
            "detection_failures": len(detection_failures),
            "per_class": per_class,
        },
        "confusion_matrix_raw_ids": cm,
        "error_analysis": {
            "false_positives_raw1_for_gt0": false_positives,
            "false_negatives_raw0_for_gt1": false_negatives,
            "detection_failure_files": detection_failures,
        },
        "confidence_distribution": {
            "count": len(confs),
            "min": round(min(confs), 4) if confs else None,
            "median": round(sorted_conf[len(sorted_conf) // 2], 4) if confs else None,
            "mean": round(sum(confs) / len(confs), 4) if confs else None,
            "max": round(max(confs), 4) if confs else None,
            "below_0_60": sum(1 for c in confs if c < 0.60),
        },
        "inference_latency_ms": {
            "mean": round(sum(latencies_ms) / max(len(latencies_ms), 1), 2),
            "median": round(sorted_lat[len(sorted_lat) // 2], 2) if sorted_lat else None,
            "p95": round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], 2) if sorted_lat else None,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate()
    print(json.dumps({k: v for k, v in rep.items() if k != "error_analysis"}, indent=2, ensure_ascii=False))
