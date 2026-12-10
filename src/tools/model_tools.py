"""Deterministic read-only tools for YOLO model metadata, training config, metrics, and limitations."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.config import CLASS_NAMES as CONFIG_CLASS_NAMES, PROJECT_ROOT
from src.serving_config import (
    CLASS_NAMES as SERVING_CLASS_NAMES,
    CLASSIFIER_PATH,
    CONF_THRESHOLD,
    FORCE_MOCK,
    IMG_SIZE,
    MIN_DARK_FRAC,
    WEIGHTS_PATH,
)

MODEL_EVAL_REPORT_PATH = PROJECT_ROOT / "evaluation" / "results" / "model" / "eval_report.json"
HISTORICAL_EVAL_REPORT_PATH = PROJECT_ROOT / "evaluation" / "results" / "model" / "eval_report_historical_v3.json"

_MODEL_META_LOCK = threading.Lock()
_CACHED_META_KEY: Optional[Tuple[str, int, int]] = None
_CACHED_MODEL_META: Optional[Dict[str, Any]] = None


def _inspect_checkpoint(weights_path: Path) -> Dict[str, Any]:
    """Inspect `weights/best.pt` safely and extract hash, timestamps, names, and training metadata."""
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        return {
            "weights_exists": False,
            "weights_path": str(weights_path),
            "loaded": False,
            "error": "weights_file_missing",
        }

    stat = weights_path.stat()
    h = hashlib.sha256()
    with open(weights_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    meta: Dict[str, Any] = {
        "weights_exists": True,
        "weights_path": str(weights_path),
        "weights_size_bytes": stat.st_size,
        "weights_mtime_iso": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "weights_sha256": h.hexdigest(),
        "loaded": False,
    }
    try:
        from ultralytics import YOLO

        model = YOLO(str(weights_path))
        ckpt = getattr(model, "ckpt", None) or {}
        train_args = ckpt.get("train_args") if isinstance(ckpt, dict) else None
        if not isinstance(train_args, dict):
            train_args = {}
        train_metrics = ckpt.get("train_metrics") if isinstance(ckpt, dict) else None
        if not isinstance(train_metrics, dict):
            train_metrics = {}

        names = getattr(model, "names", None)
        if isinstance(names, dict):
            embedded_names = {int(k): str(v) for k, v in names.items()}
        elif isinstance(names, (list, tuple)):
            embedded_names = {i: str(v) for i, v in enumerate(names)}
        else:
            embedded_names = {}

        model_yaml = getattr(getattr(model, "model", None), "yaml", None) or {}
        meta.update(
            {
                "loaded": True,
                "task": getattr(model, "task", None),
                "architecture_yaml": model_yaml.get("yaml_file") if isinstance(model_yaml, dict) else None,
                "embedded_names": embedded_names,
                "num_classes": len(embedded_names) if embedded_names else None,
                "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
                "best_fitness": (
                    float(ckpt["best_fitness"])
                    if isinstance(ckpt, dict) and ckpt.get("best_fitness") is not None
                    else None
                ),
                "checkpoint_date": ckpt.get("date") if isinstance(ckpt, dict) else None,
                "ultralytics_version": ckpt.get("version") if isinstance(ckpt, dict) else None,
                "train_run_name": train_args.get("name"),
                "cls_remap": train_args.get("cls_remap"),
                "checkpoint_val_metrics": {k: float(v) for k, v in train_metrics.items() if isinstance(v, (int, float))},
                "train_args": {
                    k: train_args.get(k)
                    for k in ("model", "data", "epochs", "imgsz", "batch", "lr0", "optimizer", "seed", "patience", "cls_remap", "name")
                    if k in train_args
                },
            }
        )
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
    return meta


def get_checkpoint_metadata(weights_path: Path = WEIGHTS_PATH, refresh: bool = False) -> Dict[str, Any]:
    global _CACHED_META_KEY, _CACHED_MODEL_META
    p = Path(weights_path)
    cache_key: Optional[Tuple[str, int, int]] = None
    if p.is_file():
        st = p.stat()
        cache_key = (str(p.resolve()), st.st_mtime_ns, st.st_size)

    with _MODEL_META_LOCK:
        if (
            not refresh
            and _CACHED_MODEL_META is not None
            and cache_key is not None
            and _CACHED_META_KEY == cache_key
            and p == WEIGHTS_PATH
        ):
            return _CACHED_MODEL_META

    info = _inspect_checkpoint(weights_path)
    if p == WEIGHTS_PATH:
        with _MODEL_META_LOCK:
            _CACHED_META_KEY = cache_key
            _CACHED_MODEL_META = info
    return info


def _inspect_classifier_checkpoint(classifier_path: Path = CLASSIFIER_PATH) -> Dict[str, Any]:
    """Inspect the Stage-2 EfficientNet-B0 classifier checkpoint safely."""
    p = Path(classifier_path)
    if not p.is_file():
        return {
            "weights_exists": False,
            "weights_path": str(p),
            "loaded": False,
            "architecture": "EfficientNet-B0",
            "error": "classifier_weights_missing",
        }

    stat = p.stat()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    meta: Dict[str, Any] = {
        "weights_exists": True,
        "weights_path": str(p),
        "weights_size_bytes": stat.st_size,
        "weights_mtime_iso": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "weights_sha256": h.hexdigest(),
        "loaded": False,
        "architecture": "EfficientNet-B0",
        "preprocessing": "5% bbox pad -> BGR2RGB -> Resize(224x224) -> ToTensor -> ImageNet Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])",
    }
    try:
        import torch

        ckpt = torch.load(str(p), map_location="cpu", weights_only=True)
        classes = [str(c) for c in (ckpt.get("classes") or [])]
        meta.update(
            {
                "loaded": len(classes) >= 2,
                "classes": classes,
                "class_mapping": {i: c.capitalize() for i, c in enumerate(classes)},
                "num_classes": len(classes),
            }
        )
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
    return meta


def get_model_information(
    weights_path: Path = WEIGHTS_PATH,
    classifier_path: Path = CLASSIFIER_PATH,
) -> Dict[str, Any]:
    """Architecture, serving configuration, version hashes, and class mapping comparison for both stages."""
    ckpt = get_checkpoint_metadata(weights_path)
    clf = _inspect_classifier_checkpoint(classifier_path)
    embedded_names = ckpt.get("embedded_names", {})
    serving_names = {i: name for i, name in enumerate(SERVING_CLASS_NAMES)}
    aligned = bool(embedded_names) and (embedded_names == serving_names)
    sha = ckpt.get("weights_sha256")
    clf_sha = clf.get("weights_sha256")
    det_ver = f"{Path(weights_path).name}@{sha[:12]}" if sha else None
    clf_ver = f"{Path(classifier_path).name}@{clf_sha[:12]}" if clf_sha else None
    model_version = f"{det_ver}+{clf_ver}" if (det_ver and clf_ver) else det_ver

    mapping_note = (
        "Two-stage pipeline: Stage-1 YOLO detector (weights/best.pt, train_yolov8n_50ep_v3-2) localizes the egg "
        "bounding box; Stage-2 EfficientNet-B0 classifier (effnet_best.pt) outputs final fertility class "
        "(0=Fertile, 1=Infertile from checkpoint metadata). Note: weights/best.pt is the 2-class detector serving "
        "as Stage-1 localizer (a dedicated 1-class egg-only detector checkpoint is not present in weights/). "
        "Independent poultry-expert biological validation remains pending."
    )

    return {
        "architecture": "Two-Stage: YOLOv8n Egg Detector + EfficientNet-B0 Fertility Classifier",
        "pipeline_architecture": "Two-Stage: YOLOv8n Egg Detector + EfficientNet-B0 Fertility Classifier",
        "weights_path": str(weights_path),
        "weights_exists": ckpt.get("weights_exists", False),
        "weights_size_bytes": ckpt.get("weights_size_bytes"),
        "weights_mtime_iso": ckpt.get("weights_mtime_iso"),
        "weights_sha256": sha,
        "model_version": model_version,
        "train_run_name": ckpt.get("train_run_name"),
        "checkpoint_loaded": ckpt.get("loaded", False),
        "checkpoint_date": ckpt.get("checkpoint_date"),
        "checkpoint_epoch": ckpt.get("epoch"),
        "ultralytics_version": ckpt.get("ultralytics_version"),
        "task": ckpt.get("task", "detect"),
        "num_classes": clf.get("num_classes") or ckpt.get("num_classes", len(SERVING_CLASS_NAMES)),
        "input_image_size": IMG_SIZE,
        "preprocessing": "Stage-1: Stretch-resize 640x640 | Stage-2: 5% padded egg ROI crop resized to 224x224 RGB (ImageNet norm)",
        "confidence_threshold": CONF_THRESHOLD,
        "min_dark_fraction_gate": MIN_DARK_FRAC,
        "force_mock": FORCE_MOCK,
        "embedded_checkpoint_names": embedded_names,
        "serving_class_names": clf.get("class_mapping") or serving_names,
        "dataset_config_class_names": {i: name for i, name in enumerate(CONFIG_CLASS_NAMES)},
        "class_mapping_aligned_with_checkpoint": aligned,
        "class_mapping_verified_by_expert": False,
        "class_mapping_note": mapping_note,
        "checkpoint_error": ckpt.get("error"),
        "detector": {
            "architecture": "YOLOv8n (Ultralytics object detector)",
            "weights_path": str(weights_path),
            "weights_exists": ckpt.get("weights_exists", False),
            "weights_size_bytes": ckpt.get("weights_size_bytes"),
            "weights_sha256": sha,
            "model_version": det_ver,
            "loaded": ckpt.get("loaded", False),
            "task": ckpt.get("task", "detect"),
            "embedded_names": embedded_names,
            "train_run_name": ckpt.get("train_run_name"),
            "input_size": f"{IMG_SIZE}x{IMG_SIZE} RGB (stretch-resize)",
            "dedicated_egg_only_detector": False,
            "note": "Legacy 2-class YOLOv8n checkpoint acting as Stage-1 egg localizer; its class labels are ignored in final fertility output.",
        },
        "classifier": {
            "architecture": clf.get("architecture", "EfficientNet-B0"),
            "weights_path": clf.get("weights_path"),
            "weights_exists": clf.get("weights_exists", False),
            "weights_size_bytes": clf.get("weights_size_bytes"),
            "weights_sha256": clf_sha,
            "model_version": clf_ver,
            "loaded": clf.get("loaded", False),
            "classes": clf.get("classes", []),
            "class_mapping": clf.get("class_mapping", {0: "Fertile", 1: "Infertile"}),
            "preprocessing": clf.get("preprocessing"),
            "error": clf.get("error"),
        },
    }


def get_training_configuration(weights_path: Path = WEIGHTS_PATH) -> Dict[str, Any]:
    """Training parameters verified from checkpoint metadata and project documentation."""
    ckpt = get_checkpoint_metadata(weights_path)
    train_args = ckpt.get("train_args") or {}
    epochs_cfg = train_args.get("epochs")
    best_ep = ckpt.get("epoch")
    run_name = ckpt.get("train_run_name") or train_args.get("name")
    summary_parts = [
        f"YOLOv8n ({run_name or 'checkpoint'})",
        f"{train_args.get('imgsz', IMG_SIZE)}x{train_args.get('imgsz', IMG_SIZE)} RGB",
    ]
    if epochs_cfg is not None:
        summary_parts.append(f"configured epochs={epochs_cfg}" + (f" (best epoch={best_ep})" if best_ep is not None else ""))
    if train_args.get("optimizer"):
        summary_parts.append(f"optimizer={train_args['optimizer']}, batch={train_args.get('batch')}")

    return {
        "checkpoint_loaded": ckpt.get("loaded", False),
        "checkpoint_date": ckpt.get("checkpoint_date"),
        "ultralytics_version": ckpt.get("ultralytics_version"),
        "checkpoint_epoch": best_ep,
        "train_run_name": run_name,
        "cls_remap": ckpt.get("cls_remap"),
        "checkpoint_val_metrics": ckpt.get("checkpoint_val_metrics") or {},
        "train_args": train_args,
        "documented_summary": ", ".join(summary_parts) + ".",
        "training_dataset_provenance_verified": bool(train_args.get("data")),
        "training_data_arg": train_args.get("data"),
        "provenance_note": (
            "Detector train_args['data'] points to the recorded YOLO training YAML path. "
            "Stage-2 EfficientNet-B0 classifier was trained via src/data/training.py (20 epochs, AdamW lr=1e-4, "
            "CosineAnnealingLR, class-weighted CrossEntropyLoss, 224x224 RGB crops with 5% padding)."
        ),
        "classifier_training": {
            "architecture": "EfficientNet-B0 (torchvision, ImageNet pretrained backbone)",
            "epochs": 20,
            "batch_size": 32,
            "optimizer": "AdamW (lr=1e-4, weight_decay=1e-4)",
            "scheduler": "CosineAnnealingLR (T_max=20)",
            "loss": "Class-weighted CrossEntropyLoss",
            "input_size": "224x224 RGB",
            "source_script": "src/data/training.py",
        },
    }


def _summarize_eval_report(rep: Dict[str, Any]) -> Dict[str, Any]:
    m = rep.get("metrics_raw_class_ids", {})
    tr_args = (rep.get("checkpoint") or {}).get("train_args") or {}
    return {
        "checkpoint_sha256": (rep.get("checkpoint") or {}).get("sha256"),
        "checkpoint_date": (rep.get("checkpoint") or {}).get("checkpoint_date"),
        "train_run_name": tr_args.get("name"),
        "dataset_evaluated": (rep.get("dataset") or {}).get("name"),
        "split": (rep.get("dataset") or {}).get("split"),
        "total_images": m.get("total_images"),
        "precision": m.get("precision"),
        "recall": m.get("recall"),
        "f1": m.get("f1"),
        "mAP50": m.get("mAP50"),
        "mAP50_95": m.get("mAP50_95"),
        "top1_raw_id_accuracy": m.get("top1_raw_id_accuracy"),
        "detection_failures": m.get("detection_failures"),
        "per_class": m.get("per_class"),
        "confusion_matrix": rep.get("confusion_matrix_raw_ids"),
        "confidence_distribution": rep.get("confidence_distribution"),
        "inference_latency_ms": rep.get("inference_latency_ms"),
        "evaluation_config": rep.get("evaluation_config"),
        "train_test_base_stem_overlap": (rep.get("dataset") or {}).get("train_test_base_stem_overlap"),
        "policy": rep.get("scope_warning"),
    }


def get_available_model_metrics(weights_path: Path = WEIGHTS_PATH) -> Dict[str, Any]:
    """Return test evaluation matching the current checkpoint SHA-256, plus historical v3 reference if present."""
    ckpt = get_checkpoint_metadata(weights_path)
    cur_sha = ckpt.get("weights_sha256")
    stale_sha: Optional[str] = None

    historical_ref: Optional[Dict[str, Any]] = None
    if Path(weights_path) == WEIGHTS_PATH and HISTORICAL_EVAL_REPORT_PATH.is_file():
        try:
            hist_rep = json.loads(HISTORICAL_EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            if (hist_rep.get("checkpoint") or {}).get("sha256") != cur_sha:
                historical_ref = _summarize_eval_report(hist_rep)
        except Exception:
            historical_ref = None

    classifier_metrics_info = {
        "architecture": "EfficientNet-B0",
        "reported_test_accuracy": 0.9336,
        "independent_artifact_verified": False,
        "provenance": "Reported in commit 69d1f73 via src/data/evaluate_classifier.py",
        "note": (
            "93.36% test accuracy was reported in the classifier integration commit on the cropped test split; "
            "no saved JSON/CSV evaluation artifact or data/crops/test folder is stored in the repository for independent re-execution. "
            "Do not confuse classifier test accuracy with detector mAP, per-scan confidence, or biological ground-truth accuracy."
        ),
    }

    if Path(weights_path) == WEIGHTS_PATH and MODEL_EVAL_REPORT_PATH.is_file():
        try:
            rep = json.loads(MODEL_EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            rep_sha = (rep.get("checkpoint") or {}).get("sha256")
            if cur_sha and rep_sha and rep_sha != cur_sha:
                stale_sha = rep_sha
            else:
                out = _summarize_eval_report(rep)
                out.update(
                    {
                        "independent_metrics_available": True,
                        "biological_mapping_verified": False,
                        "stale_report_detected": False,
                        "checkpoint_val_metrics": ckpt.get("checkpoint_val_metrics") or {},
                        "historical_previous_model": historical_ref,
                        "classifier_metrics": classifier_metrics_info,
                    }
                )
                return out
        except Exception:
            pass

    return {
        "independent_metrics_available": False,
        "biological_mapping_verified": False,
        "stale_report_detected": bool(stale_sha),
        "stale_report_sha256": stale_sha,
        "precision": None,
        "recall": None,
        "f1": None,
        "mAP50": None,
        "mAP50_95": None,
        "confusion_matrix": None,
        "checkpoint_best_fitness": ckpt.get("best_fitness"),
        "checkpoint_val_metrics": ckpt.get("checkpoint_val_metrics") or {},
        "historical_previous_model": historical_ref,
        "classifier_metrics": classifier_metrics_info,
        "policy": (
            "Matching evaluation report for the active checkpoint SHA-256 is not available yet. "
            "Do not present metrics from an earlier checkpoint as current model performance."
        ),
    }


def get_model_limitations() -> Dict[str, Any]:
    """Known technical and domain limitations of the two-stage Candle CV pipeline."""
    return {
        "supported_task": "Two-stage single-egg fertility classification: YOLOv8n egg localization + EfficientNet-B0 Fertile/Infertile classification.",
        "limitations": [
            "Detection confidence (YOLO) measures bounding-box localization certainty, whereas classification confidence (EfficientNet-B0) measures softmax probability over Fertile vs Infertile — neither is guaranteed biological accuracy.",
            "Does not explain pixel-level reasoning (no Grad-CAM or blood-vessel segmentation).",
            "Cannot determine the specific biological cause of infertility or distinguish true infertility from very early embryonic mortality on its own.",
            "Image quality, lighting glare, and incubation stage (e.g. before day 5) affect interpretability.",
            "Training dataset does not record chicken breed, shell color distribution, or incubation day, and does not verify commercial refrigerated table eggs.",
            "Biological label mapping awaits independent poultry-expert validation.",
            "Out of scope: freshness grading, shell cracks, dirt, hyperspectral/thermal cameras, veterinary or food-safety advice.",
        ],
    }
