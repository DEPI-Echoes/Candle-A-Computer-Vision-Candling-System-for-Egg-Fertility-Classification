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


def get_model_information(weights_path: Path = WEIGHTS_PATH) -> Dict[str, Any]:
    """Architecture, serving configuration, version hash, and class mapping comparison."""
    ckpt = get_checkpoint_metadata(weights_path)
    embedded_names = ckpt.get("embedded_names", {})
    serving_names = {i: name for i, name in enumerate(SERVING_CLASS_NAMES)}
    aligned = bool(embedded_names) and (embedded_names == serving_names)
    sha = ckpt.get("weights_sha256")
    model_version = f"{Path(weights_path).name}@{sha[:12]}" if sha else None

    if aligned:
        mapping_note = (
            f"Active checkpoint embedded names ({embedded_names}) and serving configuration ({serving_names}) are aligned "
            f"(cls_remap={ckpt.get('cls_remap')}). Historical datasets_clean/data.yaml listed 0='Fertile', 1='Infertile'. "
            "Independent poultry-expert validation of biological ground-truth labels remains pending."
        )
    else:
        mapping_note = (
            f"Serving configuration maps {serving_names}, whereas embedded checkpoint names are {embedded_names} "
            "and historical dataset YAML maps 0='Fertile', 1='Infertile'. Not independently validated by a poultry expert."
        )

    return {
        "architecture": "YOLOv8n (Ultralytics object detector)",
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
        "num_classes": ckpt.get("num_classes", len(SERVING_CLASS_NAMES)),
        "input_image_size": IMG_SIZE,
        "preprocessing": "Stretch-resize to 640x640 RGB (no letterboxing)",
        "confidence_threshold": CONF_THRESHOLD,
        "min_dark_fraction_gate": MIN_DARK_FRAC,
        "force_mock": FORCE_MOCK,
        "embedded_checkpoint_names": embedded_names,
        "serving_class_names": serving_names,
        "dataset_config_class_names": {i: name for i, name in enumerate(CONFIG_CLASS_NAMES)},
        "class_mapping_aligned_with_checkpoint": aligned,
        "class_mapping_verified_by_expert": False,
        "class_mapping_note": mapping_note,
        "checkpoint_error": ckpt.get("error"),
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
            "Checkpoint train_args['data'] points to the recorded training YAML path; "
            "independent confirmation of any dataset label-cleaning updates beyond data/datasets_clean.zip requires the training team's YAML/report."
        ),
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
        "policy": (
            "Matching evaluation report for the active checkpoint SHA-256 is not available yet. "
            "Do not present metrics from an earlier checkpoint as current model performance."
        ),
    }


def get_model_limitations() -> Dict[str, Any]:
    """Known technical and domain limitations of the Candle CV model."""
    return {
        "supported_task": "Chicken egg fertility detection (Fertile vs Infertile) from RGB candling photos.",
        "limitations": [
            "Trained only on candled egg images; relies on a dark-background heuristic (MIN_DARK_FRAC=0.10) to reject non-candling scenes.",
            "Confidence score (0-1) is an uncalibrated detector score, not a guaranteed probability of correctness; <80% is treated as below acceptance threshold.",
            "Does not explain pixel-level reasoning (no Grad-CAM or blood-vessel segmentation).",
            "Cannot determine the specific biological cause of infertility or distinguish true infertility from very early embryonic mortality on its own.",
            "Training dataset does not record chicken breed, shell color distribution, or incubation day, and does not verify commercial refrigerated table eggs.",
            "Biological label mapping awaits independent poultry-expert validation (although active checkpoint and serving config are technically aligned on 0=Infertile, 1=Fertile).",
            "Out of scope: freshness grading, shell cracks, dirt, hyperspectral/thermal cameras, veterinary or food-safety advice.",
        ],
    }
