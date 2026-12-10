"""Shared prediction service for the two-stage Candle pipeline (single-egg focus)."""
from __future__ import annotations

import base64
import collections
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2

from src.explainability.image_quality import assess_image_quality
from src.pipeline.class_mapping import (
    CLASSIFIER_CLASS_NAMES,
    CLASSIFIER_MAPPING_WARNING,
    PROVISIONAL_SERVING_CLASS_NAMES,
    resolve_class_mapping,
    resolve_classifier_mapping,
)
from src.pipeline.decision_engine import (
    AnalysisMode,
    DecisionStatus,
    classify_confidence_level,
    evaluate_decision,
    normalize_analysis_mode,
)
from src.pipeline.inference import COLOURS, EggDetector, annotate_multiple, decode_image, encode_jpeg
from src.serving_config import (
    ACCEPTANCE_CONF_THRESHOLD,
    CONF_THRESHOLD,
    DEBUG_CANDIDATE_CONF_THRESHOLD,
    DEFAULT_ANALYSIS_MODE,
    FLEXIBLE_CONF_THRESHOLD,
    MAX_UPLOAD_MB,
    MIN_DARK_FRAC,
    NMS_IOU_THRESHOLD,
    WEIGHTS_PATH,
)

MAX_MULTIFRAME_FRAMES = 5


def normalize_egg_scan_mode(egg_scan_mode: Optional[str] = None) -> str:
    """User-facing multiple-egg mode is removed; always enforce single-egg analysis."""
    return "single"


def _det_conf(d: Any) -> Optional[float]:
    val = getattr(d, "detection_confidence", None)
    if val is not None:
        return float(val)
    c = getattr(d, "confidence", None)
    return float(c) if c is not None else None


def _clf_status(d: Any) -> str:
    return str(getattr(d, "classification_status", "classified") or "classified")


def _clf_conf(d: Any) -> Optional[float]:
    if _clf_status(d) == "unavailable":
        return None
    val = getattr(d, "classification_confidence", None)
    if val is not None:
        return float(val)
    c = getattr(d, "confidence", None)
    return float(c) if c is not None else None


def _resolve_det_mapping(detector: EggDetector, d: Any) -> Dict[str, Any]:
    status = _clf_status(d)
    if status == "unavailable":
        return {
            "raw_class_id": None,
            "provisional_label": None,
            "checkpoint_label": None,
            "mapping_verified": False,
            "mapping_warning": CLASSIFIER_MAPPING_WARNING,
        }
    clf_classes = getattr(detector, "_clf_classes", None) or None
    if getattr(detector, "classifier_loaded", False) or getattr(d, "classifier_class_id", None) is not None or status == "mock":
        cid = getattr(d, "classifier_class_id", None)
        if cid is None:
            cid = getattr(d, "class_id", None)
        return resolve_classifier_mapping(cid, classifier_classes=clf_classes)
    # Fallback only for unit-test stub detectors without classifier attributes
    cid = getattr(d, "class_id", 0)
    return resolve_class_mapping(int(cid if cid is not None else 0), checkpoint_names=getattr(detector, "embedded_names", None))


def _version_fields(detector: EggDetector) -> Dict[str, Any]:
    is_mock = bool(getattr(detector, "mock", False))
    det_sha = getattr(detector, "detector_sha256", None) or getattr(detector, "weights_sha256", None)
    det_ver = getattr(detector, "detector_version", None) or ("mock" if is_mock else WEIGHTS_PATH.name)
    clf_loaded = bool(getattr(detector, "classifier_loaded", False))
    clf_sha = getattr(detector, "classifier_sha256", None)
    clf_ver = getattr(detector, "classifier_version", None) or ("mock-effnet-b0" if is_mock else None)
    clf_classes = getattr(detector, "_clf_classes", None)
    if clf_loaded or is_mock:
        names_map = {
            str(i): str(c).capitalize()
            for i, c in enumerate(clf_classes if clf_classes else CLASSIFIER_CLASS_NAMES)
        }
    else:
        names_map = {str(i): n for i, n in enumerate(PROVISIONAL_SERVING_CLASS_NAMES)}

    return {
        "model_identifier": "mock" if is_mock else WEIGHTS_PATH.name,
        "model_sha256": det_sha,
        "model_version": getattr(detector, "model_version", det_ver),
        "detector_version": det_ver,
        "detector_sha256": det_sha,
        "classifier_version": clf_ver,
        "classifier_sha256": clf_sha,
        "class_mapping_used": names_map,
    }


def dark_fraction(image_bgr) -> float:
    """Share of dark pixels (0..1). Candling photos are mostly dark background."""
    gray = cv2.cvtColor(image_bgr[::4, ::4], cv2.COLOR_BGR2GRAY)
    return float((gray < 40).mean())


def looks_like_candling(image_bgr) -> bool:
    """Used only in strict Scientific Mode when CANDLE_MIN_DARK_FRAC > 0."""
    return MIN_DARK_FRAC <= 0 or dark_fraction(image_bgr) >= MIN_DARK_FRAC


class InputError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _decode_validated(data: bytes):
    if not data:
        raise InputError("Empty file.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise InputError(f"Image is larger than {MAX_UPLOAD_MB} MB.", 413)
    try:
        return decode_image(data)
    except ValueError as exc:
        raise InputError(str(exc))


def _resolve_detection_threshold(mode: str, conf_threshold: Optional[float]) -> float:
    if conf_threshold is not None:
        return round(max(0.05, min(0.95, float(conf_threshold))), 4)
    if mode in (AnalysisMode.FLEXIBLE.value, AnalysisMode.DEBUG.value):
        return FLEXIBLE_CONF_THRESHOLD
    return CONF_THRESHOLD


def _overlay_label_and_colour(
    decision_status: str,
    provisional: Optional[str],
    raw_class_id: Optional[int],
    confidence: Optional[float],
    analysis_mode: str = AnalysisMode.FLEXIBLE.value,
    classification_available: bool = True,
):
    if not classification_available or provisional is None:
        return "Egg detected (unclassified)", (45, 191, 240)
    pct = f"{(confidence or 0) * 100:.0f}%"
    if analysis_mode in (AnalysisMode.FLEXIBLE.value, AnalysisMode.DEBUG.value):
        colour = COLOURS.get(provisional or "", (45, 191, 240))
        return f"{provisional} {pct}", colour

    if decision_status == DecisionStatus.FERTILE_PREDICTION.value:
        return f"Fertile {pct}", (80, 175, 76)
    if decision_status == DecisionStatus.INFERTILE_PREDICTION.value:
        return f"Infertile {pct}", (0, 140, 255)
    if decision_status == DecisionStatus.UNVERIFIED_MAPPING.value:
        return f"Provisional {provisional}? (raw {raw_class_id}) {pct}", (45, 191, 240)
    if decision_status == DecisionStatus.POOR_IMAGE_QUALITY.value:
        return f"Poor Quality (raw {raw_class_id}) {pct}", (90, 90, 235)
    if decision_status == DecisionStatus.UNSUPPORTED_CONDITIONS.value:
        return f"Unsupported (raw {raw_class_id}) {pct}", (90, 135, 245)
    return f"Inconclusive (raw {raw_class_id}) {pct}", (60, 170, 245)


def _format_summary_message(
    decision_status: str,
    provisional: Optional[str],
    raw_class_id: Optional[int],
    confidence: Optional[float],
    confidence_level: str,
    analysis_mode: str,
    classification_available: bool = True,
) -> str:
    if not classification_available or decision_status == DecisionStatus.CLASSIFICATION_UNAVAILABLE.value:
        return "Egg detected, but fertility classification is unavailable because the EfficientNet-B0 classifier could not process the ROI."

    pct = f"{(confidence or 0) * 100:.0f}%"
    if analysis_mode in (AnalysisMode.FLEXIBLE.value, AnalysisMode.DEBUG.value):
        if confidence_level == "high":
            return f"High-confidence provisional prediction: {provisional} ({pct})."
        if confidence_level == "moderate":
            return f"Moderate-confidence prediction ({provisional}, {pct}). A clearer candling image may improve reliability."
        return f"Low-confidence prediction ({provisional}, {pct}). Re-scanning with clearer lighting may improve reliability."

    if decision_status == DecisionStatus.FERTILE_PREDICTION.value:
        return f"Fertile ({pct} confidence)"
    if decision_status == DecisionStatus.INFERTILE_PREDICTION.value:
        return f"Infertile ({pct} confidence)"
    if decision_status == DecisionStatus.POOR_IMAGE_QUALITY.value:
        return f"Poor image quality — raw class {raw_class_id} ({provisional}, {pct}) not accepted"
    if decision_status == DecisionStatus.UNSUPPORTED_CONDITIONS.value:
        return f"Unsupported conditions — raw class {raw_class_id} ({provisional}, {pct}) not accepted"
    if decision_status == DecisionStatus.UNVERIFIED_MAPPING.value:
        return f"Unverified class mapping — provisional {provisional} (raw class {raw_class_id}, {pct})"
    return f"Inconclusive — raw class {raw_class_id} ({provisional}, {pct}) not accepted"


def run_prediction(
    detector: EggDetector,
    data: bytes,
    egg_metadata: Optional[Dict[str, Any]] = None,
    analysis_mode: Optional[str] = DEFAULT_ANALYSIS_MODE,
    conf_threshold: Optional[float] = None,
    egg_scan_mode: Optional[str] = "single",
    include_annotated: bool = True,
    input_mode: Optional[str] = None,
) -> dict:
    image = _decode_validated(data)
    h, w = image.shape[:2]
    mode = normalize_analysis_mode(analysis_mode)
    scan_mode = normalize_egg_scan_mode(egg_scan_mode)
    eff_conf = _resolve_detection_threshold(mode, conf_threshold)
    scan_id = uuid.uuid4().hex[:12]
    scan_timestamp = datetime.now(timezone.utc).isoformat()
    vfields = _version_fields(detector)

    def _maybe_b64(img_bgr) -> str:
        return base64.b64encode(encode_jpeg(img_bgr)).decode() if include_annotated else ""

    if mode == AnalysisMode.SCIENTIFIC.value and not looks_like_candling(image):
        quality = assess_image_quality(image, analysis_mode=mode)
        decision = evaluate_decision(
            detected=False,
            raw_class_id=None,
            provisional_prediction=None,
            confidence=None,
            image_quality=quality,
            egg_metadata=egg_metadata,
            mapping_verified=False,
            mock=detector.mock,
            analysis_mode=mode,
            detection_threshold=eff_conf,
        )
        return dict(
            detected=False,
            prediction=None,
            confidence=None,
            detection_confidence=None,
            classification_confidence=None,
            classifier_class_id=None,
            classifier_probabilities=None,
            classification_status="not_run",
            classification_error=None,
            detector_ms=0.0,
            classifier_ms=0.0,
            input_mode=input_mode,
            box_xyxy=None,
            image_width=w,
            image_height=h,
            inference_ms=0.0,
            mock=detector.mock,
            message="This does not look like a candled egg (no dark background). Candle in a dark room "
                    "with a bright light behind the egg, or switch to Flexible Mode.",
            annotated_image_b64=_maybe_b64(image),
            scan_id=scan_id,
            scan_timestamp=scan_timestamp,
            image_quality_status=quality["status"],
            image_quality=quality,
            raw_class_id=None,
            mapping_verified=False,
            mapping_warning=None,
            provisional_prediction=None,
            checkpoint_label=None,
            egg_metadata=egg_metadata,
            multiframe=None,
            image_valid=True,
            detection_threshold=eff_conf,
            egg_scan_mode=scan_mode,
            detections=[],
            secondary_candidates=[],
            detected_count=0,
            debug_telemetry=None,
            **vfields,
            **decision,
        )

    probe_conf = min(eff_conf, DEBUG_CANDIDATE_CONF_THRESHOLD) if mode == AnalysisMode.DEBUG.value else eff_conf
    t0 = time.perf_counter()
    if hasattr(detector, "predict_all"):
        raw_dets = detector.predict_all(image, conf_override=probe_conf)
    else:
        single_det = detector.predict(image)
        raw_dets = [single_det] if single_det is not None else []
    ms = round((time.perf_counter() - t0) * 1000, 1)

    dets = [d for d in raw_dets if (_det_conf(d) or 0.0) >= eff_conf]
    low_conf_candidates = [
        {
            "confidence": round(float(_det_conf(d) or 0.0), 4),
            "detection_confidence": round(float(_det_conf(d) or 0.0), 4),
            "box_xyxy": list(d.box_xyxy) if d.box_xyxy else None,
            "reason": f"below_detection_threshold_{int(round(eff_conf * 100))}",
        }
        for d in raw_dets
        if (_det_conf(d) or 0.0) < eff_conf
    ]

    if not dets:
        quality = assess_image_quality(image, analysis_mode=mode)
        decision = evaluate_decision(
            detected=False,
            raw_class_id=None,
            provisional_prediction=None,
            confidence=None,
            image_quality=quality,
            egg_metadata=egg_metadata,
            mapping_verified=False,
            mock=detector.mock,
            analysis_mode=mode,
            detection_threshold=eff_conf,
        )
        no_egg_msg = (
            "No egg detected above the confidence threshold. Ensure an egg is visible (a dark room with focused light helps candling clarity)."
            if not looks_like_candling(image)
            else "No egg detected above the threshold. Try bringing an egg clearly into view or adjusting lighting."
        )
        debug_info = (
            {
                "analysis_mode": mode,
                "egg_scan_mode": scan_mode,
                "preprocessing": f"detector_resize_{getattr(detector, 'img_size', 640)}x{getattr(detector, 'img_size', 640)}+classifier_crop_224x224_rgb",
                "input_width": w,
                "input_height": h,
                "detection_threshold": eff_conf,
                "acceptance_threshold": ACCEPTANCE_CONF_THRESHOLD,
                "nms_iou": getattr(detector, "iou", NMS_IOU_THRESHOLD),
                "agnostic_nms": True,
                "detection_count": 0,
                "inference_ms": ms,
                "model_version": vfields["model_version"],
                "detector_version": vfields["detector_version"],
                "classifier_version": vfields["classifier_version"],
                "raw_detections": [],
                "low_confidence_candidates": low_conf_candidates,
            }
            if mode == AnalysisMode.DEBUG.value
            else None
        )
        return dict(
            detected=False,
            prediction=None,
            confidence=None,
            detection_confidence=None,
            classification_confidence=None,
            classifier_class_id=None,
            classifier_probabilities=None,
            classification_status="not_run",
            classification_error=None,
            detector_ms=None,
            classifier_ms=None,
            input_mode=input_mode,
            box_xyxy=None,
            image_width=w,
            image_height=h,
            inference_ms=ms,
            mock=detector.mock,
            message=no_egg_msg,
            annotated_image_b64=_maybe_b64(image),
            scan_id=scan_id,
            scan_timestamp=scan_timestamp,
            image_quality_status=quality["status"],
            image_quality=quality,
            raw_class_id=None,
            mapping_verified=False,
            mapping_warning=None,
            provisional_prediction=None,
            checkpoint_label=None,
            egg_metadata=egg_metadata,
            multiframe=None,
            image_valid=True,
            detection_threshold=eff_conf,
            egg_scan_mode=scan_mode,
            detections=[],
            secondary_candidates=[],
            detected_count=0,
            debug_telemetry=debug_info,
            **vfields,
            **decision,
        )

    # Single-egg-only: primary candidate is highest detection-confidence box
    primary = dets[0]
    det_conf = _det_conf(primary)
    clf_status = _clf_status(primary)
    clf_available = clf_status != "unavailable"
    clf_conf = _clf_conf(primary)
    clf_probs = getattr(primary, "classifier_probabilities", None)
    clf_err = getattr(primary, "classification_error", None)
    det_ms = getattr(primary, "detector_ms", None)
    clf_ms = getattr(primary, "classifier_ms", None)

    quality = assess_image_quality(image, box_xyxy=primary.box_xyxy, analysis_mode=mode)
    mapping = _resolve_det_mapping(detector, primary)
    decision = evaluate_decision(
        detected=True,
        raw_class_id=mapping["raw_class_id"],
        provisional_prediction=mapping["provisional_label"],
        confidence=clf_conf,
        detection_confidence=det_conf,
        classification_confidence=clf_conf,
        classification_available=clf_available,
        image_quality=quality,
        egg_metadata=egg_metadata,
        mapping_verified=mapping["mapping_verified"],
        mock=detector.mock,
        accept_threshold=ACCEPTANCE_CONF_THRESHOLD,
        analysis_mode=mode,
        detection_threshold=eff_conf,
    )

    primary_payload = {
        "index": 0,
        "raw_class_id": mapping["raw_class_id"],
        "prediction": mapping["provisional_label"],
        "provisional_prediction": mapping["provisional_label"],
        "checkpoint_label": mapping["checkpoint_label"],
        "confidence": round(clf_conf, 4) if clf_conf is not None else None,
        "detection_confidence": round(det_conf, 4) if det_conf is not None else None,
        "classification_confidence": round(clf_conf, 4) if clf_conf is not None else None,
        "classifier_probabilities": clf_probs,
        "classification_status": clf_status,
        "confidence_level": decision["confidence_level"],
        "box_xyxy": list(primary.box_xyxy) if primary.box_xyxy else None,
        "image_quality_status": quality["status"],
        "image_quality": quality,
    }

    secondary_candidates = [
        {
            "index": idx,
            "prediction": getattr(d, "label", None),
            "confidence": round(float(_det_conf(d) or 0.0), 4),
            "detection_confidence": round(float(_det_conf(d) or 0.0), 4),
            "box_xyxy": list(d.box_xyxy) if d.box_xyxy else None,
            "classification_status": _clf_status(d),
        }
        for idx, d in enumerate(dets[1:], start=1)
    ]

    out_b64 = ""
    if include_annotated:
        overlay_lbl, overlay_col = _overlay_label_and_colour(
            decision["decision_status"],
            mapping["provisional_label"],
            mapping["raw_class_id"],
            clf_conf,
            analysis_mode=mode,
            classification_available=clf_available,
        )
        annotated_img = annotate_multiple(
            image,
            [primary],
            primary_index=0,
            label_overrides=[overlay_lbl],
            colour_overrides=[overlay_col],
        )
        out_b64 = base64.b64encode(encode_jpeg(annotated_img)).decode()

    debug_info = (
        {
            "analysis_mode": mode,
            "egg_scan_mode": scan_mode,
            "preprocessing": f"detector_resize_{getattr(detector, 'img_size', 640)}x{getattr(detector, 'img_size', 640)}+classifier_crop_224x224_rgb",
            "input_width": w,
            "input_height": h,
            "detection_threshold": eff_conf,
            "acceptance_threshold": ACCEPTANCE_CONF_THRESHOLD,
            "nms_iou": getattr(detector, "iou", NMS_IOU_THRESHOLD),
            "agnostic_nms": True,
            "detection_count": 1,
            "inference_ms": ms,
            "detector_ms": det_ms,
            "classifier_ms": clf_ms,
            "model_version": vfields["model_version"],
            "detector_version": vfields["detector_version"],
            "classifier_version": vfields["classifier_version"],
            "class_names": vfields["class_mapping_used"],
            "raw_detections": [primary_payload],
            "secondary_candidates": secondary_candidates,
            "low_confidence_candidates": low_conf_candidates,
        }
        if mode == AnalysisMode.DEBUG.value
        else None
    )

    return dict(
        detected=True,
        prediction=mapping["provisional_label"] if clf_available else None,
        confidence=round(clf_conf, 4) if clf_conf is not None else None,
        detection_confidence=round(det_conf, 4) if det_conf is not None else None,
        classification_confidence=round(clf_conf, 4) if clf_conf is not None else None,
        classifier_class_id=mapping["raw_class_id"],
        classifier_probabilities=clf_probs,
        classification_status=clf_status,
        classification_error=clf_err,
        detector_ms=det_ms,
        classifier_ms=clf_ms,
        input_mode=input_mode,
        box_xyxy=list(primary.box_xyxy) if primary.box_xyxy else None,
        image_width=w,
        image_height=h,
        inference_ms=ms,
        mock=detector.mock,
        message=_format_summary_message(
            decision["decision_status"],
            mapping["provisional_label"],
            mapping["raw_class_id"],
            clf_conf,
            decision["confidence_level"],
            mode,
            classification_available=clf_available,
        ),
        annotated_image_b64=out_b64,
        scan_id=scan_id,
        scan_timestamp=scan_timestamp,
        image_quality_status=quality["status"],
        image_quality=quality,
        raw_class_id=mapping["raw_class_id"],
        mapping_verified=mapping["mapping_verified"],
        mapping_warning=mapping["mapping_warning"],
        provisional_prediction=mapping["provisional_label"] if clf_available else None,
        checkpoint_label=mapping["checkpoint_label"],
        egg_metadata=egg_metadata,
        multiframe=None,
        image_valid=True,
        detection_threshold=eff_conf,
        egg_scan_mode=scan_mode,
        detections=[primary_payload],
        secondary_candidates=secondary_candidates,
        detected_count=1,
        debug_telemetry=debug_info,
        **vfields,
        **decision,
    )


def run_multiframe_prediction(
    detector: EggDetector,
    frames_bytes: List[bytes],
    egg_metadata: Optional[Dict[str, Any]] = None,
    analysis_mode: Optional[str] = DEFAULT_ANALYSIS_MODE,
    conf_threshold: Optional[float] = None,
    egg_scan_mode: Optional[str] = "single",
) -> dict:
    """Analyze 2-5 frames of the same single egg and produce one unified decision response."""
    if len(frames_bytes) < 2:
        raise InputError("Multi-frame analysis requires at least 2 frames.")
    if len(frames_bytes) > MAX_MULTIFRAME_FRAMES:
        raise InputError(f"Multi-frame analysis accepts at most {MAX_MULTIFRAME_FRAMES} frames.")

    mode = normalize_analysis_mode(analysis_mode)
    scan_mode = normalize_egg_scan_mode(egg_scan_mode)
    eff_conf = _resolve_detection_threshold(mode, conf_threshold)
    frame_records: List[Dict[str, Any]] = []
    raw_items = []
    total_ms = 0.0

    for idx, fbytes in enumerate(frames_bytes):
        single = run_prediction(
            detector,
            fbytes,
            egg_metadata=egg_metadata,
            analysis_mode=mode,
            conf_threshold=conf_threshold,
            egg_scan_mode=scan_mode,
            include_annotated=False,
            input_mode="multiframe",
        )
        total_ms += float(single.get("inference_ms") or 0.0)
        raw_items.append((idx, single, fbytes))
        frame_records.append(
            {
                "frame_index": idx,
                "detected": single["detected"],
                "raw_class_id": single.get("raw_class_id"),
                "provisional_prediction": single.get("provisional_prediction"),
                "confidence": single.get("classification_confidence"),
                "detection_confidence": single.get("detection_confidence"),
                "classification_confidence": single.get("classification_confidence"),
                "classification_status": single.get("classification_status"),
                "confidence_level": single.get("confidence_level"),
                "image_quality_status": single.get("image_quality_status"),
                "quality_issues": (single.get("image_quality") or {}).get("issues", []),
            }
        )

    detected_frames = [
        f
        for f in frame_records
        if f["detected"] and f["raw_class_id"] is not None and f.get("classification_status") != "unavailable"
    ]
    if not detected_frames:
        best = raw_items[0][1]
        best_img = _decode_validated(raw_items[0][2])
        best["annotated_image_b64"] = base64.b64encode(encode_jpeg(best_img)).decode()
        best["multiframe"] = {
            "frame_count": len(frames_bytes),
            "detected_frames": 0,
            "agreement_ratio": 0.0,
            "stable": False,
            "contradictory": False,
            "consistent_raw_class_id": None,
            "majority_class_id": None,
            "majority_prediction": None,
            "mean_confidence": None,
            "frame_results": frame_records,
        }
        best["inference_ms"] = round(total_ms, 1)
        return best

    counts = collections.Counter(f["raw_class_id"] for f in detected_frames)
    most_common = counts.most_common(2)
    top_cls, top_cnt = most_common[0]
    has_strict_majority = len(most_common) == 1 or top_cnt > most_common[1][1]
    agreement_ratio = round(top_cnt / len(frames_bytes), 4)
    all_detected_agree = len(counts) == 1 and len(detected_frames) == len(frames_bytes)
    contradictory = not all_detected_agree

    matching_confs = [
        float(f["classification_confidence"])
        for f in detected_frames
        if f["raw_class_id"] == top_cls and f["classification_confidence"] is not None
    ]
    mean_conf = round(sum(matching_confs) / len(matching_confs), 4) if matching_confs else None

    def _rank_key(item):
        _, rec, _ = item
        q_score = {"good": 2, "warning": 1, "poor": 0}.get(rec.get("image_quality_status"), 0)
        cls_match = 1 if rec.get("raw_class_id") == top_cls else 0
        return (1 if rec["detected"] else 0, cls_match, q_score, float(rec.get("classification_confidence") or 0.0))

    best_idx, best_single, best_bytes = max(raw_items, key=_rank_key)
    majority_label = best_single.get("provisional_prediction") if has_strict_majority and best_single.get("raw_class_id") == top_cls else None
    if has_strict_majority and majority_label is None:
        for _, rec, _ in raw_items:
            if rec.get("raw_class_id") == top_cls:
                majority_label = rec.get("provisional_prediction")
                break

    multiframe_summary = {
        "frame_count": len(frames_bytes),
        "detected_frames": len(detected_frames),
        "agreement_ratio": agreement_ratio,
        "stable": all_detected_agree,
        "contradictory": contradictory,
        "consistent_raw_class_id": top_cls if all_detected_agree else None,
        "majority_class_id": top_cls if has_strict_majority else None,
        "majority_prediction": majority_label,
        "mean_confidence": mean_conf,
        "best_frame_index": best_idx,
        "frame_results": frame_records,
    }

    effective_conf = mean_conf if (has_strict_majority and mean_conf is not None) else best_single["classification_confidence"]
    decision = evaluate_decision(
        detected=True,
        raw_class_id=best_single["raw_class_id"],
        provisional_prediction=best_single["provisional_prediction"],
        confidence=effective_conf,
        detection_confidence=best_single.get("detection_confidence"),
        classification_confidence=effective_conf,
        classification_available=True,
        image_quality=best_single.get("image_quality"),
        egg_metadata=egg_metadata,
        mapping_verified=bool(best_single.get("mapping_verified")),
        mock=detector.mock,
        multiframe_summary=multiframe_summary,
        accept_threshold=ACCEPTANCE_CONF_THRESHOLD,
        analysis_mode=mode,
        detection_threshold=eff_conf,
    )

    best_img = _decode_validated(best_bytes)
    from src.pipeline.inference import Detection

    det_obj_box = tuple(best_single["box_xyxy"]) if best_single.get("box_xyxy") else None
    det_obj = Detection(
        label=best_single["provisional_prediction"],
        class_id=best_single["raw_class_id"],
        confidence=float(effective_conf or 0.0),
        box_xyxy=det_obj_box,
        detection_confidence=best_single.get("detection_confidence"),
        classification_confidence=float(effective_conf or 0.0),
    )
    overlay_lbl, overlay_col = _overlay_label_and_colour(
        decision["decision_status"],
        best_single["provisional_prediction"],
        best_single["raw_class_id"],
        effective_conf,
        analysis_mode=mode,
        classification_available=True,
    )
    annotated = annotate_multiple(
        best_img,
        [det_obj],
        label_overrides=[overlay_lbl],
        colour_overrides=[overlay_col],
    )

    best_single.update(
        {
            "confidence": round(float(effective_conf or 0.0), 4),
            "classification_confidence": round(float(effective_conf or 0.0), 4),
            "inference_ms": round(total_ms, 1),
            "annotated_image_b64": base64.b64encode(encode_jpeg(annotated)).decode(),
            "message": _format_summary_message(
                decision["decision_status"],
                best_single["provisional_prediction"],
                best_single["raw_class_id"],
                effective_conf,
                decision["confidence_level"],
                mode,
                classification_available=True,
            ),
            "multiframe": multiframe_summary,
            **decision,
        }
    )
    return best_single
