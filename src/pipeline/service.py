"""Shared prediction service supporting Flexible, Scientific, and Debug analysis modes."""
from __future__ import annotations

import base64
import collections
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2

from src.explainability.image_quality import assess_image_quality
from src.pipeline.class_mapping import PROVISIONAL_SERVING_CLASS_NAMES, resolve_class_mapping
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
    DEFAULT_EGG_SCAN_MODE,
    FLEXIBLE_CONF_THRESHOLD,
    MAX_UPLOAD_MB,
    MIN_DARK_FRAC,
    NMS_IOU_THRESHOLD,
    WEIGHTS_PATH,
)

MAX_MULTIFRAME_FRAMES = 5


def normalize_egg_scan_mode(egg_scan_mode: Optional[str]) -> str:
    val = str(egg_scan_mode or DEFAULT_EGG_SCAN_MODE).strip().lower()
    return "multiple" if val in ("multiple", "multi", "multi_egg") else "single"


def _version_fields(detector: EggDetector) -> Dict[str, Any]:
    return {
        "model_identifier": "mock" if detector.mock else WEIGHTS_PATH.name,
        "model_sha256": getattr(detector, "weights_sha256", None),
        "model_version": getattr(detector, "model_version", "mock" if detector.mock else WEIGHTS_PATH.name),
        "class_mapping_used": {str(i): n for i, n in enumerate(PROVISIONAL_SERVING_CLASS_NAMES)},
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
    index: Optional[int] = None,
    total_detected: int = 1,
):
    pct = f"{(confidence or 0) * 100:.0f}%"
    prefix = f"#{index + 1} " if (index is not None and total_detected > 1) else ""
    if analysis_mode in (AnalysisMode.FLEXIBLE.value, AnalysisMode.DEBUG.value):
        colour = COLOURS.get(provisional or "", (45, 191, 240))
        return f"{prefix}{provisional} {pct}", colour

    if decision_status == DecisionStatus.FERTILE_PREDICTION.value:
        return f"{prefix}Fertile {pct}", (80, 175, 76)
    if decision_status == DecisionStatus.INFERTILE_PREDICTION.value:
        return f"{prefix}Infertile {pct}", (0, 140, 255)
    if decision_status == DecisionStatus.UNVERIFIED_MAPPING.value:
        return f"{prefix}Provisional {provisional}? (raw {raw_class_id}) {pct}", (45, 191, 240)
    if decision_status == DecisionStatus.POOR_IMAGE_QUALITY.value:
        return f"{prefix}Poor Quality (raw {raw_class_id}) {pct}", (90, 90, 235)
    if decision_status == DecisionStatus.UNSUPPORTED_CONDITIONS.value:
        return f"{prefix}Unsupported (raw {raw_class_id}) {pct}", (90, 135, 245)
    return f"{prefix}Inconclusive (raw {raw_class_id}) {pct}", (60, 170, 245)


def _format_summary_message(
    decision_status: str,
    provisional: Optional[str],
    raw_class_id: Optional[int],
    confidence: Optional[float],
    confidence_level: str,
    analysis_mode: str,
    detected_count: int = 1,
) -> str:
    pct = f"{(confidence or 0) * 100:.0f}%"
    extra = f" Detected {detected_count} eggs." if detected_count > 1 else ""
    if analysis_mode in (AnalysisMode.FLEXIBLE.value, AnalysisMode.DEBUG.value):
        if confidence_level == "high":
            base = f"High-confidence provisional prediction: {provisional} ({pct})."
        elif confidence_level == "moderate":
            base = f"Moderate-confidence prediction ({provisional}, {pct}). A clearer candling image may improve reliability."
        else:
            base = f"Low-confidence prediction ({provisional}, {pct}). Re-scanning with clearer lighting may improve reliability."
        return f"{base}{extra}".strip()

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
    egg_scan_mode: Optional[str] = DEFAULT_EGG_SCAN_MODE,
) -> dict:
    image = _decode_validated(data)
    h, w = image.shape[:2]
    mode = normalize_analysis_mode(analysis_mode)
    scan_mode = normalize_egg_scan_mode(egg_scan_mode)
    eff_conf = _resolve_detection_threshold(mode, conf_threshold)
    scan_id = uuid.uuid4().hex[:12]
    scan_timestamp = datetime.now(timezone.utc).isoformat()
    vfields = _version_fields(detector)

    # Strict Scientific Mode keeps the pre-YOLO dark-background gate; Flexible & Debug analyze the full valid image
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
            box_xyxy=None,
            image_width=w,
            image_height=h,
            inference_ms=0.0,
            mock=detector.mock,
            message="This does not look like a candled egg (no dark background). Candle in a dark room "
                    "with a bright light behind the egg, or switch to Flexible Mode.",
            annotated_image_b64=base64.b64encode(encode_jpeg(image)).decode(),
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

    dets = [d for d in raw_dets if d.confidence >= eff_conf]
    low_conf_candidates = [
        {
            "raw_class_id": int(d.class_id),
            "prediction": resolve_class_mapping(d.class_id, checkpoint_names=getattr(detector, "embedded_names", None))["provisional_label"],
            "confidence": round(float(d.confidence), 4),
            "box_xyxy": list(d.box_xyxy) if d.box_xyxy else None,
            "reason": f"below_detection_threshold_{int(round(eff_conf * 100))}",
        }
        for d in raw_dets
        if d.confidence < eff_conf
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
                "preprocessing": f"stretch_resize_{getattr(detector, 'img_size', 640)}x{getattr(detector, 'img_size', 640)}_rgb",
                "input_width": w,
                "input_height": h,
                "detection_threshold": eff_conf,
                "acceptance_threshold": ACCEPTANCE_CONF_THRESHOLD,
                "nms_iou": getattr(detector, "iou", NMS_IOU_THRESHOLD),
                "agnostic_nms": True,
                "detection_count": 0,
                "inference_ms": ms,
                "model_version": vfields["model_version"],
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
            box_xyxy=None,
            image_width=w,
            image_height=h,
            inference_ms=ms,
            mock=detector.mock,
            message=no_egg_msg,
            annotated_image_b64=base64.b64encode(encode_jpeg(image)).decode(),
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

    embedded_names = getattr(detector, "embedded_names", None)
    all_qualifying_payload: List[Dict[str, Any]] = []
    for idx, d in enumerate(dets):
        d_quality = assess_image_quality(image, box_xyxy=d.box_xyxy, analysis_mode=mode)
        d_mapping = resolve_class_mapping(d.class_id, checkpoint_names=embedded_names)
        d_level = classify_confidence_level(d.confidence, detection_threshold=eff_conf)
        all_qualifying_payload.append(
            {
                "index": idx,
                "raw_class_id": d_mapping["raw_class_id"],
                "prediction": d_mapping["provisional_label"],
                "provisional_prediction": d_mapping["provisional_label"],
                "checkpoint_label": d_mapping["checkpoint_label"],
                "confidence": round(d.confidence, 4),
                "confidence_level": d_level,
                "box_xyxy": list(d.box_xyxy) if d.box_xyxy else None,
                "image_quality_status": d_quality["status"],
                "image_quality": d_quality,
            }
        )

    if scan_mode == "single":
        active_dets = [dets[0]]
        detections_payload = [all_qualifying_payload[0]]
        secondary_candidates = all_qualifying_payload[1:]
    else:
        active_dets = list(dets)
        detections_payload = all_qualifying_payload
        secondary_candidates = []

    overlay_labels: List[Optional[str]] = []
    overlay_colours: List[Optional[tuple]] = []

    primary = active_dets[0]
    quality = detections_payload[0]["image_quality"]
    mapping = resolve_class_mapping(primary.class_id, checkpoint_names=embedded_names)
    decision = evaluate_decision(
        detected=True,
        raw_class_id=mapping["raw_class_id"],
        provisional_prediction=mapping["provisional_label"],
        confidence=primary.confidence,
        image_quality=quality,
        egg_metadata=egg_metadata,
        mapping_verified=mapping["mapping_verified"],
        mock=detector.mock,
        accept_threshold=ACCEPTANCE_CONF_THRESHOLD,
        analysis_mode=mode,
        detection_threshold=eff_conf,
    )

    for idx, d_item in enumerate(detections_payload):
        lbl, col = _overlay_label_and_colour(
            decision["decision_status"],
            d_item["provisional_prediction"],
            d_item["raw_class_id"],
            d_item["confidence"],
            analysis_mode=mode,
            index=idx,
            total_detected=len(detections_payload),
        )
        overlay_labels.append(lbl)
        overlay_colours.append(col)

    out = annotate_multiple(
        image,
        active_dets,
        primary_index=0,
        label_overrides=overlay_labels,
        colour_overrides=overlay_colours,
    )

    debug_info = (
        {
            "analysis_mode": mode,
            "egg_scan_mode": scan_mode,
            "preprocessing": f"stretch_resize_{getattr(detector, 'img_size', 640)}x{getattr(detector, 'img_size', 640)}_rgb",
            "input_width": w,
            "input_height": h,
            "detection_threshold": eff_conf,
            "acceptance_threshold": ACCEPTANCE_CONF_THRESHOLD,
            "nms_iou": getattr(detector, "iou", NMS_IOU_THRESHOLD),
            "agnostic_nms": True,
            "detection_count": len(detections_payload),
            "inference_ms": ms,
            "model_version": vfields["model_version"],
            "class_names": vfields["class_mapping_used"],
            "raw_detections": [
                {
                    "index": d_item["index"],
                    "raw_class_id": d_item["raw_class_id"],
                    "provisional_prediction": d_item["provisional_prediction"],
                    "confidence": d_item["confidence"],
                    "box_xyxy": d_item["box_xyxy"],
                    "quality_status": d_item["image_quality_status"],
                }
                for d_item in detections_payload
            ],
            "secondary_candidates": secondary_candidates,
            "low_confidence_candidates": low_conf_candidates,
        }
        if mode == AnalysisMode.DEBUG.value
        else None
    )

    return dict(
        detected=True,
        prediction=mapping["provisional_label"],
        confidence=round(primary.confidence, 4),
        box_xyxy=list(primary.box_xyxy) if primary.box_xyxy else None,
        image_width=w,
        image_height=h,
        inference_ms=ms,
        mock=detector.mock,
        message=_format_summary_message(
            decision["decision_status"],
            mapping["provisional_label"],
            mapping["raw_class_id"],
            primary.confidence,
            decision["confidence_level"],
            mode,
            detected_count=len(detections_payload),
        ),
        annotated_image_b64=base64.b64encode(encode_jpeg(out)).decode(),
        scan_id=scan_id,
        scan_timestamp=scan_timestamp,
        image_quality_status=quality["status"],
        image_quality=quality,
        raw_class_id=mapping["raw_class_id"],
        mapping_verified=mapping["mapping_verified"],
        mapping_warning=mapping["mapping_warning"],
        provisional_prediction=mapping["provisional_label"],
        checkpoint_label=mapping["checkpoint_label"],
        egg_metadata=egg_metadata,
        multiframe=None,
        image_valid=True,
        detection_threshold=eff_conf,
        egg_scan_mode=scan_mode,
        detections=detections_payload,
        secondary_candidates=secondary_candidates,
        detected_count=len(detections_payload),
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
    egg_scan_mode: Optional[str] = DEFAULT_EGG_SCAN_MODE,
) -> dict:
    """Analyze 2-5 frames of the same egg and produce one unified decision response."""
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
        )
        total_ms += float(single.get("inference_ms") or 0.0)
        raw_items.append((idx, single, fbytes))
        frame_records.append(
            {
                "frame_index": idx,
                "detected": single["detected"],
                "raw_class_id": single.get("raw_class_id"),
                "provisional_prediction": single.get("provisional_prediction"),
                "confidence": single.get("confidence"),
                "confidence_level": single.get("confidence_level"),
                "image_quality_status": single.get("image_quality_status"),
                "quality_issues": (single.get("image_quality") or {}).get("issues", []),
            }
        )

    detected_frames = [f for f in frame_records if f["detected"] and f["raw_class_id"] is not None]
    if not detected_frames:
        best = raw_items[0][1]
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

    # Only average confidence across frames that share the winning/majority class (never average opposing classes)
    matching_confs = [
        float(f["confidence"])
        for f in detected_frames
        if f["raw_class_id"] == top_cls and f["confidence"] is not None
    ]
    mean_conf = round(sum(matching_confs) / len(matching_confs), 4) if matching_confs else None

    embedded_names = getattr(detector, "embedded_names", None)
    majority_mapping = resolve_class_mapping(top_cls, checkpoint_names=embedded_names) if has_strict_majority else None

    def _rank_key(item):
        _, rec, _ = item
        q_score = {"good": 2, "warning": 1, "poor": 0}.get(rec.get("image_quality_status"), 0)
        cls_match = 1 if rec.get("raw_class_id") == top_cls else 0
        return (1 if rec["detected"] else 0, cls_match, q_score, float(rec.get("confidence") or 0.0))

    best_idx, best_single, best_bytes = max(raw_items, key=_rank_key)
    multiframe_summary = {
        "frame_count": len(frames_bytes),
        "detected_frames": len(detected_frames),
        "agreement_ratio": agreement_ratio,
        "stable": all_detected_agree,
        "contradictory": contradictory,
        "consistent_raw_class_id": top_cls if all_detected_agree else None,
        "majority_class_id": top_cls if has_strict_majority else None,
        "majority_prediction": majority_mapping["provisional_label"] if majority_mapping else None,
        "mean_confidence": mean_conf,
        "best_frame_index": best_idx,
        "frame_results": frame_records,
    }

    mapping = resolve_class_mapping(best_single["raw_class_id"], checkpoint_names=embedded_names)
    effective_conf = mean_conf if (has_strict_majority and mean_conf is not None) else best_single["confidence"]
    decision = evaluate_decision(
        detected=True,
        raw_class_id=mapping["raw_class_id"],
        provisional_prediction=mapping["provisional_label"],
        confidence=effective_conf,
        image_quality=best_single.get("image_quality"),
        egg_metadata=egg_metadata,
        mapping_verified=mapping["mapping_verified"],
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
        label=mapping["provisional_label"],
        class_id=mapping["raw_class_id"],
        confidence=float(effective_conf or 0.0),
        box_xyxy=det_obj_box,
    )
    overlay_lbl, overlay_col = _overlay_label_and_colour(
        decision["decision_status"],
        mapping["provisional_label"],
        mapping["raw_class_id"],
        effective_conf,
        analysis_mode=mode,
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
            "inference_ms": round(total_ms, 1),
            "annotated_image_b64": base64.b64encode(encode_jpeg(annotated)).decode(),
            "message": _format_summary_message(
                decision["decision_status"],
                mapping["provisional_label"],
                mapping["raw_class_id"],
                effective_conf,
                decision["confidence_level"],
                mode,
                detected_count=best_single.get("detected_count", 1),
            ),
            "multiframe": multiframe_summary,
            **decision,
        }
    )
    return best_single
