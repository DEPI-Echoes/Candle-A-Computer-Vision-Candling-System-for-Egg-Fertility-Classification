"""Deterministic read-only tools for interpreting ScanContext and scan history."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.serving_config import ACCEPTANCE_CONF_THRESHOLD

LOW_CONFIDENCE_THRESHOLD = ACCEPTANCE_CONF_THRESHOLD


def summarize_scan(scan: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize a ScanContext dictionary into explicit verified facts."""
    if not scan:
        return {
            "has_scan": False,
            "detected": False,
            "prediction": None,
            "provisional_prediction": None,
            "raw_class_id": None,
            "decision_status": "no_egg_detected",
            "decision_accepted": False,
            "scientifically_verified": False,
            "analysis_mode": None,
            "egg_scan_mode": "single",
            "confidence": None,
            "confidence_pct": None,
            "confidence_level": "none",
            "low_confidence": False,
            "mock": False,
            "scan_id": None,
            "image_quality_status": None,
            "quality_warnings": [],
            "warning_reasons": [],
            "recommendations": [],
            "detections": [],
            "secondary_candidates": [],
            "detected_count": 0,
            "egg_metadata": None,
            "multiframe": None,
            "summary": "No egg scan has been performed in the current session yet.",
        }

    detected = bool(scan.get("detected"))
    prediction = scan.get("prediction") if detected else None
    provisional = scan.get("provisional_prediction") or prediction
    conf = scan.get("confidence") if detected else None
    conf_pct = round(float(conf) * 100, 1) if conf is not None else None
    accept_thr = float(scan.get("acceptance_threshold") or LOW_CONFIDENCE_THRESHOLD)
    low_conf = bool(detected and conf is not None and float(conf) < accept_thr)
    is_mock = bool(scan.get("mock", False))
    decision_status = scan.get("decision_status") or (
        "no_egg_detected" if not detected else ("inconclusive" if low_conf else "unverified_mapping")
    )
    decision_accepted = bool(scan.get("decision_accepted", False))
    warning_reasons = list(scan.get("warning_reasons") or [])
    recommendations = list(scan.get("recommendations") or [])

    if not detected:
        summary = "A scan was attempted, but no egg was detected (or the image failed the dark-background candling check)."
    elif scan.get("classification_status") == "unavailable" or not prediction:
        det_c = scan.get("detection_confidence")
        det_str = f" (detection confidence {round(float(det_c) * 100)}%)" if det_c is not None else ""
        summary = f"An egg was detected{det_str}, but EfficientNet-B0 fertility classification was unavailable."
    else:
        mode_tag = " [MOCK/DEMO MODE - NOT REAL MODEL OUTPUT]" if is_mock else " [REAL TWO-STAGE PIPELINE]"
        status_tag = "ACCEPTED" if decision_accepted else f"NOT ACCEPTED ({decision_status})"
        det_c = scan.get("detection_confidence")
        det_part = f", detection_confidence={round(float(det_c) * 100)}%" if det_c is not None else ""
        summary = (
            f"EfficientNet-B0 classification: {provisional} (class_id={scan.get('raw_class_id')}) "
            f"with {conf_pct:.0f}% classification confidence{det_part}{mode_tag}; Application Decision: {status_tag}."
        )
        if warning_reasons:
            summary += f" Warnings: {', '.join(warning_reasons)}."

    return {
        "has_scan": True,
        "detected": detected,
        "prediction": prediction,
        "provisional_prediction": provisional,
        "checkpoint_label": scan.get("checkpoint_label"),
        "raw_class_id": scan.get("raw_class_id"),
        "mapping_verified": bool(scan.get("mapping_verified", False)),
        "mapping_warning": scan.get("mapping_warning"),
        "decision_status": decision_status,
        "decision_accepted": decision_accepted,
        "scientifically_verified": bool(scan.get("scientifically_verified", False)),
        "analysis_mode": scan.get("analysis_mode") or "flexible",
        "egg_scan_mode": scan.get("egg_scan_mode") or "single",
        "confidence_level": scan.get("confidence_level") or ("high" if conf is not None and float(conf) >= accept_thr else ("moderate" if conf is not None and float(conf) >= 0.5 else ("low" if detected else "none"))),
        "acceptance_threshold": accept_thr,
        "quality_warnings": list(scan.get("quality_warnings") or []),
        "warning_reasons": warning_reasons,
        "recommendations": recommendations,
        "detections": list(scan.get("detections") or []),
        "secondary_candidates": list(scan.get("secondary_candidates") or []),
        "detected_count": int(scan.get("detected_count") if scan.get("detected_count") is not None else (1 if detected else 0)),
        "confidence": float(conf) if conf is not None else None,
        "confidence_pct": conf_pct,
        "detection_confidence": scan.get("detection_confidence"),
        "detection_confidence_pct": (
            round(float(scan["detection_confidence"]) * 100, 1)
            if scan.get("detection_confidence") is not None
            else None
        ),
        "classification_confidence": scan.get("classification_confidence") if scan.get("classification_confidence") is not None else (float(conf) if conf is not None else None),
        "classification_confidence_pct": conf_pct,
        "classifier_probabilities": scan.get("classifier_probabilities"),
        "classification_status": scan.get("classification_status"),
        "detector_version": scan.get("detector_version"),
        "classifier_version": scan.get("classifier_version"),
        "input_mode": scan.get("input_mode"),
        "low_confidence": low_conf,
        "mock": is_mock,
        "scan_id": scan.get("scan_id"),
        "box_xyxy": scan.get("box_xyxy"),
        "image_width": scan.get("image_width"),
        "image_height": scan.get("image_height"),
        "inference_ms": scan.get("inference_ms"),
        "model_identifier": scan.get("model_identifier"),
        "model_sha256": scan.get("model_sha256"),
        "model_version": scan.get("model_version"),
        "class_mapping_used": scan.get("class_mapping_used"),
        "scan_timestamp": scan.get("scan_timestamp"),
        "image_quality_status": scan.get("image_quality_status"),
        "image_quality": scan.get("image_quality"),
        "egg_metadata": scan.get("egg_metadata"),
        "multiframe": scan.get("multiframe"),
        "summary": summary,
    }


def compare_scans(
    current_scan: Optional[Dict[str, Any]],
    scan_history: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Compare the current scan with the immediately preceding distinct scan if available."""
    history = [s for s in (scan_history or []) if s]
    cur = summarize_scan(current_scan)
    if not cur["has_scan"]:
        return {
            "comparable": False,
            "reason": "no_current_scan",
            "current": cur,
            "previous": None,
        }

    cur_id = cur.get("scan_id")
    previous_raw: Optional[Dict[str, Any]] = None
    for s in reversed(history):
        if cur_id and s.get("scan_id") == cur_id:
            continue
        if s is current_scan:
            continue
        # If neither has scan_id, skip exact duplicate at the tail
        if not cur_id and s == current_scan and previous_raw is None:
            continue
        previous_raw = s
        break

    if previous_raw is None:
        return {
            "comparable": False,
            "reason": "no_previous_scan",
            "current": cur,
            "previous": None,
        }

    prev = summarize_scan(previous_raw)
    conf_diff = None
    if cur["confidence_pct"] is not None and prev["confidence_pct"] is not None:
        conf_diff = round(cur["confidence_pct"] - prev["confidence_pct"], 1)

    cur_ver = cur.get("model_version") or cur.get("model_sha256")
    prev_ver = prev.get("model_version") or prev.get("model_sha256")
    different_versions = bool(cur_ver and prev_ver and cur_ver != prev_ver)

    return {
        "comparable": True,
        "reason": "ok",
        "current": cur,
        "previous": prev,
        "same_prediction": cur["prediction"] == prev["prediction"],
        "confidence_diff_pct": conf_diff,
        "any_mock": cur["mock"] or prev["mock"],
        "different_model_versions": different_versions,
        "current_model_version": cur_ver,
        "previous_model_version": prev_ver,
    }
