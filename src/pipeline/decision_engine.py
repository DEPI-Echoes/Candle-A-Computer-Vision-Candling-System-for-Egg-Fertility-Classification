"""Application-level Decision Engine separating two-stage CV output from scientific acceptance.

Supports three configurable analysis modes:
- flexible: Default for everyday real-world capture. Never blocks prediction display over
  ambient lighting, off-center framing, or background objects, while preserving honest
  uncertainty and scientific verification status (`decision_accepted`, `scientifically_verified`).
- scientific: Preserves strict laboratory thresholds (quality gate, >=80% classification
  confidence, operating conditions, multi-frame stability, and class-mapping verification).
- debug: Mirrors Flexible display rules while exposing extended telemetry.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from src.serving_config import (
    ACCEPTANCE_CONF_THRESHOLD,
    FLEXIBLE_CONF_THRESHOLD,
    HIGH_CONF_THRESHOLD,
    MODERATE_CONF_THRESHOLD,
)


class AnalysisMode(str, Enum):
    FLEXIBLE = "flexible"
    SCIENTIFIC = "scientific"
    DEBUG = "debug"


class DecisionStatus(str, Enum):
    FERTILE_PREDICTION = "fertile_prediction"
    INFERTILE_PREDICTION = "infertile_prediction"
    INCONCLUSIVE = "inconclusive"
    POOR_IMAGE_QUALITY = "poor_image_quality"
    NO_EGG_DETECTED = "no_egg_detected"
    UNSUPPORTED_CONDITIONS = "unsupported_conditions"
    UNVERIFIED_MAPPING = "unverified_mapping"
    CLASSIFICATION_UNAVAILABLE = "classification_unavailable"


def normalize_analysis_mode(mode: Optional[str]) -> str:
    val = str(mode or AnalysisMode.FLEXIBLE.value).strip().lower()
    if val in (AnalysisMode.FLEXIBLE.value, AnalysisMode.SCIENTIFIC.value, AnalysisMode.DEBUG.value):
        return val
    return AnalysisMode.FLEXIBLE.value


def classify_confidence_level(
    confidence: Optional[float],
    detection_threshold: float = FLEXIBLE_CONF_THRESHOLD,
) -> str:
    """Categorize raw detector confidence without modifying or inflating the score."""
    if confidence is None or float(confidence) < detection_threshold:
        return "none"
    val = float(confidence)
    if val >= HIGH_CONF_THRESHOLD:
        return "high"
    if val >= MODERATE_CONF_THRESHOLD:
        return "moderate"
    return "low"


def evaluate_decision(
    *,
    detected: bool,
    raw_class_id: Optional[int],
    provisional_prediction: Optional[str],
    confidence: Optional[float],
    image_quality: Optional[Dict[str, Any]],
    egg_metadata: Optional[Dict[str, Any]],
    mapping_verified: bool,
    mock: bool,
    multiframe_summary: Optional[Dict[str, Any]] = None,
    accept_threshold: float = ACCEPTANCE_CONF_THRESHOLD,
    analysis_mode: str = AnalysisMode.SCIENTIFIC.value,
    detection_threshold: Optional[float] = None,
    detection_confidence: Optional[float] = None,
    classification_confidence: Optional[float] = None,
    classification_available: bool = True,
) -> Dict[str, Any]:
    """Compute application decision status, confidence band, advisory quality warnings, and recommendations."""
    mode = normalize_analysis_mode(analysis_mode)
    is_flexible = mode in (AnalysisMode.FLEXIBLE.value, AnalysisMode.DEBUG.value)
    det_thr = float(
        detection_threshold
        if detection_threshold is not None
        else (FLEXIBLE_CONF_THRESHOLD if is_flexible else 0.25)
    )
    eff_fertility_conf = (
        classification_confidence if classification_confidence is not None else confidence
    )
    if not classification_available:
        eff_fertility_conf = None

    warnings: List[str] = []
    quality_warnings: List[str] = []
    recommendations: List[str] = []

    if mock:
        warnings.append("mock_mode_active")
        recommendations.append(
            "Disable CANDLE_MOCK and load weights/best.pt + effnet_best.pt for real two-stage inference."
        )

    quality = image_quality or {}
    q_status = quality.get("status", "good")
    q_issues = list(quality.get("issues") or [])
    q_recs = list(quality.get("recommendations") or [])

    if q_status == "poor":
        warnings.append("poor_image_quality")
    elif q_status == "warning" or q_issues:
        warnings.append("image_quality_warnings")
    for issue in q_issues:
        code = f"quality:{issue}"
        warnings.append(code)
        quality_warnings.append(code)
    for rec in q_recs:
        if rec not in recommendations:
            recommendations.append(rec)

    meta = egg_metadata or {}
    egg_source = str(meta.get("egg_source") or "unknown").lower()
    inc_status = str(meta.get("incubation_status") or "unknown").lower()
    storage = str(meta.get("storage_condition") or "unknown").lower()
    inc_day = meta.get("incubation_day")

    unsupported_reasons: List[str] = []
    if egg_source == "table_egg":
        unsupported_reasons.append("unsupported_table_egg")
        recommendations.append(
            "Model training provenance does not verify commercial table eggs; treat predictions as provisional."
        )
    if inc_status == "not_incubated":
        unsupported_reasons.append("unsupported_not_incubated")
        recommendations.append(
            "Visible embryonic structures cannot form before incubation; candling typically becomes informative around days 5-7."
        )
    if storage == "refrigerated":
        unsupported_reasons.append("unsupported_refrigerated_storage")
        recommendations.append(
            "Refrigerated storage places the egg outside normal incubation conditions; cold storage does not itself prove infertility."
        )
    if inc_day is not None and isinstance(inc_day, (int, float)) and inc_day < 5:
        unsupported_reasons.append("early_incubation_day_below_5")
        recommendations.append(
            "Candling before day 5 frequently shows no visible vessels even in fertile eggs; re-candle around days 5-7."
        )
    if inc_status == "unknown" and egg_source == "unknown" and not is_flexible:
        warnings.append("unknown_incubation_stage")

    warnings.extend(unsupported_reasons)

    multiframe_unstable = False
    if multiframe_summary is not None and not multiframe_summary.get("stable", True):
        multiframe_unstable = True
        warnings.append("multiframe_unstable")
        recommendations.append(
            "Predictions varied across frames; stabilize the egg and camera and consider re-capturing."
        )

    if detected and (not classification_available or raw_class_id is None):
        warnings.append("classification_unavailable")
        recommendations.append(
            "Egg was detected, but the EfficientNet-B0 fertility classifier could not classify the ROI. Verify effnet_best.pt is loaded."
        )

    conf_level = classify_confidence_level(
        eff_fertility_conf if (detected and classification_available) else None,
        detection_threshold=0.0,
    )
    low_conf = bool(
        detected
        and classification_available
        and eff_fertility_conf is not None
        and float(eff_fertility_conf) < accept_threshold
    )
    if low_conf:
        warnings.append(f"low_decision_confidence_below_{int(round(accept_threshold * 100))}")
        if is_flexible:
            recommendations.append(
                f"{conf_level.capitalize()}-confidence classification ({eff_fertility_conf * 100:.0f}%); a clearer transmitted-light photo may improve reliability."
            )
        else:
            recommendations.append(
                f"Classification confidence ({eff_fertility_conf * 100:.0f}%) is below the {accept_threshold * 100:.0f}% acceptance threshold; re-scan under darker ambient light or confirm manually."
            )

    if not mapping_verified:
        warnings.append("unverified_class_mapping")
        recommendations.append(
            "Provisional model label awaits independent poultry-expert biological confirmation."
        )

    if not detected:
        status = DecisionStatus.NO_EGG_DETECTED
        if "Ensure an egg is clearly visible in the image." not in recommendations:
            recommendations.append("Ensure an egg is clearly visible in the image.")
    elif not classification_available or raw_class_id is None:
        status = DecisionStatus.CLASSIFICATION_UNAVAILABLE
    elif is_flexible:
        # In Flexible/Debug modes, ambient lighting / background clutter never block prediction display
        if unsupported_reasons:
            status = DecisionStatus.UNSUPPORTED_CONDITIONS
        elif q_status == "poor":
            status = DecisionStatus.POOR_IMAGE_QUALITY
        elif multiframe_unstable:
            status = DecisionStatus.INCONCLUSIVE
        elif low_conf:
            status = DecisionStatus.INCONCLUSIVE
        elif not mapping_verified:
            status = DecisionStatus.UNVERIFIED_MAPPING
        elif provisional_prediction == "Fertile":
            status = DecisionStatus.FERTILE_PREDICTION
        elif provisional_prediction == "Infertile":
            status = DecisionStatus.INFERTILE_PREDICTION
        else:
            status = DecisionStatus.INCONCLUSIVE
    else:
        # Strict Scientific Mode
        if q_status == "poor":
            status = DecisionStatus.POOR_IMAGE_QUALITY
        elif multiframe_unstable:
            status = DecisionStatus.INCONCLUSIVE
        elif unsupported_reasons:
            status = DecisionStatus.UNSUPPORTED_CONDITIONS
        elif low_conf:
            status = DecisionStatus.INCONCLUSIVE
        elif not mapping_verified:
            status = DecisionStatus.UNVERIFIED_MAPPING
        elif provisional_prediction == "Fertile":
            status = DecisionStatus.FERTILE_PREDICTION
        elif provisional_prediction == "Infertile":
            status = DecisionStatus.INFERTILE_PREDICTION
        else:
            status = DecisionStatus.INCONCLUSIVE

    decision_accepted = status in (DecisionStatus.FERTILE_PREDICTION, DecisionStatus.INFERTILE_PREDICTION)
    scientifically_verified = bool(decision_accepted and mapping_verified)

    return {
        "analysis_mode": mode,
        "decision_status": status.value,
        "decision_accepted": decision_accepted,
        "scientifically_verified": scientifically_verified,
        "operating_conditions_supported": len(unsupported_reasons) == 0,
        "confidence_level": conf_level,
        "acceptance_threshold": float(accept_threshold),
        "quality_status": q_status,
        "quality_warnings": list(dict.fromkeys(quality_warnings)),
        "warning_reasons": list(dict.fromkeys(warnings)),
        "recommendations": list(dict.fromkeys(recommendations)),
    }
