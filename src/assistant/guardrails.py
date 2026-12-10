"""Post-generation grounding, anti-attribution, and readability guardrails."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.assistant.presentation import translate_decision_status, translate_warning_reason

_FAKE_METRIC_RE = re.compile(
    r"\b(?:accuracy|precision|recall|f1|map(?:@?50)?)\s*(?:is|of|=|:)?\s*\d{2,3}(?:\.\d+)?\s*%|\b\d{2,3}(?:\.\d+)?\s*%\s*(?:accuracy|accurate|دقة)\b",
    re.IGNORECASE,
)

_ASSERTIVE_VISUAL_RE = re.compile(
    r"(?:"
    r"i (?:can )?see (?:blood vessels|an embryo|a blood ring|vessels) in (?:this|your) (?:image|photo|egg)|"
    r"your (?:image|photo) clearly shows (?:blood vessels|an embryo|a blood ring)|"
    r"أرى أوعية دموية في (?:هذه )?الصورة|"
    r"تظهر في صورتك أوعية دموية|"
    r"الصورة تُظهر بوضوح وجود جنين"
    r")",
    re.IGNORECASE,
)

_UNSUPPORTED_ATTRIBUTION_RE = re.compile(
    r"(?:"
    r"(?:yolo|the model|classifier|system)\s+(?:classified|predicted|labeled|marked)\s+(?:the |this )?egg\s+as\s+\w+\s+because\s+(?:it |the egg )?(?:appeared|looked|was|is)\s+(?:transparent|clear|bright|glowing|dark|opaque)|"
    r"(?:because|since)\s+(?:the egg|it)\s+(?:looks|appears|is)\s+(?:transparent|evenly glowing|clear),?\s*(?:yolo|the model)\s+(?:classified|predicted)|"
    r"(?:الموديل|النظام|النموذج)\s+(?:صنّف|صنف|اعتبر|توقع)\s+(?:أن\s+)?(?:البيضة|هذه البيضة)\s+(?:(?:بـ|على أنها|أنها)?\s*)?(?:غير\s+|مش\s+)?\w+\s+(?:بسبب\s+)?(?:لأنها|لانها|عشان)\s+(?:تبدو\s+|تظهر\s+|شكلها\s+|باين عليها\s+)?(?:شفافة|مضيئة|ساطعة|صافية|غامقة)|"
    r"(?:صنّفها|صنفها|قال عليها)\s+(?:مخصبة|غير مخصبة|مش مخصبة)\s+(?:لأنها|لانها|عشان)\s+(?:شفافة|منورة|صافية|مضيئة)"
    r")",
    re.IGNORECASE,
)

_INTERNAL_DECISION_STATUS_TOKENS = (
    "fertile_prediction",
    "infertile_prediction",
    "poor_image_quality",
    "no_egg_detected",
    "unsupported_conditions",
    "unverified_mapping",
)

_INTERNAL_WARNING_TOKENS = (
    "mock_mode_active",
    "image_quality_warnings",
    "unsupported_table_egg",
    "unsupported_not_incubated",
    "unsupported_refrigerated_storage",
    "early_incubation_day_below_5",
    "unknown_incubation_stage",
    "multiframe_unstable",
    "unverified_class_mapping",
    "roi_overexposed",
    "roi_saturated",
    "roi_underexposed",
    "roi_low_contrast",
    "roi_blurry",
    "egg_too_small",
    "partial_visibility",
    "background_interference",
    "bright_background",
    "overexposed_glare",
    "severely_underexposed",
    "low_resolution",
)

_INTERNAL_DEV_IDENTIFIERS = (
    "serving_config.py",
    "decision_accepted",
    "decision_status",
    "raw_class_id",
    "mapping_verified",
    "warning_reasons",
)


def _sanitize_internal_identifiers(
    text: str,
    *,
    language: str,
    dialect: str,
) -> Tuple[str, bool]:
    out = text
    changed = False

    for status_tok in _INTERNAL_DECISION_STATUS_TOKENS:
        pat = re.compile(rf"`?{re.escape(status_tok)}`?", re.IGNORECASE)
        if pat.search(out):
            out = pat.sub(translate_decision_status(status_tok, language, dialect), out)
            changed = True

    for warn_tok in _INTERNAL_WARNING_TOKENS:
        pat = re.compile(rf"`?(?:quality:)?{re.escape(warn_tok)}`?", re.IGNORECASE)
        if pat.search(out):
            out = pat.sub(translate_warning_reason(warn_tok, language, dialect), out)
            changed = True

    low_conf_pat = re.compile(r"`?low_decision_confidence_below_(\d+)`?", re.IGNORECASE)
    if low_conf_pat.search(out):
        out = low_conf_pat.sub(
            lambda m: translate_warning_reason(f"low_decision_confidence_below_{m.group(1)}", language, dialect),
            out,
        )
        changed = True

    dev_map = {
        "serving_config.py": ("إعدادات التسمية الحالية" if language == "ar" else "the active serving configuration"),
        "decision_accepted": ("اعتماد النتيجة" if language == "ar" else "decision acceptance"),
        "decision_status": ("حالة النتيجة" if language == "ar" else "result status"),
        "raw_class_id": ("التصنيف الداخلي" if language == "ar" else "the internal class index"),
        "mapping_verified": ("تأكيد تسمية التصنيفات" if language == "ar" else "label-mapping verification"),
        "warning_reasons": ("أسباب التنبيه" if language == "ar" else "warnings"),
    }
    for key in _INTERNAL_DEV_IDENTIFIERS:
        pat = re.compile(rf"`?{re.escape(key)}`?", re.IGNORECASE)
        if pat.search(out):
            out = pat.sub(dev_map[key], out)
            changed = True

    return out, changed


def apply_guardrails(
    answer: str,
    *,
    language: str,
    scan_summary: Optional[Dict[str, Any]] = None,
    needs_scan: bool = False,
    allow_metric_numbers: bool = False,
    dialect: str = "en",
    wants_technical: bool = False,
) -> Tuple[str, List[str]]:
    """Verify mock disclosure, block unsupported YOLO attribution, and sanitize technical tokens."""
    warnings: List[str] = []
    out = (answer or "").strip()

    # 1. Enforce mock-mode disclosure if scan is mock and response doesn't clearly disclose it
    if needs_scan and scan_summary and scan_summary.get("has_scan") and scan_summary.get("mock"):
        has_disclosure = bool(
            re.search(r"mock|demo|placeholder|تجريبي|وهمي|افتراضي|محاكاة", out, re.IGNORECASE)
        )
        if not has_disclosure:
            warnings.append("added_mock_disclosure")
            note = (
                "⚠️ ملاحظة مهمة: هذه النتيجة صادرة في **وضع المحاكاة (Mock / Demo)** وليست ناتج الموديل الحقيقي."
                if language == "ar"
                else "⚠️ Important: This prediction was generated in **MOCK (demo) mode** and is NOT a real model prediction."
            )
            out = f"{note}\n\n{out}"

    # 2. Prevent claiming direct observation of vessels/embryo inside user's photo
    if _ASSERTIVE_VISUAL_RE.search(out):
        warnings.append("flagged_unsupported_visual_claim")
        clarification = (
            "\n\nملاحظة: الموديل بيعطي تصنيف ونسبة ثقة فقط، ومش بيفحص الأوعية الدموية أو الجنين جوه الصورة بشكل مباشر."
            if language == "ar" and dialect == "egyptian_ar"
            else (
                "\n\nملاحظة علمية: الموديل يعطي تصنيفاً ونسبة ثقة فقط، ولا يفحص الأوعية الدموية أو الجنين مباشرة داخل الصورة."
                if language == "ar"
                else "\n\nNote: The two-stage pipeline (YOLO + EfficientNet-B0) outputs only a bounding box, class label, and confidence scores; it does not directly verify blood vessels or embryo structures inside your specific photo."
            )
        )
        out = out + clarification

    # 3. Prevent unsupported YOLO feature-attribution claims ("classified because it looked transparent/bright")
    if _UNSUPPORTED_ATTRIBUTION_RE.search(out):
        warnings.append("flagged_unsupported_attribution")
        attr_note = (
            "\n\nتوضيح مهم: الموديل مبيوضحش هو اعتمد على إيه جوه الصورة بالظبط (زي الشفافية أو الإضاءة)، ومخرجاته مجرد تصنيف ونسبة ثقة مش إثبات بصري للسبب."
            if language == "ar" and dialect == "egyptian_ar"
            else (
                "\n\nتوضيح علمي: النموذج لا يوضح الخصائص البصرية التي استند إليها داخل الصورة (مثل الشفافية أو السطوع)، فهو يخرج تصنيفاً ونسبة ثقة فقط دون تفسير بصري موثّق."
                if language == "ar"
                else "\n\nClarification: The model does not explain which visual cues (such as transparency or brightness) drove its prediction; it outputs only a bounding box, label, and confidence scores."
            )
        )
        out = out + attr_note

    # 4. Guard against fabricated model accuracy percentages
    if not allow_metric_numbers and _FAKE_METRIC_RE.search(out):
        warnings.append("flagged_unverified_accuracy_claim")
        disclaimer = (
            "\n\nتنبيه: لا تتوفر قياسات دقة مستقلة وموثوقة على أرض الواقع للموديل الحالي."
            if language == "ar"
            else "\n\nNote: Independent, verified real-world accuracy metrics are not available for this model."
        )
        out = out + disclaimer

    # 5. Strip/translate leaked internal snake_case identifiers in ordinary non-technical answers
    if not wants_technical:
        sanitized, changed = _sanitize_internal_identifiers(out, language=language, dialect=dialect)
        if changed:
            out = sanitized
            warnings.append("sanitized_internal_identifiers")

    return out, warnings
