"""User-facing translation, canonical numerical formatting, and follow-up suggestions."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from src.assistant.schemas import Intent, RouteDecision


def format_pct(value: Optional[float]) -> Optional[str]:
    """Format a 0..1 fraction deterministically across UI and repeated chat turns."""
    if value is None:
        return None
    pct = round(float(value) * 100.0, 1)
    if abs(pct - round(pct)) < 0.05:
        return f"{int(round(pct))}%"
    return f"{pct:.1f}%"


def format_pct_from_100(value: Optional[float]) -> Optional[str]:
    """Format an already-0..100 percentage deterministically."""
    if value is None:
        return None
    pct = round(float(value), 1)
    if abs(pct - round(pct)) < 0.05:
        return f"{int(round(pct))}%"
    return f"{pct:.1f}%"


_DECISION_LABELS = {
    "en": {
        "fertile_prediction": "Accepted Prediction: Fertile",
        "infertile_prediction": "Accepted Prediction: Infertile",
        "inconclusive": "Inconclusive — needs re-scan or manual check",
        "poor_image_quality": "Poor Image Quality — retake in dark room",
        "no_egg_detected": "No Egg Detected",
        "unsupported_conditions": "Outside Validated Conditions",
        "unverified_mapping": "Provisional Result (Class Mapping Pending Verification)",
        "classification_unavailable": "Egg detected, but fertility classification is unavailable",
    },
    "msa_ar": {
        "fertile_prediction": "نتيجة مقبولة: مخصبة",
        "infertile_prediction": "نتيجة مقبولة: غير مخصبة",
        "inconclusive": "غير حاسمة — يُنصح بإعادة الفحص أو التحقق اليدوي",
        "poor_image_quality": "جودة الصورة غير كافية — أعد التصوير في إضاءة داكنة",
        "no_egg_detected": "لم يتم اكتشاف بيضة في الصورة",
        "unsupported_conditions": "ظروف خارج نطاق التحقق العلمي",
        "unverified_mapping": "توقع مبدئي (ترتيب الكلاسات بانتظار المراجعة)",
        "classification_unavailable": "تم كشف البيضة، لكن تصنيف الخصوبة غير متاح",
    },
    "egyptian_ar": {
        "fertile_prediction": "نتيجة مقبولة: مخصبة",
        "infertile_prediction": "نتيجة مقبولة: غير مخصبة",
        "inconclusive": "النتيجة مش حاسمة — الأفضل تعيد الفحص أو تفحص يدوي",
        "poor_image_quality": "جودة الصورة مش كافية للفحص",
        "no_egg_detected": "مفيش بيضة واضحة في الصورة",
        "unsupported_conditions": "البيضة خارج ظروف التحضين الموثّقة",
        "unverified_mapping": "توقع مبدئي (تصنيف الكلاسات لسه محتاج مراجعة خبير)",
        "classification_unavailable": "البيضة اتكشفت، بس تصنيف الخصوبة مش متاح حالياً",
    },
}

_WARNING_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "mock_mode_active": {
        "en": "Running in demo/mock mode (not real model weights)",
        "msa_ar": "النظام يعمل في الوضع التجريبي (ليس من أوزان الموديل الحقيقي)",
        "egyptian_ar": "دي نتيجة تجريبية (وضع محاكاة) ومش من الموديل الحقيقي",
    },
    "poor_image_quality": {
        "en": "Image quality is too poor for a reliable reading",
        "msa_ar": "جودة الصورة غير صالحة للاعتماد",
        "egyptian_ar": "جودة الصورة ضعيفة ومش مناسبة للاعتماد",
    },
    "image_quality_warnings": {
        "en": "Image lighting or framing needs adjustment",
        "msa_ar": "توجد ملاحظات على الإضاءة أو وضوح البيضة في الصورة",
        "egyptian_ar": "الإضاءة أو تصوير البيضة محتاج يتظبط شوية",
    },
    "unsupported_table_egg": {
        "en": "Commercial table eggs are outside the model's validated hatching use case",
        "msa_ar": "بيض المائدة التجاري خارج نطاق ظروف التحقق الموثّقة للموديل",
        "egyptian_ar": "بيض الأكل التجاري مش من الحالات اللي اتوثّق عليها الموديل",
    },
    "unsupported_not_incubated": {
        "en": "Egg was marked as not incubated (embryonic structures cannot be expected yet)",
        "msa_ar": "البيضة غير محضّنة؛ ولا تتكون تراكيب جنينية مرئية قبل التحضين",
        "egyptian_ar": "البيضة لسه ما اتحطتش في الحضانة، فطبيعي ما يبانش فيها علامات جنين",
    },
    "unsupported_refrigerated_storage": {
        "en": "Refrigerated storage places the egg outside normal incubation conditions",
        "msa_ar": "تخزين البيضة في الثلاجة يضعها خارج ظروف التحضين المعتمدة",
        "egyptian_ar": "حفظ البيضة في التلاجة بيخليها بره ظروف التفريخ العادية",
    },
    "early_incubation_day_below_5": {
        "en": "Incubation is earlier than day 5, when fertile eggs often appear clear",
        "msa_ar": "الفحص قبل اليوم الخامس من التحضين قد يبدو فيه البيض المخصب صافياً",
        "egyptian_ar": "الفحص قبل اليوم الخامس في التحضين ممكن يظهر فيه البيض المخصب فاضي",
    },
    "unknown_incubation_stage": {
        "en": "Incubation stage and egg source are unknown",
        "msa_ar": "مرحلة التحضين ومصدر البيضة غير معروفين",
        "egyptian_ar": "مش معروف البيضة في أنهي يوم تحضين ولا مصدرها",
    },
    "multiframe_unstable": {
        "en": "Consecutive camera frames gave inconsistent predictions",
        "msa_ar": "تفاوتت التوقعات بين الإطارات المتتالية للكاميرا",
        "egyptian_ar": "النتائج اختلفت بين اللقطات المتتالية بالكاميرا",
    },
    "unverified_class_mapping": {
        "en": "Label assignment is provisional and awaiting independent poultry-expert confirmation",
        "msa_ar": "تسمية الفئات مبدئية وبانتظار تأكيد خبير دواجن مستقل",
        "egyptian_ar": "تسمية التصنيف لسه مبدئية ومحتاجة تأكيد خبير دواجن مستقل",
    },
    "classification_unavailable": {
        "en": "Egg was detected, but EfficientNet-B0 fertility classification was unavailable",
        "msa_ar": "تم كشف البيضة، لكن مصنف EfficientNet-B0 لم يتمكن من تصنيف الخصوبة",
        "egyptian_ar": "البيضة اتكشفت، بس مصنف EfficientNet-B0 مقدرش يصنف الخصوبة",
    },
    "low_resolution": {
        "en": "Image resolution is too low",
        "msa_ar": "دقة الصورة منخفضة",
        "egyptian_ar": "جودة ودقة الصورة قليلة",
    },
    "severely_underexposed": {
        "en": "Image is too dark / underexposed",
        "msa_ar": "الصورة مظلمة جداً",
        "egyptian_ar": "الصورة ضلمة زيادة عن اللزوم",
    },
    "bright_background": {
        "en": "Room/background is too bright for dark-room candling",
        "msa_ar": "الخلفية أو الغرفة مضيئة أكثر من اللازم",
        "egyptian_ar": "الإضاءة في الخلفية أو الأوضة عالية زيادة",
    },
    "overexposed_glare": {
        "en": "Strong glare or overexposure detected",
        "msa_ar": "يوجد وهج أو سطوع زائد في الصورة",
        "egyptian_ar": "في لمعان أو إضاءة زيادة بتأثر على الصورة",
    },
    "blurry": {
        "en": "Camera focus is blurry",
        "msa_ar": "الصورة مهزوزة أو غير واضحة التركيز",
        "egyptian_ar": "الصورة مهزوزة ومش واضحة",
    },
    "low_contrast": {
        "en": "Image contrast is very low",
        "msa_ar": "التباين في الصورة منخفض",
        "egyptian_ar": "التباين في الصورة قليل",
    },
    "roi_overexposed": {
        "en": "Light through the egg region is overexposed / washed out",
        "msa_ar": "منطقة البيضة نفسها شديدة السطوع (تعريض زائد)",
        "egyptian_ar": "الإضاءة على البيضة نفسها شديدة زيادة عن اللزوم",
    },
    "roi_saturated": {
        "en": "Egg region has clipped white-out highlights obscuring internal detail",
        "msa_ar": "توجد مناطق مشبعة تماماً بالضوء داخل حدود البيضة",
        "egyptian_ar": "في أجزاء جوه البيضة مبيّضة من شدة النور",
    },
    "roi_underexposed": {
        "en": "Light does not pass clearly through the egg",
        "msa_ar": "الإضاءة المارة عبر البيضة ضعيفة جداً",
        "egyptian_ar": "النور اللي معدي من البيضة ضعيف جداً",
    },
    "roi_low_contrast": {
        "en": "Very low contrast inside the egg area",
        "msa_ar": "التباين داخل منطقة البيضة ضعيف",
        "egyptian_ar": "التفاصيل جوه البيضة تباينها قليل",
    },
    "roi_blurry": {
        "en": "The egg region is out of focus",
        "msa_ar": "منطقة البيضة غير واضحة التركيز (مهزوزة)",
        "egyptian_ar": "صورة البيضة نفسها مش فوكس ومهزوزة",
    },
    "egg_too_small": {
        "en": "Egg is too small in the frame — move the camera closer",
        "msa_ar": "حجم البيضة صغير جداً في الإطار — قرّب الكاميرا",
        "egyptian_ar": "البيضة صغيرة أوي في الكادر — قرّب الكاميرا شوية",
    },
    "partial_visibility": {
        "en": "Part of the egg is cut off at the frame edge",
        "msa_ar": "جزء من البيضة مقطوع عند حافة الصورة",
        "egyptian_ar": "طرف البيضة مقصوص من الصورة",
    },
    "background_interference": {
        "en": "Bright clutter or light leakage around the egg",
        "msa_ar": "تداخل ضوئي أو خلفية ساطعة حول البيضة",
        "egyptian_ar": "في نور أو زحمة في الخلفية حوالين البيضة",
    },
}


def _lang_bucket(lang: str, dialect: str) -> str:
    if lang != "ar":
        return "en"
    return "egyptian_ar" if dialect == "egyptian_ar" else "msa_ar"


def translate_decision_status(status: Optional[str], lang: str, dialect: str = "en") -> str:
    bucket = _lang_bucket(lang, dialect)
    key = status or "inconclusive"
    return _DECISION_LABELS[bucket].get(key, _DECISION_LABELS[bucket]["inconclusive"])


def translate_warning_reason(code: str, lang: str, dialect: str = "en") -> str:
    bucket = _lang_bucket(lang, dialect)
    clean = str(code or "").strip()
    if clean.startswith("quality:"):
        clean = clean.split(":", 1)[1]

    if clean in _WARNING_TRANSLATIONS:
        return _WARNING_TRANSLATIONS[clean][bucket]

    m = re.match(r"low_decision_confidence_below_(\d+)", clean)
    if m:
        thr = m.group(1)
        if bucket == "egyptian_ar":
            return f"نسبة الثقة أقل من الحد المطلوب للاعتماد ({thr}%)"
        if bucket == "msa_ar":
            return f"نسبة الثقة أقل من عتبة الاعتماد المطلوبة ({thr}%)"
        return f"Confidence is below the {thr}% acceptance threshold"

    return clean.replace("_", " ")


def build_user_facing_scan_facts(
    scan_summary: Optional[Dict[str, Any]],
    *,
    conversational_notes: Optional[Dict[str, Any]] = None,
    already_explained: Optional[Set[str]] = None,
    lang: str = "en",
    dialect: str = "en",
    wants_technical: bool = False,
) -> Dict[str, Any]:
    """Build concise, consistent, user-friendly facts for the assistant prompt."""
    if not scan_summary or not scan_summary.get("has_scan"):
        return {
            "has_scan": False,
            "note": "No egg scan has been performed in this session yet.",
        }

    explained = sorted(already_explained or set())
    if not scan_summary.get("detected"):
        out: Dict[str, Any] = {
            "has_scan": True,
            "detected": False,
            "status_summary": translate_decision_status("no_egg_detected", lang, dialect),
            "human_warnings": [
                translate_warning_reason(w, lang, dialect)
                for w in (scan_summary.get("warning_reasons") or [])
            ],
            "recommendations": list(scan_summary.get("recommendations") or []),
            "already_explained_for_this_scan": explained,
        }
        if conversational_notes:
            out["user_provided_egg_context"] = dict(conversational_notes)
        return out

    conf_display = format_pct(scan_summary.get("confidence"))
    thr_display = format_pct(scan_summary.get("acceptance_threshold") or 0.80)
    human_warnings = [
        translate_warning_reason(w, lang, dialect)
        for w in (scan_summary.get("warning_reasons") or [])
        if w != "unverified_class_mapping" or wants_technical or "mapping_discrepancy" not in (already_explained or set())
    ]

    pred_label = scan_summary.get("provisional_prediction") or scan_summary.get("prediction")
    if lang == "ar" and pred_label in ("Fertile", "Infertile"):
        pred_display = "مخصبة (Fertile — مبدئي)" if pred_label == "Fertile" else "غير مخصبة (Infertile — مبدئي)"
    else:
        pred_display = f"{pred_label} (provisional)"

    facts: Dict[str, Any] = {
        "has_scan": True,
        "detected": True,
        "analysis_mode": scan_summary.get("analysis_mode") or "flexible",
        "egg_scan_mode": scan_summary.get("egg_scan_mode") or "single",
        "is_mock_demo": bool(scan_summary.get("mock")),
        "decision_accepted": bool(scan_summary.get("decision_accepted")),
        "scientifically_verified": bool(scan_summary.get("scientifically_verified", False)),
        "status_summary": translate_decision_status(scan_summary.get("decision_status"), lang, dialect),
        "provisional_label": pred_display if scan_summary.get("classification_status") != "unavailable" else None,
        "confidence": conf_display,
        "classification_confidence": format_pct(
            scan_summary.get("classification_confidence")
            if scan_summary.get("classification_confidence") is not None
            else scan_summary.get("confidence")
        ),
        "detection_confidence": format_pct(scan_summary.get("detection_confidence")),
        "classification_status": scan_summary.get("classification_status") or "classified",
        "confidence_level": scan_summary.get("confidence_level") or "moderate",
        "acceptance_threshold": thr_display,
        "image_quality_status": scan_summary.get("image_quality_status") or "unknown",
        "input_mode": scan_summary.get("input_mode") or "upload",
        "human_warnings": human_warnings,
        "recommendations": list((scan_summary.get("recommendations") or [])[:4]),
        "already_explained_for_this_scan": explained,
    }

    dets = scan_summary.get("detections") or []
    if len(dets) > 1:
        facts["detected_eggs"] = [
            {
                "egg_number": int(d.get("index", i)) + 1,
                "label": d.get("provisional_prediction") or d.get("prediction"),
                "confidence": format_pct(d.get("confidence")),
                "confidence_level": d.get("confidence_level"),
            }
            for i, d in enumerate(dets)
        ]

    if scan_summary.get("egg_metadata"):
        facts["recorded_scan_metadata"] = scan_summary["egg_metadata"]
    if conversational_notes:
        facts["user_provided_egg_context"] = dict(conversational_notes)

    mf = scan_summary.get("multiframe")
    if mf:
        per_frame = []
        for fr in mf.get("frame_results") or []:
            per_frame.append(
                {
                    "frame": fr.get("frame_index"),
                    "detected": bool(fr.get("detected")),
                    "label": fr.get("provisional_prediction"),
                    "confidence": format_pct(fr.get("confidence")),
                }
            )
        facts["multiframe"] = {
            "frame_count": mf.get("frame_count"),
            "detected_frames": mf.get("detected_frames"),
            "stable": bool(mf.get("stable")),
            "agreement": format_pct(mf.get("agreement_ratio")),
            "mean_confidence": format_pct(mf.get("mean_confidence")),
            "per_frame": per_frame,
        }

    if wants_technical:
        facts["technical_fields"] = {
            "scan_id": scan_summary.get("scan_id"),
            "egg_scan_mode": scan_summary.get("egg_scan_mode") or "single",
            "secondary_candidates_count": len(scan_summary.get("secondary_candidates") or []),
            "secondary_candidates": list(scan_summary.get("secondary_candidates") or []),
            "decision_status_code": scan_summary.get("decision_status"),
            "raw_class_id": scan_summary.get("raw_class_id"),
            "serving_label": scan_summary.get("provisional_prediction") or scan_summary.get("prediction"),
            "checkpoint_label": scan_summary.get("checkpoint_label"),
            "mapping_verified": bool(scan_summary.get("mapping_verified")),
            "warning_codes": list(scan_summary.get("warning_reasons") or []),
            "model_identifier": scan_summary.get("model_identifier"),
            "model_version": scan_summary.get("model_version"),
            "model_sha256": scan_summary.get("model_sha256"),
            "inference_ms": scan_summary.get("inference_ms"),
        }

    return facts


def build_technical_details(
    route: RouteDecision,
    scan_summary: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Structured technical telemetry returned separately for optional UI expansion."""
    details: Dict[str, Any] = {
        "intent": route.primary_intent.value,
        "dialect": route.dialect,
        "response_style": route.response_style,
        "wants_technical_details": route.wants_technical_details,
    }
    if scan_summary and scan_summary.get("has_scan"):
        details["scan"] = {
            "scan_id": scan_summary.get("scan_id"),
            "detected": scan_summary.get("detected"),
            "decision_status": scan_summary.get("decision_status"),
            "decision_accepted": scan_summary.get("decision_accepted"),
            "raw_class_id": scan_summary.get("raw_class_id"),
            "provisional_prediction": scan_summary.get("provisional_prediction") or scan_summary.get("prediction"),
            "checkpoint_label": scan_summary.get("checkpoint_label"),
            "confidence": format_pct(scan_summary.get("confidence")),
            "acceptance_threshold": format_pct(scan_summary.get("acceptance_threshold")),
            "mapping_verified": bool(scan_summary.get("mapping_verified")),
            "image_quality_status": scan_summary.get("image_quality_status"),
            "warning_reasons": list(scan_summary.get("warning_reasons") or []),
            "inference_ms": scan_summary.get("inference_ms"),
            "model_version": scan_summary.get("model_version"),
            "model_sha256": scan_summary.get("model_sha256"),
            "mock": bool(scan_summary.get("mock")),
        }
    return details


def build_followup_suggestions(
    route: RouteDecision,
    scan_summary: Optional[Dict[str, Any]],
    lang: str,
    dialect: str,
) -> List[str]:
    """Deterministic, concise contextual follow-up suggestions (zero extra LLM calls)."""
    has_scan = bool(scan_summary and scan_summary.get("has_scan") and scan_summary.get("detected"))
    intent = route.primary_intent
    is_egy = lang == "ar" and dialect == "egyptian_ar"

    if lang == "ar":
        if intent in (Intent.CURRENT_SCAN, Intent.RECOMMENDATIONS):
            if not has_scan:
                return (
                    ["إزاي أصور البيضة صح بالتشميع؟", "إيه أسباب عدم إخصاب البيض؟"]
                    if is_egy
                    else ["كيف ألتقط صورة تشميع صحيحة؟", "ما أسباب عدم إخصاب البيض؟"]
                )
            return (
                [
                    "طب أعمل إيه عشان أتأكد من البيضة دي؟",
                    "الموديل ده شغال إزاي وهل نقدر نعتمد عليه؟",
                    "إيه الفرق بين عدم الإخصاب وموت الجنين المبكر؟",
                ]
                if is_egy
                else [
                    "ما الخطوة التالية الموصى بها لهذه البيضة؟",
                    "كيف يعمل هذا النموذج وما حدوده؟",
                    "ما الفرق بين عدم الإخصاب وموت الجنين المبكر؟",
                ]
            )
        if intent in (Intent.DATASET_STATS, Intent.DATASET_CLEANING):
            return (
                ["الموديل ده اتدرب على إيه؟", "إيه تقييم الموديل على مجموعة الاختبار؟"]
                if is_egy
                else ["كيف تم تدريب النموذج؟", "ما نتائج تقييم النموذج على مجموعة الاختبار؟"]
            )
        if intent in (Intent.INFERTILITY_CAUSES, Intent.EMBRYO_DEVELOPMENT, Intent.INCUBATION, Intent.CANDLING_INTERPRETATION, Intent.SCIENTIFIC_FERTILITY):
            return (
                ["أفحص البيضة في الحضانة في أنهي يوم؟", "إزاي أظبط درجة الحرارة والرطوبة؟"]
                if is_egy
                else ["ما أفضل يوم لفحص البيض بالتشميع؟", "ما درجة الحرارة والرطوبة المناسبة للتحضين؟"]
            )
        return (
            ["عندنا كام صورة في الداتا؟", "إزاي أصور البيضة صح؟"]
            if is_egy
            else ["كم عدد الصور في قاعدة البيانات؟", "كيف ألتقط صورة تشميع واضحة؟"]
        )

    if intent in (Intent.CURRENT_SCAN, Intent.RECOMMENDATIONS):
        if not has_scan:
            return ["How do I take a good candling photo?", "What causes chicken egg infertility?"]
        return [
            "What should I do next with this egg?",
            "How does the model work and what are its limits?",
            "What is the difference between infertility and early embryo death?",
        ]
    if intent in (Intent.DATASET_STATS, Intent.DATASET_CLEANING):
        return ["How was the model trained?", "What metrics are available on the test split?"]
    if intent in (Intent.INFERTILITY_CAUSES, Intent.EMBRYO_DEVELOPMENT, Intent.INCUBATION, Intent.CANDLING_INTERPRETATION, Intent.SCIENTIFIC_FERTILITY):
        return ["Which incubation day is best for candling?", "What temperature and humidity do eggs need?"]
    return ["How many images are in the dataset?", "How do I take a good candling scan?"]
