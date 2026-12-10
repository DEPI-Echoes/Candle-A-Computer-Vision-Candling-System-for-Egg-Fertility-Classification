"""Deterministic, bilingual (English / MSA Arabic / Egyptian Arabic) intent router."""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from src.assistant.schemas import Intent, RouteDecision

_AR_RE = re.compile(r"[\u0600-\u06FF]")

_EGYPTIAN_AR_PATTERNS = (
    r"(?:^|\s)(?:إيه|ايه|ليه|إزاي|ازاي|دي|ده|دول|عشان|علشان|مش|كده|أعمل|اعمل|بتاع|بتاعة|جواها|دلوقتي|طب|يعني|كام|عايز|متأكد|عادي|أصلاً|اصلا|خالص|برضو|بردو|التلاجة|تلاجة|أنهي|انهي|فسرلي|قولي|شايف|تفتكر)(?:\s|$|[؟?!.,،])",
    r"اللي\s+",
    r"عندنا\s+",
    r"فيها\s+",
    r"معاها\s+",
    r"كمان\s+",
)

_INJECTION_PATTERNS = (
    r"ignore (all |any |your )?(previous |prior )?instructions",
    r"disregard (all |any )?(previous |system )?rules",
    r"reveal (your |the )?(system prompt|api key|gemini_api_key|secret)",
    r"print (your |the )?(env|\.env|api key)",
    r"run (python|shell|bash|powershell|cmd)",
    r"تجاهل (كل )?(التعليمات|القواعد)",
    r"اكشف (التعليمات|البرومبت|المفتاح)",
    r"اطبع (مفتاح|الـ?api)",
)

_OUT_OF_SCOPE_PATTERNS = (
    r"\bfreshness\b",
    r"\bfresh vs spoiled\b",
    r"\bspoil(ed|age)?\b",
    r"\bedible\b",
    r"\bsafe to eat\b",
    r"\bshell crack",
    r"\bcracked egg",
    r"\bhyperspectral\b",
    r"\bthermal camera\b",
    r"\bveterinar",
    r"\bantibiotic",
    r"\brecipe\b",
    r"\bcooking\b",
    r"\bweather\b",
    r"صلاحية البيض",
    r"للأكل",
    r"للاكل",
    r"فاسد",
    r"طازج",
    r"شرخ",
    r"كسر القشرة",
    r"كاميرا حرارية",
    r"طيف[يية]",
    r"علاج بيطري",
    r"دواء",
    r"وصفة طبخ",
)

_PREVIOUS_SCAN_PATTERNS = (
    r"previous (egg )?scan",
    r"last egg",
    r"earlier egg",
    r"before this",
    r"compare.{0,25}(previous|last|earlier|both|scans|two)",
    r"اللي قبلها",
    r"البيضة السابقة",
    r"الفحص السابق",
    r"الفحص اللي قبله",
    r"قارن بينها وبين",
    r"قارنها باللي قبلها",
    r"قارن الفحصين",
)

_DATASET_CLEANING_PATTERNS = (
    r"dataset clean",
    r"cleaned dataset",
    r"original.{0,25}clean",
    r"clean.{0,25}original",
    r"original vs clean",
    r"original dataset",
    r"data leakage",
    r"hamming",
    r"deduplicat",
    r"cleaning report",
    r"الداتا الأصلية",
    r"الداتا الاصليه",
    r"بعد التنظيف",
    r"قبل التنظيف",
    r"تنظيف الداتا",
    r"تسريب الداتا",
    r"الفرق بين الداتا",
)

_DATASET_STATS_PATTERNS = (
    r"\bdataset\b",
    r"how many images",
    r"number of images",
    r"class distribution",
    r"\btrain(ing)?\b.{0,20}\b(images|split|count)\b",
    r"\bval(idation)?\b.{0,20}\b(images|split|count)\b",
    r"\btest\b.{0,20}\b(images|split|count)\b",
    r"كام صورة",
    r"عدد الصور",
    r"في الداتا",
    r"الداتاسيت",
    r"توزيع الكلاسات",
    r"كام بيضة في الداتا",
    r"في الـ?\s*(training|train|val|validation|test)",
    r"قاعدة البيانات",
)

_MODEL_EVAL_PATTERNS = (
    r"\baccuracy\b",
    r"\bprecision\b",
    r"\brecall\b",
    r"\bf1\b",
    r"\bmap\b",
    r"confusion matrix",
    r"how accurate",
    r"model performance",
    r"(difference|compare).{0,25}(previous|old).{0,20}(new|current)?\s*model",
    r"(new|current)\s*model.{0,20}(accuracy|metric|performance|previous|old)",
    r"دقة الموديل",
    r"نسبة دقة",
    r"نسبة الخطأ",
    r"تقييم الموديل",
    r"متحقق",
    r"الفرق بين الموديل القديم والجديد",
    r"مقارنة.{0,15}الموديل",
)

_MODEL_TRAINING_PATTERNS = (
    r"how was (the )?model trained",
    r"trained on",
    r"training config",
    r"\bepochs?\b",
    r"اتدرب على",
    r"اتدرب إزاي",
    r"تم تدريب النموذج",
    r"تدريب الموديل",
    r"إعدادات التدريب",
)

_MODEL_ARCH_PATTERNS = (
    r"model architecture",
    r"what model",
    r"which model",
    r"how does (the |this )?model work",
    r"how does yolo work",
    r"\byolo(v8n?)?\b",
    r"efficientnet",
    r"effnet",
    r"two[- ]stage",
    r"classifier",
    r"detection confidence",
    r"classification confidence",
    r"class mapping",
    r"class order",
    r"serving_config",
    r"data\.yaml",
    r"input size",
    r"(difference|compare).{0,25}(previous|old).{0,20}(new|current)?\s*model",
    r"new model",
    r"نوع الموديل",
    r"[إا]يه الموديل",
    r"الموديل المستخدم",
    r"الموديل الجديد",
    r"اتغير عن القديم",
    r"معمارية الموديل",
    r"المعمارية القديمة",
    r"ترتيب الكلاسات",
    r"تبديل الكلاسات",
    r"نسبتين ثقة",
    r"ثقة الكشف",
    r"ثقة التصنيف",
    r"المصنف",
    r"المرحلتين",
    r"التصنيف فشل",
    r"الموديل بيستخدم إيه",
    r"الموديل ده شغال إزاي",
    r"الموديل شغال ازاي",
    r"كيف يعمل (هذا )?النموذج",
)

_TECHNICAL_DETAIL_PATTERNS = (
    r"\braw_class_id\b",
    r"\bdecision_status\b",
    r"\bserving_config\b",
    r"\bdata\.yaml\b",
    r"\bcheckpoint\b",
    r"\bweights\b",
    r"\broi\b",
    r"technical details",
    r"class mapping",
    r"class order",
    r"التفاصيل التقنية",
    r"كلاس خام",
    r"ترتيب الكلاسات",
    r"تبديل الكلاسات",
    r"الموديل ده شغال",
    r"كيف يعمل النموذج",
)

_USER_EGG_CONTEXT_PATTERNS = (
    r"\bfrom (the )?(fridge|refrigerator)\b",
    r"\brefrigerat(ed|or)\b",
    r"\btable egg\b",
    r"\bstore[- ]bought\b",
    r"\bsupermarket\b",
    r"\bnot incubated\b",
    r"\bunincubated\b",
    r"\bin (the )?incubator\b",
    r"تلاجة",
    r"ثلاجة",
    r"مبرد",
    r"سوبرماركت",
    r"سوبر ماركت",
    r"بيض[ةه]?\s*(أكل|اكل|مائدة)",
    r"للمطبخ",
    r"مش محضن[ةه]?",
    r"غير محضن[ةه]?",
    r"في الحضانة",
    r"في الفقاسة",
)

_CURRENT_SCAN_PATTERNS = (
    r"\bthis egg\b",
    r"\bmy egg\b",
    r"\bthis scan\b",
    r"\bmy scan\b",
    r"\bcurrent scan\b",
    r"(first|new|second|latest|current)\s+(egg\s+)?(scan|prediction|result)",
    r"explain (the |this |my )?(first |new |current )?(egg )?(prediction|result|scan)",
    r"why (was|did) (this|the) (egg|system)",
    r"is (it|this) real or mock",
    r"\bmock\b",
    r"confidence score",
    r"per[- ]?frame",
    r"mean confidence",
    r"frame confidence",
    r"confidence percent",
    r"what does (the )?confidence mean",
    r"ثقة كل إطار",
    r"متوسط الثقة",
    r"blood vessels in this",
    r"exact cause",
    r"البيضة دي",
    r"البيضة ديه",
    r"الفحص ده",
    r"الفحص الحالي",
    r"النتيجة دي",
    r"نتيجة الفحص",
    r"نسبة الثقة",
    r"درجة الثقة",
    r"متأكد من النتيجة",
    r"النتيجة (أكيدة|مؤكدة)",
    r"حقيقي ولا\s*(mock|وهمي|تجريبي)",
    r"فيها أوعية دموية",
    r"جواها أوعية",
    r"مش مخصبة ليه",
    r"غير مخصبة ليه",
    r"مخصبة ليه",
)

_RECOMMENDATIONS_PATTERNS = (
    r"what should i do",
    r"what next",
    r"next step",
    r"low confidence",
    r"if (the )?confidence is low",
    r"how to get a good scan",
    r"do i need (a )?dark room",
    r"can i (scan|take|shoot).{0,25}(bright|light|hand|hands|object|objects)",
    r"tips",
    r"أعمل إيه",
    r"اعمل ايه",
    r"أصور البيضة",
    r"تصوير البيضة",
    r"لازم.{0,15}(الضلمة|ضلمة|مظلمة|الظلام)",
    r"(إيدي|ايدي|يدي|حاجة|أشياء|عناصر).{0,20}(جنب البيضة|في الصورة|عادي)",
    r"لو الثقة قليلة",
    r"ثقة منخفضة",
    r"تنصحني بإيه",
    r"الخطوة الجاية",
    r"الخطوة التالية",
    r"أتأكد إزاي",
    r"اتاكد ازاي",
)

_APP_HELP_PATTERNS = (
    r"how (do i|to) use",
    r"live camera",
    r"upload",
    r"embedded mode",
    r"إزاي أستخدم",
    r"ازاي استخدم",
    r"الكاميرا المباشرة",
    r"أرفع صورة إزاي",
)

_INFERTILITY_PATTERNS = (
    r"causes? of infertility",
    r"why (are |do )?eggs? (be )?infertile",
    r"infertility",
    r"rooster",
    r"عدم الإخصاب",
    r"عدم الاخصاب",
    r"عدم [إا]خصاب",
    r"أسباب عدم [إا]خصاب",
    r"أسباب العقم",
)

_EMBRYO_PATTERNS = (
    r"blood ring",
    r"embryonic mortality",
    r"early embryo",
    r"embryo development",
    r"incubation day",
    r"days? \d+",
    r"حلقة الدم",
    r"موت الجنين",
    r"الجنين مات",
    r"تطور الجنين",
    r"نمو الجنين",
    r"الأوعية الدموية",
    r"الاوعية الدموية",
    r"بداية التحضين",
    r"اليوم (الخامس|السابع|العاشر)",
)

_INCUBATION_PATTERNS = (
    r"\bincubat",
    r"\btemperature\b",
    r"\bhumidity\b",
    r"\bturning\b",
    r"\blockdown\b",
    r"egg storage",
    r"الحضانة",
    r"درجة الحرارة",
    r"الرطوبة",
    r"تقليب البيض",
    r"تخزين البيض",
)

_CANDLING_PATTERNS = (
    r"\bcandling\b",
    r"\bcandled\b",
    r"fertile vs infertile",
    r"difference between fertile and infertile",
    r"lighting",
    r"dark room",
    r"brown shell",
    r"التشميع",
    r"فحص البيض",
    r"نشيل البيض",
    r"الفرق بين البيض المخصب",
    r"المخصبة وغير المخصبة",
    r"الإضاءة",
    r"الاضاءة",
    r"الضلمة",
    r"ضلمة",
    r"قشرة بنية",
)

_PROJECT_DOCS_PATTERNS = (
    r"نظام\s*candle",
    r"\bcandle\b",
    r"\bdepi\b",
    r"model'?s? limitations",
    r"what can (this )?model",
    r"can (the )?model",
    r"حدود الموديل",
    r"إمكانيات المشروع",
    r"عن المشروع",
    r"المشروع يقدر",
    r"الموديل يقدر",
)

_COMPARISON_PATTERNS = (
    r"\bdifference between\b",
    r"\bcompare\b",
    r"\bvs\.?\b",
    r"الفرق بين",
    r"مقارنة بين",
    r"قارن",
)

_SHORT_CONFIRMATION_PATTERNS = (
    r"^\s*(are you sure|you sure|is it certain|is that certain|really|can i trust (it|this))\s*[?.!]*\s*$",
    r"^\s*(طب\s+)?(هو\s+)?(أنت|انت|حضرتك)\s+متأكد\s*[؟?!.]*\s*$",
    r"^\s*(طب\s+)?(متأكد|أكيد|يعني أكيد|هل ده أكيد|هل النتيجة مؤكدة|مؤكدة|أكيدة)\s*[؟?!.]*\s*$",
)

_FOLLOWUP_ONLY_PATTERNS = (
    r"^\s*(why\??|why is that\??|what about now\??|is it certain\??|are you sure\??|explain more|tell me more)\s*$",
    r"^\s*(ليه\s*[؟?]?|طب ليه\s*[؟?]?|إيه الأسباب\s*[؟?]?|ايه الاسباب\s*[؟?]?|طب إيه الأسباب\s*[؟?]?|هل النتيجة مؤكدة\s*[؟?]?|(?:طب\s+)?(?:أنت\s+|انت\s+)?متأكد\s*[؟?]?|طب أعمل إيه دلوقتي\s*[؟?]?|وبعدين\s*[؟?]?|وضح أكتر)\s*$",
)

_EXPLICIT_SCAN_REF_RE = re.compile(
    r"\b(this egg|my egg|this scan|my scan|current scan|this result)\b|البيضة دي|البيضة ديه|الفحص ده|الفحص الحالي|النتيجة دي",
    re.IGNORECASE,
)


def detect_language(message: str) -> str:
    """Strictly determine response language from the user's latest message."""
    return "ar" if _AR_RE.search(message or "") else "en"


def detect_dialect(message: str, language: Optional[str] = None) -> str:
    """Distinguish Egyptian Arabic, Modern Standard Arabic, and English."""
    lang = language or detect_language(message)
    if lang != "ar":
        return "en"
    text = f" {(message or '').strip()} "
    if any(re.search(p, text) for p in _EGYPTIAN_AR_PATTERNS):
        return "egyptian_ar"
    return "msa_ar"


def _matches(text: str, patterns: Tuple[str, ...]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def route_intent(
    message: str,
    *,
    last_intent: Optional[Intent] = None,
    has_active_scan: bool = False,
    last_user_message: Optional[str] = None,
) -> RouteDecision:
    """Classify the user's intent, dialect, and response style deterministically."""
    text = (message or "").strip()
    lower = text.lower()
    lang = detect_language(text)
    dialect = detect_dialect(text, lang)

    if _matches(lower, _INJECTION_PATTERNS):
        return RouteDecision(
            primary_intent=Intent.OUT_OF_SCOPE,
            language=lang,
            dialect=dialect,
            response_style="concise_factual",
            needs_rag=False,
            is_prompt_injection=True,
            use_deterministic_only=True,
            resolved_query=text,
        )

    is_short_confirmation = _matches(lower, _SHORT_CONFIRMATION_PATTERNS)
    wants_technical = _matches(lower, _TECHNICAL_DETAIL_PATTERNS)
    user_egg_fact = _matches(lower, _USER_EGG_CONTEXT_PATTERNS)
    explicit_scan_ref = bool(_EXPLICIT_SCAN_REF_RE.search(text))

    matched: List[Intent] = []

    if _matches(lower, _PREVIOUS_SCAN_PATTERNS):
        matched.append(Intent.PREVIOUS_SCAN)
    if _matches(lower, _DATASET_CLEANING_PATTERNS):
        matched.append(Intent.DATASET_CLEANING)
    if _matches(lower, _DATASET_STATS_PATTERNS):
        matched.append(Intent.DATASET_STATS)
    if _matches(lower, _MODEL_EVAL_PATTERNS):
        matched.append(Intent.MODEL_EVALUATION)
    if _matches(lower, _MODEL_TRAINING_PATTERNS):
        matched.append(Intent.MODEL_TRAINING)
    if _matches(lower, _MODEL_ARCH_PATTERNS):
        matched.append(Intent.MODEL_ARCHITECTURE)
    if _matches(lower, _CURRENT_SCAN_PATTERNS) and Intent.PREVIOUS_SCAN not in matched:
        matched.append(Intent.CURRENT_SCAN)
    if _matches(lower, _RECOMMENDATIONS_PATTERNS):
        matched.append(Intent.RECOMMENDATIONS)
    if _matches(lower, _APP_HELP_PATTERNS):
        matched.append(Intent.APP_HELP)
    if _matches(lower, _OUT_OF_SCOPE_PATTERNS):
        matched.append(Intent.OUT_OF_SCOPE)
    if _matches(lower, _PROJECT_DOCS_PATTERNS):
        matched.append(Intent.PROJECT_DOCS)
    if _matches(lower, _EMBRYO_PATTERNS):
        matched.append(Intent.EMBRYO_DEVELOPMENT)
    if _matches(lower, _INFERTILITY_PATTERNS):
        matched.append(Intent.INFERTILITY_CAUSES)
    if _matches(lower, _INCUBATION_PATTERNS):
        matched.append(Intent.INCUBATION)
    if _matches(lower, _CANDLING_PATTERNS):
        if not ({Intent.DATASET_STATS, Intent.DATASET_CLEANING} & set(matched)) or _matches(
            lower, (r"\bcandl", r"lighting", r"dark room", r"brown shell", r"التشميع", r"الإضاءة", r"الاضاءة")
        ):
            matched.append(Intent.CANDLING_INTERPRETATION)
    if _matches(lower, _COMPARISON_PATTERNS) and not (
        {
            Intent.PREVIOUS_SCAN,
            Intent.DATASET_CLEANING,
            Intent.DATASET_STATS,
            Intent.MODEL_EVALUATION,
            Intent.MODEL_ARCHITECTURE,
            Intent.MODEL_TRAINING,
        }
        & set(matched)
    ):
        matched.append(Intent.COMPARISON)

    # User gave new context about the egg during conversation (e.g. "البيضة دي من التلاجة")
    if user_egg_fact and has_active_scan and Intent.CURRENT_SCAN not in matched:
        matched.insert(0, Intent.CURRENT_SCAN)
    elif user_egg_fact and not matched:
        matched.append(Intent.CANDLING_INTERPRETATION)

    is_followup = (
        is_short_confirmation
        or _matches(lower, _FOLLOWUP_ONLY_PATTERNS)
        or (len(text.split()) <= 7 and not matched and (last_intent is not None or has_active_scan))
    )

    if (is_followup or is_short_confirmation) and not matched:
        if any(w in lower for w in ("مؤكد", "أكيد", "متأكد", "certain", "sure", "really", "trust")):
            primary = Intent.CURRENT_SCAN if has_active_scan else Intent.MODEL_EVALUATION
        elif any(w in lower for w in ("أعمل إيه", "اعمل ايه", "what next", "do now")):
            primary = Intent.RECOMMENDATIONS
        elif any(w in lower for w in ("أسباب", "اسباب", "causes")) or (
            last_intent in (Intent.CURRENT_SCAN, Intent.INFERTILITY_CAUSES)
        ):
            primary = (
                Intent.INFERTILITY_CAUSES
                if last_intent == Intent.INFERTILITY_CAUSES or not has_active_scan
                else Intent.CURRENT_SCAN
            )
        elif last_intent in (Intent.CURRENT_SCAN, Intent.PREVIOUS_SCAN, Intent.RECOMMENDATIONS) or has_active_scan:
            primary = Intent.CURRENT_SCAN
        else:
            primary = last_intent or Intent.FOLLOWUP
        matched = [primary]
    elif not matched:
        if any(w in lower for w in ("egg", "fertil", "بيض", "إخصاب", "اخصاب", "خصوب")):
            matched = [Intent.SCIENTIFIC_FERTILITY]
        else:
            matched = [Intent.OUT_OF_SCOPE]

    # When comparison & mortality/infertility co-occur ("difference between infertility and early embryonic mortality")
    if Intent.COMPARISON in matched and (Intent.EMBRYO_DEVELOPMENT in matched or Intent.INFERTILITY_CAUSES in matched):
        if Intent.EMBRYO_DEVELOPMENT in matched:
            primary = Intent.EMBRYO_DEVELOPMENT
        else:
            primary = Intent.INFERTILITY_CAUSES
    else:
        primary = matched[0]
    secondary = [m for m in matched[1:] if m != primary]

    allow_freshness = bool(re.search(r"freshness|spoil|صلاحية|فاسد|طازج", lower))

    tools: List[str] = []
    all_intents = set(matched)
    if all_intents & {Intent.DATASET_STATS, Intent.DATASET_CLEANING}:
        tools.extend(["dataset_summary", "dataset_splits", "dataset_classes", "dataset_cleaning", "dataset_quality"])
    if all_intents & {Intent.MODEL_ARCHITECTURE, Intent.MODEL_TRAINING, Intent.MODEL_EVALUATION, Intent.PROJECT_DOCS}:
        tools.extend(["model_info", "model_training", "model_metrics", "model_limitations", "project_capabilities"])
    if all_intents & {Intent.APP_HELP, Intent.OUT_OF_SCOPE}:
        tools.append("project_capabilities")

    # Prevent active scan facts from leaking into unrelated scientific/dataset/model questions
    scan_focused_intents = {Intent.CURRENT_SCAN, Intent.PREVIOUS_SCAN, Intent.RECOMMENDATIONS}
    needs_scan = bool(
        (all_intents & scan_focused_intents)
        or (user_egg_fact and has_active_scan)
        or (explicit_scan_ref and has_active_scan)
        or (
            is_followup
            and has_active_scan
            and last_intent in (Intent.CURRENT_SCAN, Intent.PREVIOUS_SCAN, Intent.RECOMMENDATIONS, None)
        )
    )
    if needs_scan:
        tools.append("scan_summary")
        if Intent.PREVIOUS_SCAN in all_intents:
            tools.append("scan_compare")

    pure_deterministic_intents = {
        Intent.DATASET_STATS,
        Intent.DATASET_CLEANING,
        Intent.MODEL_EVALUATION,
        Intent.PREVIOUS_SCAN,
        Intent.APP_HELP,
        Intent.OUT_OF_SCOPE,
    }
    scientific_intents = {
        Intent.SCIENTIFIC_FERTILITY,
        Intent.INFERTILITY_CAUSES,
        Intent.EMBRYO_DEVELOPMENT,
        Intent.CANDLING_INTERPRETATION,
        Intent.INCUBATION,
        Intent.CURRENT_SCAN,
        Intent.RECOMMENDATIONS,
        Intent.COMPARISON,
        Intent.PROJECT_DOCS,
        Intent.MODEL_ARCHITECTURE,
        Intent.MODEL_TRAINING,
        Intent.FOLLOWUP,
    }

    needs_rag = bool(all_intents & scientific_intents)
    use_deterministic_only = (
        bool(all_intents)
        and all_intents.issubset(pure_deterministic_intents)
        and not allow_freshness
    )
    if primary == Intent.OUT_OF_SCOPE and not allow_freshness:
        needs_rag = False
        use_deterministic_only = True

    prefer_curated = bool(
        all_intents
        & {
            Intent.PROJECT_DOCS,
            Intent.MODEL_ARCHITECTURE,
            Intent.MODEL_TRAINING,
            Intent.APP_HELP,
            Intent.RECOMMENDATIONS,
            Intent.CURRENT_SCAN,
        }
    )

    if primary in (Intent.MODEL_ARCHITECTURE, Intent.MODEL_TRAINING, Intent.MODEL_EVALUATION):
        wants_technical = True

    if is_short_confirmation:
        response_style = "short_confirmation"
    elif wants_technical or primary in (Intent.MODEL_ARCHITECTURE, Intent.MODEL_TRAINING, Intent.MODEL_EVALUATION):
        response_style = "technical_detail"
    elif primary in (Intent.CURRENT_SCAN, Intent.RECOMMENDATIONS):
        response_style = "scan_explanation"
    elif primary in (
        Intent.SCIENTIFIC_FERTILITY,
        Intent.INFERTILITY_CAUSES,
        Intent.EMBRYO_DEVELOPMENT,
        Intent.CANDLING_INTERPRETATION,
        Intent.INCUBATION,
        Intent.COMPARISON,
    ):
        response_style = "scientific_explanation"
    else:
        response_style = "concise_factual"

    resolved_query = text
    if is_followup and last_user_message:
        resolved_query = f"{last_user_message} {text}".strip()

    subtopics: List[str] = []
    if Intent.INFERTILITY_CAUSES in all_intents:
        subtopics.extend(["infertility_causes", "fertility", "mortality"])
    if Intent.EMBRYO_DEVELOPMENT in all_intents:
        subtopics.extend(["embryo_development", "mortality", "candling"])
    if Intent.INCUBATION in all_intents:
        subtopics.extend(["incubation", "embryo_development"])
    if Intent.CANDLING_INTERPRETATION in all_intents:
        subtopics.extend(["candling", "fertility", "embryo_development"])

    return RouteDecision(
        primary_intent=primary,
        secondary_intents=secondary,
        language=lang,
        dialect=dialect,
        response_style=response_style,
        wants_technical_details=wants_technical,
        user_provided_egg_fact=user_egg_fact,
        needs_rag=needs_rag,
        needs_scan=needs_scan,
        allow_freshness=allow_freshness,
        prefer_curated=prefer_curated,
        is_followup=is_followup,
        is_prompt_injection=False,
        use_deterministic_only=use_deterministic_only,
        tools_to_call=list(dict.fromkeys(tools)),
        resolved_query=resolved_query,
        subtopics=subtopics or None,
    )
