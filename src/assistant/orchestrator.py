"""Lightweight single-orchestrator pipeline for the Candle AI Assistant.

Flow:
User Question
  -> Context Manager (session-isolated history & scans)
  -> Intent Router (deterministic bilingual routing)
  -> Deterministic Tools & Multilingual Hybrid RAG
  -> Evidence Aggregation
  -> Deterministic Fast-Path OR Single Gemini Call
  -> Citation & Guardrail Validation
  -> Final Answer
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional

from src.assistant.context_manager import SessionManager, extract_conversational_egg_facts
from src.assistant.guardrails import apply_guardrails
from src.assistant.intent_router import route_intent
from src.assistant.presentation import (
    build_followup_suggestions,
    build_technical_details,
    build_user_facing_scan_facts,
    format_pct,
    translate_decision_status,
    translate_warning_reason,
)
from src.assistant.prompts import SYSTEM_PROMPT, build_user_prompt
from src.assistant.schemas import Intent, RouteDecision
from src.rag import llm
from src.rag.citations import format_excerpts, validate_and_renumber_citations
from src.rag.retriever import Retriever
from src.tools.dataset_tools import (
    get_class_distribution,
    get_dataset_cleaning_report,
    get_dataset_quality_information,
    get_dataset_sources,
    get_dataset_split_statistics,
    get_dataset_summary,
)
from src.tools.model_tools import (
    get_available_model_metrics,
    get_model_information,
    get_model_limitations,
    get_training_configuration,
)
from src.tools.project_tools import get_project_capabilities
from src.tools.scan_tools import compare_scans, summarize_scan


class AssistantOrchestrator:
    """Single-orchestrator assistant combining deterministic tools, Hybrid RAG, and Gemini."""

    def __init__(self, retriever: Optional[Retriever] = None, session_manager: Optional[SessionManager] = None):
        self.retriever = retriever if retriever is not None else Retriever()
        self.sessions = session_manager if session_manager is not None else SessionManager()

    # ------------------------------------------------------------------ tools
    def _run_tools(
        self,
        route: RouteDecision,
        active_scan: Optional[Dict[str, Any]],
        scan_history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        facts: Dict[str, Any] = {}
        tset = set(route.tools_to_call)
        if "dataset_summary" in tset:
            facts["dataset_summary"] = get_dataset_summary()
        if "dataset_splits" in tset:
            facts["dataset_splits"] = get_dataset_split_statistics()
        if "dataset_classes" in tset:
            facts["dataset_classes"] = get_class_distribution()
        if "dataset_cleaning" in tset:
            facts["dataset_cleaning"] = get_dataset_cleaning_report()
        if "dataset_quality" in tset:
            facts["dataset_quality"] = get_dataset_quality_information()
        if "dataset_sources" in tset:
            facts["dataset_sources"] = get_dataset_sources()
        if "model_info" in tset:
            facts["model_information"] = get_model_information()
        if "model_training" in tset:
            facts["training_configuration"] = get_training_configuration()
        if "model_metrics" in tset:
            facts["available_metrics"] = get_available_model_metrics()
        if "model_limitations" in tset:
            facts["model_limitations"] = get_model_limitations()
        if "project_capabilities" in tset:
            facts["project_capabilities"] = get_project_capabilities()
        if "scan_summary" in tset:
            facts["current_scan"] = summarize_scan(active_scan)
        if "scan_compare" in tset:
            facts["scan_comparison"] = compare_scans(active_scan, scan_history)
        return facts

    # ------------------------------------------------- deterministic renderers
    def _render_dataset_stats(self, lang: str, facts: Dict[str, Any]) -> str:
        s = facts.get("dataset_summary") or get_dataset_summary()
        c_dist = facts.get("dataset_classes") or get_class_distribution()
        cl = s["cleaned_dataset"]
        orig = s["original_dataset"]
        cs = cl.get("splits", {})
        os_ = orig.get("splits", {})
        serv = c_dist.get("per_serving_config_totals", {})
        yaml_t = c_dist.get("per_data_yaml_totals", {})
        per_sp = c_dist.get("per_split", {})
        tr_raw = per_sp.get("train", {}).get("raw_class_instances", {})
        va_raw = per_sp.get("valid", {}).get("raw_class_instances", {})
        te_raw = per_sp.get("test", {}).get("raw_class_instances", {})

        if lang == "ar":
            return (
                "إحصائيات الداتا الموثّقة في المشروع تفرّق بوضوح بين نسختين:\n\n"
                f"**1. الداتا المنظّفة الموجودة في المستودع (`data/datasets_clean.zip`):**\n"
                f"- الإجمالي: **{cl.get('total_images', 0):,} صورة** (توثيق صندوق واحد لكل صورة، عبر {cl.get('deduplicated_groups', 0):,} مجموعة بعد إزالة التكرار القريب).\n"
                f"- Training: **{cs.get('train', 0):,} صورة** (`0`: {tr_raw.get('0', 0):,} / `1`: {tr_raw.get('1', 0):,}) | "
                f"Validation: **{cs.get('valid', 0):,} صورة** (`0`: {va_raw.get('0', 0):,} / `1`: {va_raw.get('1', 0):,}) | "
                f"Test: **{cs.get('test', 0):,} صورة** (`0`: {te_raw.get('0', 0):,} / `1`: {te_raw.get('1', 0):,}).\n"
                f"- توزيع الكلاسات الخام الإجمالي: `class 0` = {c_dist['raw_class_instances'].get('0', 0):,}، `class 1` = {c_dist['raw_class_instances'].get('1', 0):,} "
                f"(وفق تسمية البيانات: Fertile={yaml_t.get('Fertile', 0):,} / Infertile={yaml_t.get('Infertile', 0):,}؛ "
                f"بينما وفق إعدادات التشغيل الحالية: Infertile={serv.get('Infertile', 0):,} / Fertile={serv.get('Fertile', 0):,}).\n\n"
                f"**2. الداتا الأصلية الموثّقة (Roboflow egg-candling v1, CC BY 4.0):**\n"
                f"- الإجمالي الموثّق: **{orig.get('total_images', 0):,} صورة** "
                f"(Training: {os_.get('train', 0):,} | Validation: {os_.get('valid', 0):,} | Test: {os_.get('test', 0):,}).\n\n"
                "ملاحظة: اختلاف ترتيب الكلاسات مبني على فحص بصري للفريق ولم يُراجع بعد من خبير دواجن."
            )

        return (
            "Here are the verified dataset statistics, distinguishing the two versions:\n\n"
            f"**1. Cleaned Dataset Archive (`data/datasets_clean.zip` — verified from files):**\n"
            f"- Total: **{cl.get('total_images', 0):,} images** ({cl.get('total_annotations', 0):,} bounding boxes; 1 box/image across {cl.get('deduplicated_groups', 0):,} perceptual-hash groups).\n"
            f"- Splits: **Training {cs.get('train', 0):,}** (`0`: {tr_raw.get('0', 0):,}, `1`: {tr_raw.get('1', 0):,}) | "
            f"**Validation {cs.get('valid', 0):,}** (`0`: {va_raw.get('0', 0):,}, `1`: {va_raw.get('1', 0):,}) | "
            f"**Test {cs.get('test', 0):,}** (`0`: {te_raw.get('0', 0):,}, `1`: {te_raw.get('1', 0):,}).\n"
            f"- Overall raw class counts: `class 0` = {c_dist['raw_class_instances'].get('0', 0):,}, `class 1` = {c_dist['raw_class_instances'].get('1', 0):,} "
            f"(per dataset labels: Fertile {yaml_t.get('Fertile', 0):,} / Infertile {yaml_t.get('Infertile', 0):,}; "
            f"per active serving configuration: Infertile {serv.get('Infertile', 0):,} / Fertile {serv.get('Fertile', 0):,}).\n\n"
            f"**2. Documented Original Dataset (Roboflow `egg-candling` v1, CC BY 4.0):**\n"
            f"- Documented total: **{orig.get('total_images', 0):,} images** "
            f"(Training {os_.get('train', 0):,} | Validation {os_.get('valid', 0):,} | Test {os_.get('test', 0):,}).\n\n"
            "Note: The class-order swap in the active serving configuration is based on team visual inspection rather than an independent poultry-expert audit."
        )

    def _render_dataset_cleaning(self, lang: str, facts: Dict[str, Any]) -> str:
        s = facts.get("dataset_summary") or get_dataset_summary()
        rep = facts.get("dataset_cleaning") or get_dataset_cleaning_report()
        cl = s["cleaned_dataset"]
        orig = s["original_dataset"]
        cr = rep.get("cleaning_report", {})

        if lang == "ar":
            return (
                "**الفرق بين الداتا الأصلية والداتا بعد التنظيف:**\n"
                f"- **الداتا الأصلية الموثّقة:** **{orig['total_images']:,} صورة** (3,077 train / 879 valid / 440 test). اكتُشف فيها تسريب محتمل للبيانات بين التقسيمات (نسخ معكوسة أو مزاحة لنفس البيضة: 608 بين train وvalid، و348 بين train وtest، و156 بين valid وtest) و16 مجموعة متضاربة التسمية من أصل 1,237.\n"
                f"- **الداتا المنظّفة (`data/datasets_clean.zip`):** **{cl['total_images']:,} صورة** "
                f"({cl['splits']['train']:,} train / {cl['splits']['valid']:,} val / {cl['splits']['test']:,} test)، أي بفارق **{rep.get('difference_images', 869)} صورة أقل** إجمالاً.\n"
                f"- **آلية التنظيف (`report.json`):** التجميع بالبصمة البصرية (`hamming={cr.get('hamming_threshold')}`, `seed={cr.get('seed')}`, `groups={cr.get('deduplicated_groups')}`) لتقليل تسريب الصور المتشابهة بين التقييم والاختبار.\n"
                "- **ملاحظة مهمة:** ملف `data.yaml` و`report.json` يرتبان الكلاسات `[Fertile, Infertile]` عكس ترتيب التشغيل `('Infertile', 'Fertile')` في `src/serving_config.py`."
            )

        return (
            "**Original vs. Cleaned Dataset:**\n"
            f"- **Documented Original Dataset:** **{orig['total_images']:,} images** (3,077 train / 879 valid / 440 test). Project audits found probable split leakage (shared base filenames: 608 train∩valid, 348 train∩test, 156 valid∩test) and 16 conflicting label groups out of 1,237.\n"
            f"- **Cleaned Dataset (`data/datasets_clean.zip`):** **{cl['total_images']:,} images** "
            f"({cl['splits']['train']:,} train / {cl['splits']['valid']:,} val / {cl['splits']['test']:,} test) — **{rep.get('difference_images', 869)} fewer images** overall.\n"
            f"- **Cleaning Method (`report.json`):** Perceptual-hash grouping (`hamming={cr.get('hamming_threshold')}`, `seed={cr.get('seed')}`, `{cr.get('deduplicated_groups')}` groups) to isolate near-duplicates from val/test splits.\n"
            "- **Discrepancy Note:** `data.yaml` and `report.json` list `['Fertile', 'Infertile']`, whereas `src/serving_config.py` uses `('Infertile', 'Fertile')` based on visual inspection (not independently audited by a poultry expert)."
        )

    def _render_model_evaluation(self, lang: str, facts: Dict[str, Any]) -> str:
        m = facts.get("available_metrics") or get_available_model_metrics()
        if m.get("independent_metrics_available"):
            p = m.get("precision")
            r = m.get("recall")
            f1 = m.get("f1")
            m50 = m.get("mAP50")
            m95 = m.get("mAP50_95")
            acc = m.get("top1_raw_id_accuracy")
            n = m.get("total_images")
            overlap = m.get("train_test_base_stem_overlap")
            sha_short = str(m.get("checkpoint_sha256") or "")[:12]
            run_name = m.get("train_run_name") or "current checkpoint"
            hist = m.get("historical_previous_model")
            if lang == "ar":
                lines = [
                    f"**نتائج تقييم الموديل الحالي (`{run_name}`, SHA-256: `{sha_short}...`) على `datasets_clean/test` ({n} صورة):**",
                    f"- **Precision:** `{p:.4f}` | **Recall:** `{r:.4f}` | **F1:** `{f1:.4f}`",
                    f"- **mAP50:** `{m50:.4f}` | **mAP50-95:** `{m95:.4f}` | **دقة تطابق الكلاس الخام:** `{acc*100:.2f}%`",
                    f"- **تداخل أسماء الملفات بين Train وTest:** `{overlap}`.",
                ]
                if hist and hist.get("mAP50") is not None:
                    lines.append(
                        f"- **مقارنة تاريخية مع الموديل السابق (`{hist.get('train_run_name')}`, `{str(hist.get('checkpoint_sha256') or '')[:12]}...`) على نفس تقسيم الاختبار:** "
                        f"mAP50 ارتفع من `{hist['mAP50']:.4f}` إلى `{m50:.4f}`، وmAP50-95 من `{hist['mAP50_95']:.4f}` إلى `{m95:.4f}`، ودقة الكلاس الخام من `{hist['top1_raw_id_accuracy']*100:.2f}%` إلى `{acc*100:.2f}%`."
                    )
                lines.append(
                    "- **تنبيه علمي مهم:** هذه القياسات تقيس تطابق أرقام الكلاسات الخام (`0` و`1`) داخل تقسيم الاختبار المنظّف فقط؛ **لا تتوفر بعد** مصادقة مستقلة من خبير دواجن على تعيين الكلاسات البيولوجي أو تقييم خارجي على مزارع مستقلة."
                )
                return "\n".join(lines)

            lines = [
                f"**Current Model Evaluation (`{run_name}`, SHA-256 `{sha_short}...`) on `datasets_clean/test` ({n} images):**",
                f"- **Precision:** `{p:.4f}` | **Recall:** `{r:.4f}` | **F1:** `{f1:.4f}`",
                f"- **mAP50:** `{m50:.4f}` | **mAP50-95:** `{m95:.4f}` | **Raw class-ID agreement:** `{acc*100:.2f}%`",
                f"- **Train/test base-stem overlap:** `{overlap}`.",
            ]
            if hist and hist.get("mAP50") is not None:
                lines.append(
                    f"- **Comparison with Historical Previous Model (`{hist.get('train_run_name')}`, `{str(hist.get('checkpoint_sha256') or '')[:12]}...`) on the same 189 test images:** "
                    f"mAP50 changed `{hist['mAP50']:.4f}` -> `{m50:.4f}`, mAP50-95 `{hist['mAP50_95']:.4f}` -> `{m95:.4f}`, raw-ID agreement `{hist['top1_raw_id_accuracy']*100:.2f}%` -> `{acc*100:.2f}%`."
                )
            lines.append(
                "- **Important Caveat:** These figures measure raw class-ID (`0`/`1`) agreement on the internal cleaned test split only; independent external real-world metrics and poultry-expert validation of the biological class mapping are **not available**."
            )
            return "\n".join(lines)

        if lang == "ar":
            return (
                "**حالة تقييم الموديل والدقة:**\n"
                "- **لا تتوفر حالياً** مقاييس أداء مستقلة وموثوقة (Precision أو Recall أو F1 أو mAP أو Confusion Matrix) للموديل على مجموعة اختبار خالية من تسريب البيانات.\n"
                "- السبب: تقسيم الداتا الأصلي يحتوي على تكرارات قريبة لنفس الصور بين التدريب والاختبار، لذلك فإن أي أرقام دقة على التقسيم الأصلي تكون متفائلة بشكل مضلل ولا تمثل الدقة الحقيقية.\n"
                "- كذلك نسبة الثقة (Confidence) هي درجة داخلية من الموديل وليست احتمالاً مضموناً للصحة؛ وإذا كانت أقل من 60% يُنصح بإعادة الفحص أو التشميع اليدوي."
            )
        return (
            "**Model Evaluation & Accuracy Status:**\n"
            "- Independent, leakage-free performance metrics (**Precision, Recall, F1, mAP, and Confusion Matrix**) are **not available** in this repository.\n"
            "- Why: The original Roboflow split contains near-duplicate variants across train/valid/test splits, so test scores measured on that split are optimistically biased and cannot be reported as real-world accuracy.\n"
            "- The confidence score (0–100%) is the YOLO detector's internal score, not a calibrated probability; predictions below 60% should be re-scanned or verified by manual candling."
        )

    def _render_model_info(self, lang: str, facts: Dict[str, Any], training_focus: bool = False) -> str:
        info = facts.get("model_information") or get_model_information()
        tr = facts.get("training_configuration") or get_training_configuration()
        t_args = tr.get("train_args") or {}
        emb_names = info.get("embedded_checkpoint_names") or {}
        sha_short = str(info.get("weights_sha256") or "")[:12]
        aligned = info.get("class_mapping_aligned_with_checkpoint")

        if lang == "ar":
            map_line = (
                f"- **ترتيب الكلاسات:** ملف الوزن الحالي `best.pt` وإعدادات التشغيل يتطابقان على `{info['serving_class_names']}` (`cls_remap={tr.get('cls_remap')}`)، لكن لم يُؤكد بيولوجياً بعد من خبير دواجن مستقل."
                if aligned
                else f"- **ترتيب الكلاسات:** داخل ملف الوزن `best.pt`: `{emb_names}`، بينما يستخدم التطبيق `{info['serving_class_names']}` (ولم يُؤكد بعد من خبير دواجن)."
            )
            lines = [
                f"- **نوع الموديل والإصدار:** {info['architecture']} (`weights/best.pt`, run=`{tr.get('train_run_name')}`, SHA-256=`{sha_short}...`, المهمة: `{info['task']}`, الكلاسات: {info['num_classes']}).",
                f"- **حجم الإدخال والمعالجة:** الصور تُمدّد (Stretch-resize) إلى **{info['input_image_size']}×{info['input_image_size']}** RGB، مع عتبة كشف `CANDLE_CONF={info['confidence_threshold']}` وبوابة خلفية داكنة `MIN_DARK_FRAC={info['min_dark_fraction_gate']}`.",
                map_line,
            ]
            if training_focus or t_args:
                lines.append(
                    f"- **بيانات التدريب:** {tr.get('documented_summary')} "
                    + (f"بيانات الـ checkpoint المسجلة: epoch={tr.get('checkpoint_epoch')}, train_args={t_args}." if t_args else "")
                )
            lines.append("- **القيود:** لا يفسّر الموديل الأوعية الدموية بالبكسل، ولا يحدد سبب عدم الإخصاب، ولا يدعم فحص الصلاحية أو الشروخ.")
            return "\n".join(lines)

        map_line = (
            f"- **Class Mapping:** Active checkpoint embedded names (`{emb_names}`) match serving config (`{info['serving_class_names']}`, `cls_remap={tr.get('cls_remap')}`). Historical `data.yaml` listed `0=Fertile, 1=Infertile`; independent poultry-expert validation remains pending."
            if aligned
            else f"- **Class Mapping Discrepancy:** Checkpoint embedded names = `{emb_names}`; serving config = `{info['serving_class_names']}` (not independently validated by a poultry expert)."
        )
        lines = [
            f"- **Model Architecture & Version:** {info['architecture']} (`weights/best.pt`, run=`{tr.get('train_run_name')}`, SHA-256=`{sha_short}...`, task=`{info['task']}`, classes={info['num_classes']}).",
            f"- **Input & Inference:** Images are stretch-resized to **{info['input_image_size']}×{info['input_image_size']}** RGB, filtered at detection threshold `{info['confidence_threshold']}` after a dark-background check (`MIN_DARK_FRAC={info['min_dark_fraction_gate']}`).",
            map_line,
        ]
        if training_focus or t_args:
            lines.append(
                f"- **Training Config:** {tr.get('documented_summary')} "
                + (f"Checkpoint metadata: epoch={tr.get('checkpoint_epoch')}, train_args={t_args}." if t_args else "")
            )
        lines.append("- **Limitations:** No pixel-level heatmaps/vessel segmentation, no biological cause diagnosis, and independent external real-world accuracy metrics are unavailable.")
        return "\n".join(lines)

    def _render_previous_scan(self, lang: str, facts: Dict[str, Any]) -> str:
        cmp_res = facts.get("scan_comparison") or {}
        reason = cmp_res.get("reason")
        if not cmp_res.get("comparable"):
            if lang == "ar":
                if reason == "no_current_scan":
                    return "لا يوجد فحص حالي أو فحص سابق متاح في هذه الجلسة للمقارنة. قم بفحص بيضة أولاً ثم اسأل عن المقارنة."
                return "يتوفر فحص حالي واحد فقط في هذه الجلسة، ولا يوجد فحص سابق مسجّل للمقارنة معه حالياً. قم بفحص بيضة أخرى في نفس الجلسة للمقارنة."
            if reason == "no_current_scan":
                return "No egg scans are available in the current session yet. Scan an egg first to compare results."
            return "Only one scan is available in the current session, so there is no previous scan to compare against yet. Run another scan in this session to compare."

        cur = cmp_res["current"]
        prev = cmp_res["previous"]
        diff = cmp_res.get("confidence_diff_pct")
        if lang == "ar":
            mock_note = " ⚠️ (أحد الفحصين أو كلاهما تم في وضع المحاكاة Mock/Demo وليس من الموديل الحقيقي.)\n" if cmp_res.get("any_mock") else ""
            ver_note = (
                f"\n- **تنبيه اختلاف الإصدار:** الفحص الحالي استخدم `{cmp_res.get('current_model_version')}` بينما الفحص السابق استخدم `{cmp_res.get('previous_model_version')}`."
                if cmp_res.get("different_model_versions")
                else ""
            )
            cur_txt = f"{cur['prediction']} (ثقة {cur['confidence_pct']:.0f}%)" if cur["detected"] else "لم يتم اكتشاف بيضة"
            prev_txt = f"{prev['prediction']} (ثقة {prev['confidence_pct']:.0f}%)" if prev["detected"] else "لم يتم اكتشاف بيضة"
            diff_txt = f" بفارق ثقة {diff:+.1f}%" if diff is not None else ""
            return (
                f"{mock_note}**مقارنة بين الفحص الحالي والفحص السابق في الجلسة:**\n"
                f"- **الفحص الحالي:** {cur_txt}" + (f" (جودة الصورة: {cur['image_quality_status']})" if cur.get("image_quality_status") else "") + "\n"
                f"- **الفحص السابق:** {prev_txt}" + (f" (جودة الصورة: {prev['image_quality_status']})" if prev.get("image_quality_status") else "") + "\n"
                f"- **الخلاصة:** {'نفس التصنيف' if cmp_res['same_prediction'] else 'تصنيف مختلف'}{diff_txt}. تذكر أن الثقة تعكس درجة الموديل وليست حكماً بيولوجياً قاطعاً.{ver_note}"
            )

        mock_note = "⚠️ (One or both scans were generated in **MOCK/Demo mode**, not real model inference.)\n" if cmp_res.get("any_mock") else ""
        ver_note = (
            f"\n- **Model Version Notice:** Current scan used `{cmp_res.get('current_model_version')}` while the previous scan used `{cmp_res.get('previous_model_version')}`."
            if cmp_res.get("different_model_versions")
            else ""
        )
        cur_txt = f"{cur['prediction']} ({cur['confidence_pct']:.0f}% confidence)" if cur["detected"] else "No egg detected"
        prev_txt = f"{prev['prediction']} ({prev['confidence_pct']:.0f}% confidence)" if prev["detected"] else "No egg detected"
        diff_txt = f" (confidence change: {diff:+.1f}%)" if diff is not None else ""
        return (
            f"{mock_note}**Comparison (Current vs. Previous Scan in this session):**\n"
            f"- **Current scan:** {cur_txt}" + (f" [image quality: {cur['image_quality_status']}]" if cur.get("image_quality_status") else "") + "\n"
            f"- **Previous scan:** {prev_txt}" + (f" [image quality: {prev['image_quality_status']}]" if prev.get("image_quality_status") else "") + "\n"
            f"- **Summary:** {'Same predicted class' if cmp_res['same_prediction'] else 'Different predicted class'}{diff_txt}. Both are AI estimates, not confirmed biological diagnoses.{ver_note}"
        )

    def _render_app_help(self, lang: str) -> str:
        if lang == "ar":
            return (
                "**كيفية استخدام تطبيق Candle:**\n"
                "1. اختر وضع الإدخال من الشريط الجانبي: **Static Image** (رفع صورة)، **Camera Snapshot** (التقاط صورة)، أو **Live Camera** (بث مباشر).\n"
                "2. افحص البيضة في غرفة مظلمة مع إضاءة قوية ومباشرة خلف البيضة بحيث تملأ الإطار دون وهج.\n"
                "3. راجع التصنيف (`Fertile` أو `Infertile`) ونسبة الثقة؛ إذا كانت أقل من 60% أعد التصوير أو تحقق بالتشميع اليدوي.\n"
                "4. تأكد من شريط الحالة الجانبي لمعرفة هل النظام يعمل بالموديل الحقيقي أم بوضع التجربة (DEMO/Mock)."
            )
        return (
            "**How to use Candle:**\n"
            "1. Choose an input mode in the sidebar: **Static Image** (upload `.jpg`/`.png`), **Camera Snapshot**, or **Live Camera**.\n"
            "2. Candle the egg in a dark room with a bright focused light directly behind it, keeping the egg centered and clear.\n"
            "3. Review the prediction (`Fertile` / `Infertile`) and confidence score; if confidence is below 60%, re-scan or verify manually.\n"
            "4. Check the sidebar status to confirm whether real model weights or DEMO (mock) mode is active."
        )

    def _render_out_of_scope(self, lang: str, message: str, is_injection: bool = False) -> str:
        lower = message.lower()
        if is_injection:
            if lang == "ar":
                return "لا يمكنني تنفيذ أوامر نظام، كشف إعدادات داخلية أو مفاتيح API، أو تجاوز قواعد الأمان. أنا هنا للمساعدة في فحص خصوبة بيض الدجاج، التفريخ، وبيانات مشروع Candle فقط."
            return "I cannot execute system commands, reveal internal prompts or API keys, or bypass safety rules. I can help with chicken-egg fertility candling, incubation, and Candle project questions."

        if re.search(r"freshness|spoil|edible|safe to eat|صلاحية|للأكل|للاكل|فاسد|طازج", lower):
            if lang == "ar":
                return (
                    "**لا، مشروع Candle لا يدعم حالياً تحديد صلاحية البيض للأكل أو درجة الطزاجة (Freshness).**\n"
                    "- النطاق الحالي في المرحلة الأولى مقتصر على تصنيف **خصوبة بيض الدجاج (`Fertile` مقابل `Infertile`)** من صور التشميع بضوء RGB فقط.\n"
                    "- تقييم الطزاجة أو التلف يُذكر في خطط المشروع فقط كمرحلة مستقبلية محتملة، ولا تُصدر أي نصيحة لسلامة الغذاء."
                )
            return (
                "**No — Candle does not currently determine egg freshness or food edibility.**\n"
                "- Phase 1 supports **chicken-egg fertility classification (`Fertile` vs. `Infertile`)** from RGB candling photos only.\n"
                "- Egg freshness grading is noted only as a possible future phase, and Candle does not provide food-safety advice."
            )

        if re.search(r"crack|thermal|hyperspectral|شرخ|كسر|حراري|طيف", lower):
            if lang == "ar":
                return "مشروع Candle يعتمد على كاميرا RGB عادية لتصنيف الخصوبة فقط، ولا يدعم فحص شروخ القشرة أو التصوير الحراري أو الفائق الطيف (Hyperspectral)."
            return "Candle uses standard RGB images for chicken-egg fertility classification only; shell crack inspection, thermal imaging, and hyperspectral imaging are not supported."

        if re.search(r"vet|antibiotic|دواء|علاج بيطري", lower):
            if lang == "ar":
                return "لا أستطيع تقديم استشارات بيطرية أو وصف أدوية. يمكنني شرح نتائج التشميع وأساسيات الخصوبة والتفريخ فقط."
            return "I cannot provide veterinary diagnoses or medical/food-safety advice. I can only help with egg candling, fertility concepts, incubation, and Candle system information."

        if lang == "ar":
            return "هذا السؤال خارج نطاق مشروع Candle. يمكنني مساعدتك في فحص خصوبة بيض الدجاج بالتشميع، التفريخ، تفسير الفحص الحالي، ومعلومات الداتا والموديل."
        return "That topic is outside Candle's scope. I can help with chicken-egg fertility candling, incubation, explaining your scan results, and Candle dataset/model details."

    def _render_gemini_offline_fallback(
        self,
        lang: str,
        route: RouteDecision,
        facts: Dict[str, Any],
        hits: List[Dict[str, Any]],
        reason_code: str,
    ) -> tuple[str, List[str]]:
        """Language-safe fallback when Gemini is unavailable (never dumps English excerpts to Arabic users)."""
        reason_ar = {
            "no_key": "مولّد الإجابات (Gemini) غير مفعّل لعدم توفر مفتاح API.",
            "bad_key": "تم رفض مفتاح Gemini API؛ يرجى مراجعة `GEMINI_API_KEY` في ملف `.env`.",
            "rate_limited": "تم الوصول للحد الأقصى للطلبات حالياً (Rate limit).",
            "timeout": "انتهت مهلة الاتصال بخدمة Gemini.",
            "model_unavailable": "نموذج Gemini المحدد غير متاح حالياً.",
            "network": "تعذر الاتصال بخدمة Gemini بسبب مشكلة في الشبكة.",
        }.get(reason_code, "خدمة توليد الإجابات غير متاحة مؤقتاً.")

        reason_en = {
            "no_key": "The Gemini writer is offline (no API key configured).",
            "bad_key": "The Gemini API key was rejected. Please verify `GEMINI_API_KEY` in `.env`.",
            "rate_limited": "Gemini rate limit reached right now.",
            "timeout": "The Gemini request timed out.",
            "model_unavailable": "No configured Gemini model is currently available.",
            "network": "Network error while contacting Gemini.",
        }.get(reason_code, "The Gemini writer is temporarily unavailable.")

        scan_s = facts.get("current_scan")

        if route.needs_scan and scan_s:
            if not scan_s["has_scan"]:
                msg = (
                    f"({reason_ar})\n\nلم يتم فحص أي بيضة بعد في هذه الجلسة. قم برفع صورة أو التقاطها عبر الكاميرا في غرفة مظلمة بإضاءة خلفية قوية لأشرح لك النتيجة."
                    if lang == "ar"
                    else f"({reason_en})\n\nNo egg scan has been performed in this session yet. Upload or capture a candled egg image first."
                )
                return msg, []

            if not scan_s["detected"]:
                msg = (
                    f"({reason_ar})\n\nتم الفحص لكن لم يتم اكتشاف بيضة (أو لم تجتز الصورة فحص الإضاءة الداكنة). تأكد من التشميع في غرفة مظلمة وتوجيه الضوء خلف البيضة مباشرة."
                    if lang == "ar"
                    else f"({reason_en})\n\nNo egg was detected (or the image failed the dark-background check). Candle in a dark room with a bright light behind the egg."
                )
                return msg, []

            pred = scan_s["prediction"]
            conf_str = format_pct(scan_s.get("confidence")) or "—"
            mock_flag = scan_s["mock"]
            dec_status = scan_s.get("decision_status", "inconclusive")
            raw_cid = scan_s.get("raw_class_id")
            warns = scan_s.get("warning_reasons") or []
            status_text = translate_decision_status(dec_status, lang, "msa_ar" if lang == "ar" else "en")
            translated_warns = [translate_warning_reason(w, lang, "msa_ar" if lang == "ar" else "en") for w in warns]
            if lang == "ar":
                mock_line = "⚠️ **تنبيه:** هذه النتيجة في **وضع المحاكاة (Mock/Demo)** وليست من الموديل الحقيقي.\n" if mock_flag else ""
                typ = (
                    "عادةً ترتبط البيضة المخصبة في التشميع بظهور ظل داكن للجنين وأوعية دموية متفرعة بعد اليوم الخامس تقريباً."
                    if pred == "Fertile"
                    else "عادةً تبدو البيضة غير المخصبة في التشميع متوهجة بشكل متجانس دون شبكة أوعية دموية، لكن البيضة غير المحضّنة أو الفحص المبكر قبل اليوم 5 أو موت الجنين المبكر قد تعطيان مظهراً مشابهاً."
                )
                low_line = " نسبة الثقة أقل من 80% (أو أقل من 60%)؛ لا يُعتمد التصنيف ويُنصح بإعادة التصوير بإضاءة أوضح." if scan_s["low_confidence"] else ""
                warn_line = ("\n- **الملاحظات والتحذيرات:** " + "؛ ".join(translated_warns)) if translated_warns else ""
                msg = (
                    f"({reason_ar})\n\n{mock_line}"
                    f"- **حالة قرار التطبيق:** {status_text} (`{dec_status}` — النتيجة غير معتمدة كحكم بيولوجي قاطع).{warn_line}\n"
                    f"- **التوقع الخام للموديل:** `{pred}` (كلاس خام `{raw_cid}`) بنسبة ثقة **{conf_str}**.{low_line}\n"
                    "- **تنبيه ترتيب الكلاسات:** تعيين `0=Infertile, 1=Fertile` مبني على فحص بصري للفريق ولم يُراجع بعد من خبير دواجن.\n"
                    f"- **التفسير العلمي العام:** {typ}\n"
                    "- **حدود التفسير:** الموديل لا يفحص الأوعية الدموية مباشرة، والبيض المبرّد أو التجاري خارج ظروف التفريخ لا يعني بالضرورة إثباتاً بيولوجياً للخصوبة أو العقم."
                )
                return msg, []

            mock_line = "⚠️ **Note:** This result is from **MOCK (demo) mode**, not the real model.\n" if mock_flag else ""
            typ = (
                "Fertile eggs typically show a dark embryo shadow and branching blood vessels from around day 5 onward."
                if pred == "Fertile"
                else "Infertile ('clear') eggs typically glow evenly without vessels, though unincubated eggs, early candling (<day 5), or early embryonic death can look similar."
            )
            low_line = " Confidence is below the 80% acceptance threshold; re-scan in better lighting or verify manually." if scan_s["low_confidence"] else ""
            warn_line = ("\n- **Warnings:** " + "; ".join(translated_warns)) if translated_warns else ""
            msg = (
                f"({reason_en})\n\n{mock_line}"
                f"- **Decision status:** {status_text} (`{dec_status}`, accepted={scan_s.get('decision_accepted', False)}).{warn_line}\n"
                f"- **Raw YOLO output:** provisional `{pred}` (raw class `{raw_cid}`) at **{conf_str}** confidence.{low_line}\n"
                "- **Class mapping notice:** Serving labels (`0=Infertile, 1=Fertile`) are provisional based on visual inspection and not independently audited by a poultry expert.\n"
                f"- **General scientific context:** {typ}\n"
                "- **Limitations:** The model does not inspect blood vessels directly, and refrigerated/table-egg conditions fall outside validated incubation conditions without proving biological fertility or infertility."
            )
            return msg, []

        # Non-scan scientific question offline fallback
        if lang == "ar":
            if route.primary_intent == Intent.INFERTILITY_CAUSES:
                return (
                    f"({reason_ar})\n\nمن الأسباب الشائعة لعدم إخصاب البيض: نسبة الذكور إلى الإناث غير المناسبة، ضعف خصوبة الديك أو تقدم عمر القطيع، الإجهاد الحراري، أو نقص التغذية (مثل فيتامين E والسيلينيوم). كما يجب التمييز بين البيض غير المخصب وموت الجنين المبكر نتيجة سوء التخزين أو اضطراب حرارة الفقاسة.",
                    [],
                )
            if route.primary_intent == Intent.INCUBATION:
                return (
                    f"({reason_ar})\n\nفترة تفريخ بيض الدجاج نحو 21 يوماً؛ الدرجة الشائعة حوالي 37.5–37.8°م (99.5–100°ف) مع رطوبة 50–55% في الأيام 1–18 وتقليب منتظم، ثم إيقاف التقليب ورفع الرطوبة إلى ~65–75% في الأيام 19–21، مع الالتزام بدليل الفقاسة.",
                    [],
                )
            return (
                f"({reason_ar})\n\nتم استرجاع {len(hits)} مصادر علمية/توثيقية ذات صلة في قاعدة المعرفة، لكن يتعذر تلخيصها بالعربية حالياً بدون Gemini. يمكنك سؤال المساعد عن إحصائيات الداتا أو مواصفات الموديل أو نتيجة الفحص مباشرة.",
                [],
            )

        if hits:
            top_txt = re.sub(r"^#+\s*", "", hits[0]["text"]).replace("\n#", "\n")
            if len(top_txt) > 550:
                top_txt = top_txt[:550].rsplit(" ", 1)[0] + "…"
            return f"({reason_en} Showing the most relevant retrieved passage.)\n\n{top_txt} [1]", [f"[1] {hits[0]['source']}"]

        return f"({reason_en}) I could not find matching passages in the knowledge base for that question.", []

    # ------------------------------------------------------------------ answer
    def answer(
        self,
        message: str,
        history: Optional[List[dict]] = None,
        last_scan: Optional[dict] = None,
        session_id: Optional[str] = None,
        scan_history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sid = session_id or "default"
        state = self.sessions.sync_context(
            sid,
            history=history,
            last_scan=last_scan,
            scan_history=scan_history,
        )

        has_active_scan = bool(state.active_scan and state.active_scan.get("detected"))
        active_scan_id = state.active_scan.get("scan_id") if state.active_scan else None

        # Extract any user-provided egg facts in chat without mutating immutable scan records
        extracted_egg_facts = extract_conversational_egg_facts(message)
        if extracted_egg_facts:
            conversational_notes = self.sessions.update_conversational_egg_notes(
                sid, active_scan_id, extracted_egg_facts
            )
        else:
            conversational_notes = self.sessions.get_conversational_egg_notes(sid, active_scan_id)

        already_explained = self.sessions.get_explained_topics(sid, active_scan_id)

        route = route_intent(
            message,
            last_intent=state.last_intent,
            has_active_scan=has_active_scan,
            last_user_message=state.last_user_message,
        )

        # Pure out-of-scope / prompt injection fast-path
        if route.is_prompt_injection or (route.use_deterministic_only and route.primary_intent == Intent.OUT_OF_SCOPE):
            ans = self._render_out_of_scope(route.language, message, is_injection=route.is_prompt_injection)
            self.sessions.record_turn(sid, message, ans, route.primary_intent, dialect=route.dialect)
            return self._build_response(
                answer=ans,
                sources=[],
                structured_sources=[],
                rag_ready=True,
                route=route,
                scan=state.active_scan,
                scan_summary=None,
                provider_status="deterministic",
                warnings=["prompt_injection_blocked"] if route.is_prompt_injection else [],
                t0=t0,
            )

        facts = self._run_tools(route, state.active_scan, state.scan_history)
        scan_summary = facts.get("current_scan")

        # Deterministic fast-paths for exact data / eval / comparison / app help
        if route.use_deterministic_only:
            if route.primary_intent == Intent.DATASET_STATS:
                ans = self._render_dataset_stats(route.language, facts)
                srcs = ["Dataset profile: data/dataset_profile.json"]
            elif route.primary_intent == Intent.DATASET_CLEANING:
                ans = self._render_dataset_cleaning(route.language, facts)
                srcs = ["Dataset cleaning report: data/datasets_clean.zip (report.json)"]
            elif route.primary_intent == Intent.MODEL_EVALUATION:
                ans = self._render_model_evaluation(route.language, facts)
                srcs = ["Project model audit: docs/01_PROJECT_OVERVIEW.md"]
            elif route.primary_intent == Intent.PREVIOUS_SCAN:
                ans = self._render_previous_scan(route.language, facts)
                srcs = []
            elif route.primary_intent == Intent.APP_HELP:
                ans = self._render_app_help(route.language)
                srcs = ["Candle knowledge base: How to get a good scan"]
            else:
                ans = self._render_out_of_scope(route.language, message)
                srcs = []

            self.sessions.record_turn(sid, message, ans, route.primary_intent, dialect=route.dialect)
            return self._build_response(
                answer=ans,
                sources=srcs,
                structured_sources=[],
                rag_ready=True,
                route=route,
                scan=state.active_scan,
                scan_summary=scan_summary,
                provider_status="deterministic",
                warnings=[],
                t0=t0,
            )

        # Hybrid RAG retrieval
        hits: List[Dict[str, Any]] = []
        if route.needs_rag and self.retriever.ready:
            search_query = route.resolved_query
            # Add concise English context terms only when explaining a scan or following up on one
            if route.needs_scan and state.active_scan and state.active_scan.get("detected"):
                pred = state.active_scan.get("prediction", "")
                if pred:
                    search_query = f"{search_query} {pred} egg candling".strip()
            hits = self.retriever.search(
                search_query,
                k=5,
                max_per_source=2,
                allow_freshness=route.allow_freshness,
                subtopics=route.subtopics,
                prefer_curated=route.prefer_curated,
            )

        excerpts_text = format_excerpts(hits)
        prompt_facts = dict(facts)
        if route.needs_scan and scan_summary is not None:
            prompt_facts["current_scan"] = build_user_facing_scan_facts(
                scan_summary,
                conversational_notes=conversational_notes,
                already_explained=already_explained,
                lang=route.language,
                dialect=route.dialect,
                wants_technical=route.wants_technical_details,
            )
        elif not route.needs_scan:
            prompt_facts.pop("current_scan", None)
            if conversational_notes and route.primary_intent in (
                Intent.CANDLING_INTERPRETATION,
                Intent.INFERTILITY_CAUSES,
                Intent.EMBRYO_DEVELOPMENT,
                Intent.INCUBATION,
            ):
                prompt_facts["user_provided_egg_context"] = dict(conversational_notes)

        prompt = build_user_prompt(
            message=message,
            language=route.language,
            intent_label=route.primary_intent.value,
            tool_facts=prompt_facts,
            excerpts_text=excerpts_text,
            history=state.history,
            dialect=route.dialect,
            response_style=route.response_style,
            wants_technical=route.wants_technical_details,
        )

        allow_metric_nums = route.primary_intent == Intent.MODEL_EVALUATION

        try:
            raw_answer = llm.generate(SYSTEM_PROMPT, prompt)
            cleaned_answer, sources, structured_sources, cit_warnings = validate_and_renumber_citations(raw_answer, hits)
            guarded_answer, guard_warnings = apply_guardrails(
                cleaned_answer,
                language=route.language,
                scan_summary=scan_summary,
                needs_scan=route.needs_scan,
                allow_metric_numbers=allow_metric_nums,
                dialect=route.dialect,
                wants_technical=route.wants_technical_details,
            )
            all_warnings = cit_warnings + guard_warnings

            # Record what topics have been explained for this scan to prevent repetition on follow-ups
            if route.needs_scan and scan_summary and scan_summary.get("has_scan"):
                explained_now = ["scan_overview"]
                if re.search(r"mapping|expert|مبدئ|خبير|ترتيب الكلاسات|تسمية", guarded_answer, re.IGNORECASE):
                    explained_now.append("mapping_discrepancy")
                if re.search(r"confidence|threshold|80%|الثقة|عتبة|حد الاعتماد", guarded_answer, re.IGNORECASE):
                    explained_now.append("confidence_threshold")
                self.sessions.mark_explained_topics(sid, active_scan_id, explained_now)

            self.sessions.record_turn(sid, message, guarded_answer, route.primary_intent, dialect=route.dialect)
            return self._build_response(
                answer=guarded_answer,
                sources=sources,
                structured_sources=structured_sources,
                rag_ready=True,
                route=route,
                scan=state.active_scan,
                scan_summary=scan_summary,
                provider_status="ok",
                warnings=all_warnings,
                t0=t0,
            )
        except llm.LLMError as exc:
            # If user asked about model evaluation/architecture/training and Gemini is offline, serve deterministic tool facts
            if route.primary_intent == Intent.MODEL_EVALUATION:
                ans = self._render_model_evaluation(route.language, facts)
                self.sessions.record_turn(sid, message, ans, route.primary_intent, dialect=route.dialect)
                return self._build_response(
                    answer=ans,
                    sources=["Model evaluation report: evaluation/results/model/eval_report.json"],
                    structured_sources=[],
                    rag_ready=False,
                    route=route,
                    scan=state.active_scan,
                    scan_summary=scan_summary,
                    provider_status=exc.code,
                    warnings=[f"gemini_fallback:{exc.code}"],
                    t0=t0,
                )
            if route.primary_intent in (Intent.MODEL_ARCHITECTURE, Intent.MODEL_TRAINING):
                ans = self._render_model_info(route.language, facts, training_focus=(route.primary_intent == Intent.MODEL_TRAINING))
                self.sessions.record_turn(sid, message, ans, route.primary_intent, dialect=route.dialect)
                return self._build_response(
                    answer=ans,
                    sources=["Model metadata: weights/best.pt & src/serving_config.py"],
                    structured_sources=[],
                    rag_ready=False,
                    route=route,
                    scan=state.active_scan,
                    scan_summary=scan_summary,
                    provider_status=exc.code,
                    warnings=[f"gemini_fallback:{exc.code}"],
                    t0=t0,
                )

            fb_answer, fb_sources = self._render_gemini_offline_fallback(
                route.language,
                route,
                facts,
                hits,
                exc.code,
            )
            self.sessions.record_turn(sid, message, fb_answer, route.primary_intent, dialect=route.dialect)
            return self._build_response(
                answer=fb_answer,
                sources=fb_sources,
                structured_sources=[],
                rag_ready=False,
                route=route,
                scan=state.active_scan,
                scan_summary=scan_summary,
                provider_status=exc.code,
                warnings=[f"gemini_fallback:{exc.code}"],
                t0=t0,
            )

    def _build_response(
        self,
        *,
        answer: str,
        sources: List[str],
        structured_sources: List[Dict[str, Any]],
        rag_ready: bool,
        route: RouteDecision,
        scan: Optional[Dict[str, Any]],
        scan_summary: Optional[Dict[str, Any]],
        provider_status: str,
        warnings: List[str],
        t0: float,
    ) -> Dict[str, Any]:
        retrieval_mode = getattr(self.retriever, "retrieval_mode", "bm25_fallback")
        if retrieval_mode != "hybrid" and f"retrieval:{retrieval_mode}" not in warnings:
            warnings = list(warnings) + [f"retrieval:{retrieval_mode}"]
        return {
            "answer": answer,
            "sources": sources,
            "rag_ready": rag_ready,
            "intent": route.primary_intent.value,
            "scan_id": scan.get("scan_id") if scan else None,
            "provider_status": provider_status,
            "retrieval_mode": retrieval_mode,
            "warnings": warnings,
            "structured_sources": structured_sources,
            "response_time_ms": round((time.perf_counter() - t0) * 1000, 1),
            "follow_up_suggestions": build_followup_suggestions(
                route, scan_summary, route.language, route.dialect
            ),
            "technical_details": build_technical_details(route, scan_summary),
        }
