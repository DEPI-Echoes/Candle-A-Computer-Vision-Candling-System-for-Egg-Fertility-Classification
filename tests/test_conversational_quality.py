"""Regression tests for Candle conversational intelligence, memory, guardrails, and response formatting."""
from __future__ import annotations

import os
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from src.assistant.context_manager import SessionManager, extract_conversational_egg_facts
from src.assistant.guardrails import apply_guardrails
from src.assistant.intent_router import detect_dialect, route_intent
from src.assistant.presentation import (
    build_user_facing_scan_facts,
    format_pct,
    translate_decision_status,
    translate_warning_reason,
)
from src.assistant.schemas import Intent
from src.rag import llm
from src.rag.chatbot import Chatbot


@pytest.fixture(autouse=True)
def _no_real_gemini(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    llm.reset_rate_limiter()


def test_numerical_consistency_across_repeated_turns():
    assert format_pct(0.65) == "65%"
    assert format_pct(0.854) == "85.4%"
    assert format_pct(0.80) == "80%"

    scan_summary = {
        "has_scan": True,
        "detected": True,
        "prediction": "Fertile",
        "provisional_prediction": "Fertile",
        "raw_class_id": 1,
        "confidence": 0.854,
        "acceptance_threshold": 0.80,
        "decision_status": "unverified_mapping",
        "decision_accepted": False,
        "mock": False,
        "image_quality_status": "good",
        "warning_reasons": ["unverified_class_mapping"],
        "recommendations": [],
        "multiframe": {
            "frame_count": 3,
            "detected_frames": 3,
            "stable": True,
            "agreement_ratio": 1.0,
            "mean_confidence": 0.854,
            "frame_results": [
                {"frame_index": 0, "detected": True, "provisional_prediction": "Fertile", "confidence": 0.851},
                {"frame_index": 1, "detected": True, "provisional_prediction": "Fertile", "confidence": 0.856},
                {"frame_index": 2, "detected": True, "provisional_prediction": "Fertile", "confidence": 0.855},
            ],
        },
    }

    f1 = build_user_facing_scan_facts(scan_summary, lang="en", dialect="en", wants_technical=False)
    f2 = build_user_facing_scan_facts(scan_summary, lang="ar", dialect="egyptian_ar", wants_technical=False)

    assert f1["confidence"] == f2["confidence"] == "85.4%"
    assert f1["acceptance_threshold"] == f2["acceptance_threshold"] == "80%"
    assert f1["multiframe"]["mean_confidence"] == f2["multiframe"]["mean_confidence"] == "85.4%"
    assert [x["confidence"] for x in f1["multiframe"]["per_frame"]] == ["85.1%", "85.6%", "85.5%"]


def test_conversational_egg_facts_isolated_from_historical_scans():
    sm = SessionManager()
    orig_scan: Dict[str, Any] = {
        "scan_id": "scan_hist_1",
        "detected": True,
        "prediction": "Fertile",
        "confidence": 0.65,
        "egg_metadata": {"storage_condition": "unknown", "egg_source": "unknown", "incubation_status": "unknown"},
    }
    sm.sync_context("sess_meta", last_scan=orig_scan, scan_history=[orig_scan])

    # Refrigeration phrase must NOT infer not_incubated automatically
    fridge_facts = extract_conversational_egg_facts("البيضة دي من التلاجة")
    assert fridge_facts.get("storage_condition") == "refrigerated"
    assert "incubation_status" not in fridge_facts
    assert fridge_facts.get("source") == "user_conversation"

    table_facts = extract_conversational_egg_facts("This is a table egg on day 7")
    assert table_facts.get("egg_source") == "table_egg"
    assert table_facts.get("incubation_day") == 7

    merged = sm.update_conversational_egg_notes("sess_meta", "scan_hist_1", fridge_facts)
    assert merged["storage_condition"] == "refrigerated"

    # Original scan record & history must remain unmutated
    state = sm.get_or_create("sess_meta")
    assert state.active_scan["egg_metadata"]["storage_condition"] == "unknown"
    assert state.scan_history[0]["egg_metadata"]["storage_condition"] == "unknown"

    # Switching to another scan_id does NOT leak scan_hist_1 conversational notes
    assert sm.get_conversational_egg_notes("sess_meta", "scan_hist_2") == {}


def test_guardrails_block_unsupported_attribution_and_sanitize_identifiers():
    bad_en = (
        "The model classified this egg as Fertile because it appeared transparent. "
        "However decision_status is unverified_mapping due to unsupported_table_egg in serving_config.py."
    )
    out_en, warns_en = apply_guardrails(bad_en, language="en", dialect="en", wants_technical=False)
    assert "flagged_unsupported_attribution" in warns_en
    assert "sanitized_internal_identifiers" in warns_en
    assert "serving_config.py" not in out_en
    assert "unverified_mapping" not in out_en
    assert "unsupported_table_egg" not in out_en

    bad_ar = "الموديل صنّف البيضة غير مخصبة لأنها شفافة جداً، وحالة النتيجة unsupported_conditions."
    out_ar, warns_ar = apply_guardrails(bad_ar, language="ar", dialect="egyptian_ar", wants_technical=False)
    assert "flagged_unsupported_attribution" in warns_ar
    assert "sanitized_internal_identifiers" in warns_ar
    assert "unsupported_conditions" not in out_ar

    # When technical details ARE requested, internal identifiers are preserved
    tech_out, tech_warns = apply_guardrails(
        "serving_config.py uses raw_class_id=1.",
        language="en",
        dialect="en",
        wants_technical=True,
    )
    assert "sanitized_internal_identifiers" not in tech_warns
    assert "serving_config.py" in tech_out


def test_dialect_detection_and_short_confirmation_and_no_scan_leakage():
    assert detect_dialect("طب أنت متأكد؟") == "egyptian_ar"
    assert detect_dialect("ما أسباب عدم إخصاب بيض الدجاج؟") == "msa_ar"
    assert detect_dialect("What causes egg infertility?") == "en"

    r_confirm_ar = route_intent("طب أنت متأكد؟", last_intent=Intent.CURRENT_SCAN, has_active_scan=True)
    assert r_confirm_ar.response_style == "short_confirmation"
    assert r_confirm_ar.dialect == "egyptian_ar"

    r_confirm_en = route_intent("Are you sure?", last_intent=Intent.CURRENT_SCAN, has_active_scan=True)
    assert r_confirm_en.response_style == "short_confirmation"

    # General scientific questions must NOT attach the active scan
    r_sci_ar = route_intent("إيه الفرق بين عدم الإخصاب وموت الجنين المبكر؟", has_active_scan=True)
    assert r_sci_ar.needs_scan is False
    assert r_sci_ar.primary_intent == Intent.EMBRYO_DEVELOPMENT

    r_sci_en = route_intent("What causes chicken egg infertility?", has_active_scan=True)
    assert r_sci_en.needs_scan is False
    assert r_sci_en.primary_intent == Intent.INFERTILITY_CAUSES


def test_explained_topics_anti_repetition_and_reset():
    sm = SessionManager()
    sm.mark_explained_topics("s1", "scan_a", ["scan_overview", "mapping_discrepancy"])
    assert sm.get_explained_topics("s1", "scan_a") == {"scan_overview", "mapping_discrepancy"}
    assert sm.get_explained_topics("s1", "scan_b") == set()

    sm.reset("s1")
    assert sm.get_explained_topics("s1", "scan_a") == set()


def test_warning_and_status_translations_cover_all_codes():
    codes = [
        "mock_mode_active",
        "poor_image_quality",
        "image_quality_warnings",
        "unsupported_table_egg",
        "unsupported_not_incubated",
        "unsupported_refrigerated_storage",
        "early_incubation_day_below_5",
        "unknown_incubation_stage",
        "multiframe_unstable",
        "unverified_class_mapping",
        "low_decision_confidence_below_80",
        "quality:roi_overexposed",
        "quality:roi_saturated",
        "quality:background_interference",
        "quality:partial_visibility",
        "quality:egg_too_small",
    ]
    for c in codes:
        for lang, dialect in (("en", "en"), ("ar", "egyptian_ar"), ("ar", "msa_ar")):
            txt = translate_warning_reason(c, lang, dialect)
            assert txt and "_" not in txt

    for status in (
        "fertile_prediction",
        "infertile_prediction",
        "inconclusive",
        "poor_image_quality",
        "no_egg_detected",
        "unsupported_conditions",
        "unverified_mapping",
    ):
        assert "_" not in translate_decision_status(status, "en", "en")
        assert "_" not in translate_decision_status(status, "ar", "egyptian_ar")


def test_orchestrator_records_conversation_notes_and_returns_followups(monkeypatch):
    captured_prompts = []

    def _fake_generate(system_prompt, user_prompt, **kwargs):
        captured_prompts.append(user_prompt)
        return "النتيجة هنا مش حاسمة عشان الثقة 65% أقل من 80%، وكون البيضة من التلاجة بيخليها بره ظروف التحضين العادية."

    monkeypatch.setattr(llm, "generate", _fake_generate)
    bot = Chatbot()
    scan = {
        "scan_id": "sc_conv_1",
        "detected": True,
        "prediction": "Fertile",
        "provisional_prediction": "Fertile",
        "raw_class_id": 1,
        "confidence": 0.65,
        "mock": False,
        "decision_status": "inconclusive",
        "decision_accepted": False,
        "warning_reasons": ["unverified_class_mapping", "low_decision_confidence_below_80"],
    }

    r1 = bot.answer("فسّرلي النتيجة دي", last_scan=scan, session_id="conv_sess")
    assert r1["provider_status"] == "ok"
    assert len(r1["follow_up_suggestions"]) >= 2
    assert r1["technical_details"]["scan"]["confidence"] == "65%"
    assert "serving_config.py" not in r1["answer"]

    # Turn 2: user adds fridge info -> stored as user_provided_egg_context, scan_overview already marked explained
    r2 = bot.answer("البيضة دي من التلاجة", last_scan=scan, session_id="conv_sess")
    assert len(captured_prompts) == 2
    assert "refrigerated" in captured_prompts[1]
    assert "scan_overview" in captured_prompts[1]
    assert scan.get("egg_metadata") is None  # scan record stayed untouched


def test_chat_api_returns_followups_and_technical_details():
    os.environ["CANDLE_MOCK"] = "1"
    from api.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/chat",
            json={"message": "How many images are in the dataset?", "session_id": "api_followups"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "follow_up_suggestions" in body and len(body["follow_up_suggestions"]) >= 2
        assert "technical_details" in body and body["technical_details"]["intent"] == "dataset_stats"
