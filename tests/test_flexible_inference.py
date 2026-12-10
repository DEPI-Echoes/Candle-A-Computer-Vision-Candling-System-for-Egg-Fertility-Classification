"""Regression tests for Flexible, Scientific, and Debug analysis modes, multi-egg support, and relaxed quality."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.explainability.image_quality import assess_image_quality
from src.pipeline.decision_engine import DecisionStatus, classify_confidence_level, evaluate_decision
from src.pipeline.inference import Detection, EggDetector
from src.pipeline.service import run_multiframe_prediction, run_prediction
from src.rag import llm
from src.rag.chatbot import Chatbot
from src.serving_config import WEIGHTS_PATH


def _enc(bgr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _bright_clutter_egg_bgr() -> np.ndarray:
    img = np.full((480, 640, 3), 210, np.uint8)
    # Clutter / hand + off-center textured egg
    cv2.rectangle(img, (20, 180), (180, 440), (130, 160, 200), -1)
    cv2.ellipse(img, (480, 140), (85, 110), 25, 0, 360, (55, 130, 215), -1)
    cv2.circle(img, (475, 135), 14, (25, 70, 150), -1)
    return img


def test_flexible_mode_runs_bright_cluttered_offcenter_without_dark_room_block():
    det = EggDetector(Path("missing.pt"), force_mock=True)
    raw = _enc(_bright_clutter_egg_bgr())

    flex = run_prediction(det, raw, analysis_mode="flexible")
    assert flex["analysis_mode"] == "flexible"
    assert flex["detected"] is True
    assert flex["prediction"] in ("Fertile", "Infertile")
    assert flex["scientifically_verified"] is False
    assert flex["decision_accepted"] is False
    assert flex["quality_status"] in ("good", "warning")

    # Strict scientific mode still gates out bright room pre-YOLO
    sci = run_prediction(det, raw, analysis_mode="scientific")
    assert sci["analysis_mode"] == "scientific"
    assert sci["detected"] is False
    assert sci["decision_status"] == DecisionStatus.NO_EGG_DETECTED.value


def test_advisory_image_quality_in_flexible_vs_strict_scientific():
    bg_img = _bright_clutter_egg_bgr()
    iq_flex = assess_image_quality(bg_img, box_xyxy=(395, 30, 565, 250), analysis_mode="flexible")
    assert "bright_background" in iq_flex["issues"]
    assert iq_flex["status"] == "warning"  # advisory, NOT poor

    iq_sci = assess_image_quality(bg_img, box_xyxy=(395, 30, 565, 250), analysis_mode="scientific")
    assert iq_sci["status"] == "poor"


def test_confidence_bands_thresholds_and_debug_mode():
    assert classify_confidence_level(0.85, 0.15) == "high"
    assert classify_confidence_level(0.61, 0.15) == "moderate"
    assert classify_confidence_level(0.22, 0.15) == "low"
    assert classify_confidence_level(0.10, 0.15) == "none"

    class FixedDet:
        mock = False
        weights_sha256 = "abc1234567890000"
        model_version = "best.pt@abc123456789"
        embedded_names = {0: "Infertile", 1: "Fertile"}
        img_size = 640

        def predict_all(self, img, conf_override=None):
            dets = [
                Detection("Fertile", 1, 0.61, (100, 80, 260, 280)),
                Detection("Infertile", 0, 0.19, (340, 120, 500, 320)),
            ]
            thr = 0.15 if conf_override is None else float(conf_override)
            return [d for d in dets if d.confidence >= thr]

    raw = _enc(_bright_clutter_egg_bgr())

    # Single-egg-only: primary detection is returned, secondary candidate is in secondary_candidates
    dbg = run_prediction(FixedDet(), raw, analysis_mode="debug", conf_threshold=0.15)
    assert dbg["analysis_mode"] == "debug"
    assert dbg["detected_count"] == 1
    assert len(dbg["detections"]) == 1
    assert len(dbg["secondary_candidates"]) == 1
    assert dbg["detections"][0]["confidence_level"] == "moderate"
    assert dbg["debug_telemetry"] is not None
    assert dbg["scientifically_verified"] is False

    # Threshold 0.50 drops the 0.19 detection cleanly
    high_thr = run_prediction(FixedDet(), raw, analysis_mode="flexible", conf_threshold=0.50)
    assert high_thr["detected_count"] == 1
    assert high_thr["prediction"] == "Fertile"


def test_multiframe_partial_disagreement_shows_majority_provisional():
    class SeqDet:
        mock = False
        weights_sha256 = "sha"
        model_version = "best.pt@sha"
        embedded_names = {0: "Infertile", 1: "Fertile"}
        img_size = 640

        def __init__(self):
            self.seq = [(1, 0.72), (0, 0.55), (1, 0.68)]
            self.i = 0

        def predict_all(self, img, conf_override=None):
            cid, conf = self.seq[self.i % len(self.seq)]
            self.i += 1
            return [Detection("Fertile" if cid == 1 else "Infertile", cid, conf, (100, 80, 400, 360))]

    raw = _enc(_bright_clutter_egg_bgr())
    mf = run_multiframe_prediction(SeqDet(), [raw, raw, raw], analysis_mode="flexible")
    assert mf["detected"] is True
    assert mf["multiframe"]["stable"] is False
    assert mf["multiframe"]["contradictory"] is True
    assert mf["multiframe"]["majority_prediction"] == "Fertile"
    # Averaged ONLY across the 2 matching Fertile frames (0.72 + 0.68)/2 = 0.70, never averaging Infertile 0.55!
    assert abs(mf["confidence"] - 0.70) < 1e-4


def test_no_egg_flat_scene_not_falsely_predicted():
    det = EggDetector(Path("missing.pt"), force_mock=True)
    flat_white = _enc(np.full((480, 640, 3), 240, np.uint8))
    res = run_prediction(det, flat_white, analysis_mode="flexible")
    assert res["detected"] is False
    assert res["confidence_level"] == "none"
    assert res["prediction"] is None

    if WEIGHTS_PATH.is_file():
        real_det = EggDetector(WEIGHTS_PATH, force_mock=False)
        res_real = run_prediction(real_det, flat_white, analysis_mode="flexible")
        assert res_real["detected"] is False


def test_api_predict_accepts_flexible_mode_and_threshold():
    import os

    os.environ["CANDLE_MOCK"] = "1"
    from api.main import app

    raw = _enc(_bright_clutter_egg_bgr())
    with TestClient(app) as client:
        r_flex = client.post(
            "/predict",
            files={"file": ("egg.jpg", raw, "image/jpeg")},
            data={"analysis_mode": "flexible", "conf_threshold": "0.15"},
        )
        assert r_flex.status_code == 200
        j = r_flex.json()
        assert j["analysis_mode"] == "flexible"
        assert j["detection_threshold"] == 0.15
        assert j["detected"] is True
        assert j["scientifically_verified"] is False
        assert "detections" in j and len(j["detections"]) == j["detected_count"]


def test_assistant_flexible_moderate_confidence_and_real_world_capture_questions(monkeypatch):
    seen_prompts = []

    def _fake_gen(system_prompt, user_prompt, **kwargs):
        seen_prompts.append(user_prompt)
        return "الموديل رجّح إنها مخصبة بثقة 61%، ودي نتيجة مبدئية لأن التصوير في إضاءة عادية بيحتاج توضيح أكتر للتأكد."

    monkeypatch.setattr(llm, "generate", _fake_gen)
    bot = Chatbot()
    scan = {
        "scan_id": "flex_61",
        "detected": True,
        "prediction": "Fertile",
        "provisional_prediction": "Fertile",
        "raw_class_id": 1,
        "confidence": 0.61,
        "confidence_level": "moderate",
        "analysis_mode": "flexible",
        "decision_status": "inconclusive",
        "decision_accepted": False,
        "scientifically_verified": False,
        "image_quality_status": "warning",
        "warning_reasons": ["quality:bright_background", "low_decision_confidence_below_80", "unverified_class_mapping"],
    }
    out = bot.answer("ليه البيضة دي مخصبة؟", last_scan=scan, session_id="flex_chat")
    assert out["provider_status"] == "ok"
    assert "61%" in seen_prompts[0]
    assert "moderate" in seen_prompts[0]

    # Verify real-world capture questions route cleanly (never out_of_scope)
    from src.assistant.intent_router import route_intent

    r_dark = route_intent("لازم أصورها في الضلمة؟")
    assert r_dark.primary_intent.value != "out_of_scope"

    r_hand = route_intent("في إيدي حاجة جنب البيضة، ده عادي؟")
    assert r_hand.primary_intent.value != "out_of_scope"
