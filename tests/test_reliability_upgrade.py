"""Regression tests for real-world inference reliability, ROI quality, decision engine, and multi-frame stability."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.explainability.image_quality import assess_image_quality
from src.pipeline.class_mapping import MAPPING_VERIFIED, resolve_class_mapping
from src.pipeline.decision_engine import DecisionStatus, evaluate_decision
from src.pipeline.inference import Detection, EggDetector, decode_image
from src.pipeline.service import InputError, run_multiframe_prediction, run_prediction
from src.rag import llm
from src.rag.chatbot import Chatbot


def _encode_bgr(bgr: np.ndarray, fmt: str = "JPEG", quality: int = 92) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, fmt, quality=quality)
    return buf.getvalue()


def _synthetic_candling_bgr(size=(480, 640), egg_bgr=(40, 120, 220), bg_val=10):
    h, w = size
    img = np.full((h, w, 3), bg_val, np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (w // 5, h // 4), 0, 0, 360, egg_bgr, -1)
    # Add texture so contrast & blur aren't flat
    cv2.circle(img, (w // 2 - 20, h // 2 - 15), 18, (20, 60, 140), -1)
    return img


def test_reported_65_percent_refrigerated_table_egg_never_accepted():
    """The exact reported real-world failure mode must NOT be accepted as Fertile."""
    iq = {"status": "good", "issues": [], "recommendations": []}
    meta = {
        "egg_source": "table_egg",
        "incubation_status": "not_incubated",
        "storage_condition": "refrigerated",
        "incubation_day": None,
    }
    dec = evaluate_decision(
        detected=True,
        raw_class_id=1,
        provisional_prediction="Fertile",
        confidence=0.65,
        image_quality=iq,
        egg_metadata=meta,
        mapping_verified=False,
        mock=False,
    )
    assert dec["decision_accepted"] is False
    assert dec["decision_status"] == DecisionStatus.UNSUPPORTED_CONDITIONS.value
    assert "unsupported_table_egg" in dec["warning_reasons"]
    assert "unsupported_not_incubated" in dec["warning_reasons"]
    assert "unsupported_refrigerated_storage" in dec["warning_reasons"]
    assert "low_decision_confidence_below_80" in dec["warning_reasons"]
    assert "unverified_class_mapping" in dec["warning_reasons"]


def test_unverified_mapping_blocks_definitive_acceptance_even_at_high_conf():
    assert MAPPING_VERIFIED is False
    mapping = resolve_class_mapping(1)
    assert mapping["provisional_label"] == "Fertile"
    assert mapping["checkpoint_label"] == "Fertile"
    dec = evaluate_decision(
        detected=True,
        raw_class_id=1,
        provisional_prediction="Fertile",
        confidence=0.96,
        image_quality={"status": "good", "issues": [], "recommendations": []},
        egg_metadata={"egg_source": "hatching_egg", "incubation_status": "incubated", "incubation_day": 7},
        mapping_verified=False,
        mock=False,
    )
    assert dec["decision_accepted"] is False
    assert dec["decision_status"] == DecisionStatus.UNVERIFIED_MAPPING.value


def test_confidence_never_overrides_poor_quality_or_unknown_stage():
    dec_poor = evaluate_decision(
        detected=True,
        raw_class_id=1,
        provisional_prediction="Fertile",
        confidence=0.99,
        image_quality={"status": "poor", "issues": ["roi_overexposed"], "recommendations": ["Lower lamp."]},
        egg_metadata=None,
        mapping_verified=True,
        mock=False,
    )
    assert dec_poor["decision_accepted"] is False
    assert dec_poor["decision_status"] == DecisionStatus.POOR_IMAGE_QUALITY.value

    dec_low = evaluate_decision(
        detected=True,
        raw_class_id=0,
        provisional_prediction="Infertile",
        confidence=0.65,
        image_quality={"status": "good", "issues": [], "recommendations": []},
        egg_metadata=None,
        mapping_verified=True,
        mock=False,
    )
    assert dec_low["decision_accepted"] is False
    assert dec_low["decision_status"] == DecisionStatus.INCONCLUSIVE.value
    assert "unknown_incubation_stage" in dec_low["warning_reasons"]


def test_roi_image_quality_detects_overexposure_saturation_clipping_and_bg():
    # 1. Overexposed / saturated egg ROI
    over_img = _synthetic_candling_bgr(egg_bgr=(255, 255, 255), bg_val=8)
    iq_over = assess_image_quality(over_img, box_xyxy=(180, 110, 460, 370))
    assert iq_over["status"] != "good"
    assert "roi_overexposed" in iq_over["issues"] or "roi_saturated" in iq_over["issues"]

    # 2. Partial visibility (box touching edge)
    iq_clip = assess_image_quality(_synthetic_candling_bgr(), box_xyxy=(0, 50, 220, 300))
    assert iq_clip["partial_visibility"] is True
    assert "partial_visibility" in iq_clip["issues"]
    assert iq_clip["status"] != "good"

    # 3. Background interference (bright region outside egg box)
    bg_img = _synthetic_candling_bgr(bg_val=10)
    bg_img[0:220, 0:640] = (140, 140, 140)
    iq_bg = assess_image_quality(bg_img, box_xyxy=(220, 160, 420, 320))
    assert "background_interference" in iq_bg["issues"]
    assert iq_bg["status"] != "good"

    # 4. Egg too small (< 3% of frame)
    iq_small = assess_image_quality(_synthetic_candling_bgr(), box_xyxy=(300, 220, 340, 260))
    assert "egg_too_small" in iq_small["issues"]
    assert iq_small["status"] == "poor"


def test_multiframe_contradictory_vs_consistent_and_frame_limit(monkeypatch):
    class FakeDet:
        mock = False

        def __init__(self, seq):
            self.seq = list(seq)
            self.idx = 0

        def predict(self, img):
            cls_id, conf = self.seq[self.idx % len(self.seq)]
            self.idx += 1
            return Detection("Fertile" if cls_id == 1 else "Infertile", cls_id, conf, (150, 80, 490, 400))

    raw_bytes = _encode_bgr(_synthetic_candling_bgr())

    # Contradictory frames -> inconclusive
    res_contra = run_multiframe_prediction(FakeDet([(1, 0.90), (0, 0.88), (1, 0.85)]), [raw_bytes, raw_bytes, raw_bytes])
    assert res_contra["decision_accepted"] is False
    assert res_contra["decision_status"] == DecisionStatus.INCONCLUSIVE.value
    assert res_contra["multiframe"]["stable"] is False
    assert "multiframe_unstable" in res_contra["warning_reasons"]

    # Consistent frames -> stable=True, still honors unverified mapping
    res_ok = run_multiframe_prediction(FakeDet([(1, 0.92), (1, 0.90), (1, 0.91)]), [raw_bytes, raw_bytes, raw_bytes])
    assert res_ok["multiframe"]["stable"] is True
    assert res_ok["multiframe"]["agreement_ratio"] == 1.0
    assert res_ok["decision_status"] == DecisionStatus.UNVERIFIED_MAPPING.value

    # > 5 frames rejected
    try:
        run_multiframe_prediction(FakeDet([(1, 0.9)]), [raw_bytes] * 6)
        assert False, "Expected InputError for >5 frames"
    except InputError:
        pass


def test_upload_vs_snapshot_encoding_consistency_real_weights():
    weights = Path("weights/best.pt")
    zip_path = Path("data/datasets_clean.zip")
    if not weights.is_file() or not zip_path.is_file():
        return

    with zipfile.ZipFile(zip_path) as zf:
        first_img = sorted(n for n in zf.namelist() if n.startswith("datasets_clean/test/images/") and n.endswith(".jpg"))[0]
        upload_bytes = zf.read(first_img)

    # Simulate webcam canvas JPEG re-encoding
    decoded = decode_image(upload_bytes)
    snapshot_bytes = _encode_bgr(decoded, fmt="JPEG", quality=92)

    det = EggDetector(weights, force_mock=False)
    r_upload = run_prediction(det, upload_bytes)
    r_snap = run_prediction(det, snapshot_bytes)

    assert r_upload["detected"] is True and r_snap["detected"] is True
    assert r_upload["raw_class_id"] == r_snap["raw_class_id"]
    assert abs(r_upload["confidence"] - r_snap["confidence"]) < 0.03


def test_chatbot_uncertainty_and_refrigerated_table_egg_rules(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    bot = Chatbot()

    scan_ctx = {
        "scan_id": "case_65",
        "detected": True,
        "prediction": "Fertile",
        "provisional_prediction": "Fertile",
        "raw_class_id": 1,
        "confidence": 0.65,
        "mock": False,
        "decision_status": "unsupported_conditions",
        "decision_accepted": False,
        "warning_reasons": ["unsupported_table_egg", "unsupported_refrigerated_storage", "low_decision_confidence_below_80"],
        "egg_metadata": {"egg_source": "table_egg", "incubation_status": "not_incubated", "storage_condition": "refrigerated"},
    }
    res_en = bot.answer("Why did the system say Fertile?", last_scan=scan_ctx, session_id="u_en")
    assert "unsupported_conditions" in res_en["answer"]
    assert "65%" in res_en["answer"]
    assert "outside validated incubation conditions" in res_en["answer"].lower() or "does not" in res_en["answer"].lower()

    res_ar = bot.answer("ليه قال مخصبة مع إنها بيضة تلاجة؟", last_scan=scan_ctx, session_id="u_ar")
    assert "unsupported_conditions" in res_ar["answer"]
    assert "65%" in res_ar["answer"]
    assert "لا يعني" in res_ar["answer"] or "غير معتمدة" in res_ar["answer"]


def test_api_predict_metadata_and_multiframe_endpoints():
    os.environ["CANDLE_MOCK"] = "1"
    from api.main import app

    raw_bytes = _encode_bgr(_synthetic_candling_bgr())
    with TestClient(app) as client:
        r = client.post(
            "/predict",
            files={"file": ("egg.jpg", raw_bytes, "image/jpeg")},
            data={
                "egg_source": "table_egg",
                "incubation_status": "not_incubated",
                "storage_condition": "refrigerated",
            },
        )
        assert r.status_code == 200
        j = r.json()
        assert j["mock"] is True
        assert j["decision_accepted"] is False
        assert j["decision_status"] in ("unsupported_conditions", "poor_image_quality")
        assert "unsupported_table_egg" in j["warning_reasons"]

        rmf = client.post(
            "/predict/multiframe",
            files=[
                ("files", ("f0.jpg", raw_bytes, "image/jpeg")),
                ("files", ("f1.jpg", raw_bytes, "image/jpeg")),
                ("files", ("f2.jpg", raw_bytes, "image/jpeg")),
            ],
            data={"egg_source": "hatching_egg", "incubation_status": "incubated", "incubation_day": "7"},
        )
        assert rmf.status_code == 200
        mfj = rmf.json()
        assert mfj["multiframe"]["frame_count"] == 3
        assert mfj["multiframe"]["stable"] is True
