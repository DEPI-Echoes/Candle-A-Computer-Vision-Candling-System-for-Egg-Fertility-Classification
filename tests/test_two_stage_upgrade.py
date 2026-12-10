"""Targeted tests for the Two-Stage Pipeline, Classifier Path, Single-Egg Enforcement, and RAG Upgrade."""
from __future__ import annotations

import importlib
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.config import PROJECT_ROOT
from src.pipeline.class_mapping import CLASSIFIER_CLASS_NAMES, resolve_classifier_mapping
from src.pipeline.inference import Detection, EggDetector
from src.pipeline.service import run_prediction
from src.rag.chatbot import Chatbot
from src.tools.model_tools import get_available_model_metrics, get_model_information


def _encode_egg_jpg() -> bytes:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.ellipse(img, (320, 240), (110, 150), 0, 0, 360, (40, 110, 235), -1)
    cv2.GaussianBlur(img, (21, 21), 0, dst=img)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_classifier_path_resolution_and_override(monkeypatch, tmp_path):
    import src.serving_config as sc

    monkeypatch.delenv("CANDLE_CLASSIFIER_PATH", raising=False)
    importlib.reload(sc)
    assert sc.CLASSIFIER_PATH == PROJECT_ROOT / "effnet_best.pt"
    assert sc.CLASSIFIER_PATH.is_file()

    custom = tmp_path / "custom_clf.pt"
    monkeypatch.setenv("CANDLE_CLASSIFIER_PATH", str(custom))
    importlib.reload(sc)
    assert sc.CLASSIFIER_PATH == custom.resolve()

    monkeypatch.delenv("CANDLE_CLASSIFIER_PATH", raising=False)
    importlib.reload(sc)


def test_classifier_class_mapping_matches_effnet_checkpoint():
    assert CLASSIFIER_CLASS_NAMES == ("Fertile", "Infertile")
    m0 = resolve_classifier_mapping(0, ["fertile", "infertile"])
    m1 = resolve_classifier_mapping(1, ["fertile", "infertile"])
    assert m0["provisional_label"] == "Fertile"
    assert m1["provisional_label"] == "Infertile"
    assert m0["mapping_verified"] is False


def test_separate_confidences_never_averaged_and_no_yolo_fallback():
    class _TwoStageStub:
        mock = False
        detector_loaded = True
        classifier_loaded = True
        detector_version = "best.pt@det123"
        detector_sha256 = "det123"
        classifier_version = "effnet_best.pt@clf456"
        classifier_sha256 = "clf456"
        model_version = "best.pt@det123+effnet_best.pt@clf456"
        _clf_classes = ["fertile", "infertile"]
        img_size = 640

        def predict_all(self, img, conf_override=None):
            # Detector says class 0 (legacy Infertile) with 0.91, Classifier says class 0 (Fertile) with 0.64
            return [
                Detection(
                    label="Fertile",
                    class_id=0,
                    confidence=0.64,
                    box_xyxy=(100, 80, 340, 380),
                    detection_confidence=0.91,
                    classification_confidence=0.64,
                    classifier_class_id=0,
                    classifier_probabilities={"Fertile": 0.64, "Infertile": 0.36},
                    classification_status="classified",
                    detector_class_id=0,
                    detector_ms=25.0,
                    classifier_ms=12.0,
                )
            ]

    res = run_prediction(_TwoStageStub(), _encode_egg_jpg(), analysis_mode="flexible")
    assert res["detected"] is True
    assert res["prediction"] == "Fertile"
    assert res["detection_confidence"] == 0.91
    assert res["classification_confidence"] == 0.64
    assert res["confidence"] == 0.64  # never averaged with 0.91
    assert res["classifier_probabilities"] == {"Fertile": 0.64, "Infertile": 0.36}
    assert res["detector_version"] == "best.pt@det123"
    assert res["classifier_version"] == "effnet_best.pt@clf456"


def test_classification_unavailable_when_classifier_missing():
    weights = Path("weights/best.pt")
    det_no_clf = EggDetector(weights, force_mock=False, classifier_path=Path("missing_effnet.pt"))
    assert det_no_clf.detector_loaded is True
    assert det_no_clf.classifier_loaded is False

    res = run_prediction(det_no_clf, _encode_egg_jpg(), analysis_mode="flexible")
    assert res["detected"] is True
    assert res["prediction"] is None
    assert res["classification_confidence"] is None
    assert res["confidence"] is None
    assert res["classification_status"] == "unavailable"
    assert res["decision_status"] == "classification_unavailable"
    assert res["decision_accepted"] is False


def test_model_tools_separate_detector_and_classifier_and_metrics_provenance():
    info = get_model_information()
    assert "detector" in info and "classifier" in info
    assert info["detector"]["dedicated_egg_only_detector"] is False
    assert info["classifier"]["architecture"] == "EfficientNet-B0"
    assert info["classifier"]["loaded"] is True
    assert info["classifier"]["class_mapping"] == {0: "Fertile", 1: "Infertile"}

    metrics = get_available_model_metrics()
    clf_m = metrics["classifier_metrics"]
    assert clf_m["reported_test_accuracy"] == 0.9336
    assert clf_m["independent_artifact_verified"] is False


def test_rag_and_assistant_answer_two_stage_questions(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    bot = Chatbot()

    r_ar = bot.answer("إيه الفرق بين YOLO وEfficientNet وليه عندي نسبتين ثقة؟", session_id="ts_ar")
    assert "YOLO" in r_ar["answer"] and "EfficientNet" in r_ar["answer"]

    r_en = bot.answer("What is the difference between YOLO and EfficientNet-B0?", session_id="ts_en")
    assert "Stage-1" in r_en["answer"] and "EfficientNet-B0" in r_en["answer"]


def test_api_health_and_live_include_annotated_false():
    import api.main as api_main

    with TestClient(api_main.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hj = h.json()
        assert "detector_loaded" in hj
        assert "classifier_loaded" in hj

        p = client.post(
            "/predict",
            files={"file": ("live_frame.jpg", _encode_egg_jpg(), "image/jpeg")},
            data={"include_annotated": "false", "input_mode": "live"},
        )
        assert p.status_code == 200
        pj = p.json()
        assert pj["annotated_image_b64"] == ""
        assert pj["input_mode"] == "live"
        assert pj["egg_scan_mode"] == "single"
