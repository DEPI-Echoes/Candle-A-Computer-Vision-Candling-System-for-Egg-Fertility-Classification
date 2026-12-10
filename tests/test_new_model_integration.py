"""Integration and regression tests for the new YOLO checkpoint (v3-2) and version tracking."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.pipeline.class_mapping import MAPPING_VERIFIED, resolve_class_mapping
from src.pipeline.inference import EggDetector
from src.pipeline.service import run_multiframe_prediction, run_prediction
from src.rag.chatbot import Chatbot
from src.tools import model_tools
from src.tools.scan_tools import compare_scans

OLD_V3_SHA256 = "47f008f0d68a3a79f75ba9d032c2af2e327fe6dee6f02c519e6bb085453a1fed"


def _encode_bgr(bgr: np.ndarray) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _synthetic_candling_bgr(size=(480, 640)):
    h, w = size
    img = np.full((h, w, 3), 10, np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (w // 5, h // 4), 0, 0, 360, (40, 120, 220), -1)
    cv2.circle(img, (w // 2 - 15, h // 2 - 10), 18, (20, 60, 140), -1)
    return img


def test_new_checkpoint_hash_changed_and_loaded():
    weights = Path("weights/best.pt")
    assert weights.is_file()
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert sha != OLD_V3_SHA256

    info = model_tools.get_model_information(weights)
    assert info["weights_sha256"] == sha
    assert info["checkpoint_loaded"] is True
    assert info["embedded_checkpoint_names"] == {0: "Infertile", 1: "Fertile"}
    assert info["serving_class_names"] == {0: "Fertile", 1: "Infertile"}
    assert info["classifier"]["loaded"] is True
    assert info["class_mapping_aligned_with_checkpoint"] is True
    assert info["class_mapping_verified_by_expert"] is False
    assert info["train_run_name"] == "train_yolov8n_50ep_v3-2"

    det = EggDetector(weights, force_mock=False)
    assert det.mock is False
    assert det.weights_sha256 == sha
    assert det.detector_version == f"best.pt@{sha[:12]}"
    assert det.classifier_loaded is True
    assert det.embedded_names == {0: "Fertile", 1: "Infertile"}


def test_class_mapping_aligned_but_still_provisional():
    assert MAPPING_VERIFIED is False
    m0 = resolve_class_mapping(0)
    m1 = resolve_class_mapping(1)
    assert m0["provisional_label"] == "Infertile" and m0["checkpoint_label"] == "Infertile"
    assert m1["provisional_label"] == "Fertile" and m1["checkpoint_label"] == "Fertile"
    assert m0["mapping_verified"] is False


def test_stale_eval_report_rejected_on_hash_mismatch(tmp_path, monkeypatch):
    stale_file = tmp_path / "eval_stale.json"
    stale_file.write_text(
        json.dumps(
            {
                "checkpoint": {"sha256": OLD_V3_SHA256},
                "metrics_raw_class_ids": {"mAP50": 0.9999, "precision": 0.9999, "total_images": 189},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(model_tools, "MODEL_EVAL_REPORT_PATH", stale_file)
    metrics = model_tools.get_available_model_metrics()
    assert metrics["independent_metrics_available"] is False
    assert metrics["stale_report_detected"] is True
    assert metrics["stale_report_sha256"] == OLD_V3_SHA256
    assert metrics["precision"] is None


def test_current_eval_metrics_match_active_checkpoint_hash():
    info = model_tools.get_model_information()
    metrics = model_tools.get_available_model_metrics()
    assert metrics["independent_metrics_available"] is True
    assert metrics["stale_report_detected"] is False
    assert metrics["checkpoint_sha256"] == info["weights_sha256"]
    assert metrics["biological_mapping_verified"] is False
    assert metrics["historical_previous_model"]["checkpoint_sha256"] == OLD_V3_SHA256


def test_real_static_multiframe_and_version_tracking():
    weights = Path("weights/best.pt")
    zip_path = Path("data/datasets_clean.zip")
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf:
            sample = sorted(n for n in zf.namelist() if n.startswith("datasets_clean/test/images/") and n.endswith(".jpg"))[0]
            img_bytes = zf.read(sample)
    else:
        img_bytes = _encode_bgr(_synthetic_candling_bgr())

    det = EggDetector(weights, force_mock=False)
    r1 = run_prediction(det, img_bytes)
    assert r1["detected"] is True
    assert r1["model_sha256"] == det.weights_sha256
    assert r1["model_version"] == det.model_version
    assert r1["class_mapping_used"] == {"0": "Fertile", "1": "Infertile"}

    rmf = run_multiframe_prediction(det, [img_bytes, img_bytes, img_bytes])
    assert rmf["detected"] is True
    assert rmf["model_sha256"] == det.weights_sha256
    assert rmf["multiframe"]["frame_count"] == 3

    old_scan = {
        "scan_id": "old_1",
        "detected": True,
        "prediction": "Fertile",
        "confidence": 0.90,
        "mock": False,
        "model_version": f"best.pt@{OLD_V3_SHA256[:12]}",
        "model_sha256": OLD_V3_SHA256,
    }
    cmp_res = compare_scans(r1, [old_scan, r1])
    assert cmp_res["comparable"] is True
    assert cmp_res["different_model_versions"] is True


def test_assistant_and_health_reflect_new_model(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    bot = Chatbot()
    res = bot.answer("What is the difference between the previous and new model accuracy?", session_id="mod_cmp")
    assert "train_yolov8n_50ep_v3-2" in res["answer"]
    assert res["intent"] == "model_evaluation"

    # Real API check (unset CANDLE_MOCK briefly if set, or verify /health structure)
    from api.main import app

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hj = h.json()
        assert "model_version" in hj
        assert "weights_sha256" in hj
