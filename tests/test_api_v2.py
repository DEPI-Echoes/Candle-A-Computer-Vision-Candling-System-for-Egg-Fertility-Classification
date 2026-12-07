"""API v2 tests verifying backward compatibility + extended ScanContext & ChatResponse."""
from __future__ import annotations

import io
import os

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

os.environ["CANDLE_MOCK"] = "1"
from api.main import app  # noqa: E402


def _candled_jpg() -> bytes:
    arr = np.zeros((240, 320, 3), np.uint8)
    arr[40:200, 100:220] = (30, 120, 255)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG")
    return buf.getvalue()


def test_health_predict_and_extended_chat_contract():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hj = h.json()
        assert hj["status"] == "ok"
        assert "retrieval_mode" in hj
        assert "dataset_profile_ready" in hj

        p = client.post("/predict", files={"file": ("egg.jpg", _candled_jpg())})
        assert p.status_code == 200
        pj = p.json()
        assert pj["detected"] is True
        assert pj["scan_id"]
        assert pj["image_quality_status"] in ("good", "warning", "poor")
        assert pj["mock"] is True

        # Chat with extended ScanContext and session_id
        c = client.post(
            "/chat",
            json={
                "message": "How many images are in the dataset?",
                "session_id": "api_test_sess",
                "last_scan": {
                    "scan_id": pj["scan_id"],
                    "detected": pj["detected"],
                    "prediction": pj["prediction"],
                    "confidence": pj["confidence"],
                    "mock": pj["mock"],
                    "image_quality_status": pj["image_quality_status"],
                },
            },
        )
        assert c.status_code == 200
        cj = c.json()
        assert "3,527" in cj["answer"]
        assert cj["intent"] == "dataset_stats"
        assert cj["rag_ready"] is True

        # Validation on invalid empty message
        bad = client.post("/chat", json={"message": ""})
        assert bad.status_code == 422
