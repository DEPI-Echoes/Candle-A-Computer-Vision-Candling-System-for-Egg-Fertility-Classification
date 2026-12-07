"""Tests for new /api/model-info, /api/dataset-info, /api/chat/reset, and mapping metadata."""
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


def test_insights_endpoints_and_mapping_warning():
    with TestClient(app) as client:
        mi = client.get("/api/model-info")
        assert mi.status_code == 200
        mij = mi.json()
        assert mij["model"]["input_image_size"] == 640
        assert mij["model"]["class_mapping_verified_by_expert"] is False
        assert mij["rag"]["chunks"] > 0

        di = client.get("/api/dataset-info")
        assert di.status_code == 200
        dij = di.json()
        assert dij["summary"]["cleaned_dataset"]["total_images"] == 3527
        assert dij["summary"]["original_dataset"]["total_images"] == 4396

        pr = client.post("/predict", files={"file": ("egg.jpg", _candled_jpg())})
        assert pr.status_code == 200
        pj = pr.json()
        assert pj["mapping_verified"] is False
        assert pj["mapping_warning"]
        assert pj["raw_class_id"] in (0, 1)

        rst = client.post("/api/chat/reset", json={"session_id": "test_reset_sess"})
        assert rst.status_code == 200
        assert rst.json() == {"status": "ok", "session_id": "test_reset_sess"}
