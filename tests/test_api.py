import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import os
os.environ["CANDLE_MOCK"] = "1"
from api.main import app  # noqa: E402


def _img(value=None, size=(320, 240)):
    if value is None:                                   # dark background + bright oval = fake candled egg
        arr = np.zeros((size[1], size[0], 3), np.uint8)
        arr[40:200, 100:220] = (30, 120, 255)
    else:
        arr = np.full((size[1], size[0], 3), value, np.uint8)
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "JPEG"); return buf.getvalue()


def test_all():
    with TestClient(app) as c:
        assert c.get("/health").json()["mode"] == "mock"
        r = c.post("/predict", files={"file": ("a.jpg", _img())}).json()
        assert r["detected"] and r["prediction"] in ("Fertile", "Infertile") and r["annotated_image_b64"]
        assert not c.post("/predict", files={"file": ("d.jpg", _img(0))}).json()["detected"]   # dark -> no egg
        bright = c.post("/predict", files={"file": ("b.jpg", _img(200))}).json()            # bright room-like photo
        assert not bright["detected"] and "dark" in bright["message"].lower()
        assert c.post("/predict", files={"file": ("x.txt", b"hello")}).status_code == 400
        assert c.post("/chat", json={"message": "hi"}).status_code == 200
