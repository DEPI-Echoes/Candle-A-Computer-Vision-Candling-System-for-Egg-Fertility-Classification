import sys
import time
from pathlib import Path

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))
from src.pipeline.inference import EggDetector  # noqa: E402
from src.serving_config import CLASS_NAMES      # noqa: E402


def _frame(kind):
    img = np.zeros((480, 640, 3), np.uint8)
    if kind == "egg":
        img[100:400, 220:420] = (30, 120, 255)           # dark room + bright oval
    elif kind == "bright":
        img[:] = (200, 200, 200)                          # lit room / white page
    return av.VideoFrame.from_ndarray(img, format="bgr24")


def _run(proc, kind, seconds=1.5):
    t0 = time.time()
    out = None
    while time.time() - t0 < seconds:
        out = proc.recv(_frame(kind))
        time.sleep(0.03)
    return out


def test_class_mapping():
    assert CLASS_NAMES == ("Infertile", "Fertile")        # verified by the team: 0 = Infertile, 1 = Fertile


def test_live_stable_result_and_bright_rejection():
    from live import LiveProcessor
    p = LiveProcessor(EggDetector(Path("missing.pt"), force_mock=True))
    try:
        out = _run(p, "egg")
        assert out.to_ndarray(format="bgr24").shape == (480, 640, 3)
        s = p.snapshot()
        assert s["state"] == "egg" and s["label"] in CLASS_NAMES and 0.5 < s["confidence"] <= 1
        _run(p, "bright", 2.5)                            # history fills with 'bright' -> egg state must go away
        assert p.snapshot()["state"] == "too_bright"
    finally:
        p.on_ended()


def test_ice_config_default_and_override(monkeypatch):
    import live
    monkeypatch.delenv("CANDLE_ICE_SERVERS_JSON", raising=False)
    assert live.rtc_configuration()["iceServers"][0]["urls"][0].startswith("stun:")
    monkeypatch.setenv("CANDLE_ICE_SERVERS_JSON", '[{"urls":["turn:x:3478"],"username":"u","credential":"c"}]')
    assert live.rtc_configuration()["iceServers"][0]["username"] == "u"


@pytest.mark.skipif(not Path("weights/best.pt").is_file(), reason="needs real weights")
def test_live_with_real_weights():
    import glob, cv2
    from live import LiveProcessor
    p = LiveProcessor(EggDetector(Path("weights/best.pt")))
    try:
        for path in sorted(glob.glob("/tmp/b/test/images/*.jpg"))[:1]:
            img = cv2.imread(path)
            t0 = time.time()
            while time.time() - t0 < 3:
                p.recv(av.VideoFrame.from_ndarray(img, format="bgr24")); time.sleep(0.05)
            assert p.snapshot()["state"] == "egg"
    finally:
        p.on_ended()
