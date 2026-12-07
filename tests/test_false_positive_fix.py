from __future__ import annotations

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.assistant.presentation import build_user_facing_scan_facts
from src.pipeline.inference import Detection, EggDetector, deduplicate_detections
from src.pipeline.service import run_multiframe_prediction, run_prediction
from src.serving_config import (
    DEBUG_CANDIDATE_CONF_THRESHOLD,
    DEFAULT_EGG_SCAN_MODE,
    FLEXIBLE_CONF_THRESHOLD,
    NMS_IOU_THRESHOLD,
)
from src.tools.scan_tools import summarize_scan


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _bright_clutter_egg_bgr() -> np.ndarray:
    """Bright desk scene with an egg-like oval and non-egg hand/phone clutter."""
    img = np.full((480, 640, 3), 205, dtype=np.uint8)
    cv2.ellipse(img, (180, 240), (70, 95), 0, 0, 360, (195, 220, 245), -1)
    cv2.rectangle(img, (410, 120), (580, 390), (40, 40, 45), -1)
    cv2.ellipse(img, (380, 290), (28, 70), 20, 0, 360, (140, 175, 210), -1)
    return img


def _empty_tray_bgr() -> np.ndarray:
    img = np.full((480, 640, 3), 185, dtype=np.uint8)
    for cx in (160, 320, 480):
        for cy in (160, 320):
            cv2.circle(img, (cx, cy), 45, (140, 140, 145), 3)
    return img


class _ScenarioDetector:
    """Mock detector simulating egg (0.82) + finger/phone false positive (0.48)."""

    mock = False
    embedded_names = {0: "Infertile", 1: "Fertile"}
    img_size = 640
    iou = NMS_IOU_THRESHOLD

    def __init__(self, candidates: list[Detection] | None = None):
        self.candidates = candidates or [
            Detection("Infertile", 0, 0.82, (110, 145, 250, 335)),
            Detection("Infertile", 0, 0.48, (370, 120, 580, 390)),
        ]
        self.calls: list[float | None] = []

    def predict_all(
        self, img: np.ndarray, conf_override: float | None = None, iou_override: float | None = None
    ) -> list[Detection]:
        self.calls.append(conf_override)
        thr = FLEXIBLE_CONF_THRESHOLD if conf_override is None else float(conf_override)
        return [d for d in self.candidates if d.confidence >= thr]


def test_default_thresholds_and_modes_match_policy():
    assert FLEXIBLE_CONF_THRESHOLD == 0.50
    assert DEBUG_CANDIDATE_CONF_THRESHOLD == 0.15
    assert DEFAULT_EGG_SCAN_MODE == "single"
    assert NMS_IOU_THRESHOLD == 0.45


def test_flexible_default_050_blocks_finger_phone_048_false_positive():
    det = _ScenarioDetector()
    raw = _encode_jpg(_bright_clutter_egg_bgr())

    out = run_prediction(det, raw, analysis_mode="flexible")

    assert out["analysis_mode"] == "flexible"
    assert out["egg_scan_mode"] == "single"
    assert out["detection_threshold"] == 0.50
    assert out["detected"] is True
    assert out["detected_count"] == 1
    assert out["prediction"] == "Infertile"
    assert round(float(out["confidence"]), 2) == 0.82
    assert out["secondary_candidates"] == []
    assert out["debug_telemetry"] is None


def test_single_egg_mode_vs_multiple_eggs_mode_and_secondary_candidates():
    two_eggs_and_fp = [
        Detection("Fertile", 1, 0.86, (100, 140, 230, 320)),
        Detection("Infertile", 0, 0.64, (320, 140, 450, 320)),
        Detection("Infertile", 0, 0.41, (480, 180, 590, 380)),
    ]
    raw = _encode_jpg(_bright_clutter_egg_bgr())

    # Single Egg Mode (default): keep top-1 primary detection, preserve secondary > 0.50 candidate
    single = run_prediction(_ScenarioDetector(two_eggs_and_fp), raw, analysis_mode="flexible")
    assert single["egg_scan_mode"] == "single"
    assert single["detected_count"] == 1
    assert len(single["detections"]) == 1
    assert single["detections"][0]["prediction"] == "Fertile"
    assert len(single["secondary_candidates"]) == 1
    assert single["secondary_candidates"][0]["prediction"] == "Infertile"
    assert round(float(single["secondary_candidates"][0]["confidence"]), 2) == 0.64

    # Multiple Eggs Mode: keep all qualifying >= 0.50 detections
    multi = run_prediction(
        _ScenarioDetector(two_eggs_and_fp),
        raw,
        analysis_mode="flexible",
        egg_scan_mode="multiple",
    )
    assert multi["egg_scan_mode"] == "multiple"
    assert multi["detected_count"] == 2
    assert len(multi["detections"]) == 2
    assert multi["secondary_candidates"] == []

    # Presentation & AI assistant scan summary reflect egg_scan_mode + secondary_candidates cleanly
    summary = summarize_scan(single)
    assert summary["egg_scan_mode"] == "single"
    assert len(summary["secondary_candidates"]) == 1

    facts = build_user_facing_scan_facts(summary, wants_technical=True)
    assert facts["egg_scan_mode"] == "single"
    assert facts["technical_fields"]["secondary_candidates_count"] == 1


def test_debug_mode_preserves_low_conf_candidates_in_telemetry_only():
    det = _ScenarioDetector(
        [
            Detection("Infertile", 0, 0.82, (110, 145, 250, 335)),
            Detection("Infertile", 0, 0.48, (370, 120, 580, 390)),
        ]
    )
    raw = _encode_jpg(_bright_clutter_egg_bgr())

    dbg = run_prediction(det, raw, analysis_mode="debug", conf_threshold=0.50)

    assert dbg["analysis_mode"] == "debug"
    # Primary count remains 1 (not inflated by 0.48 low-conf candidate)
    assert dbg["detected_count"] == 1
    assert len(dbg["detections"]) == 1
    telemetry = dbg["debug_telemetry"]
    assert telemetry["detection_threshold"] == 0.50
    assert telemetry["nms_iou"] == NMS_IOU_THRESHOLD
    assert telemetry["agnostic_nms"] is True
    assert telemetry["detection_count"] == 1
    assert len(telemetry["low_confidence_candidates"]) == 1
    assert round(float(telemetry["low_confidence_candidates"][0]["confidence"]), 2) == 0.48


def test_no_egg_empty_tray_scene_stays_unconstrained_and_returns_zero_detections():
    det = _ScenarioDetector(
        [Detection("Infertile", 0, 0.34, (115, 115, 205, 205))]
    )
    raw = _encode_jpg(_empty_tray_bgr())

    out = run_prediction(det, raw, analysis_mode="flexible")

    assert out["detected"] is False
    assert out["detected_count"] == 0
    assert out["detections"] == []
    assert out["prediction"] is None
    assert "No egg detected" in out["message"]


def test_deduplicate_detections_suppresses_same_egg_duplicate_boxes_keeps_distinct():
    # Two cross-class boxes on the same egg (IoU > 0.50) + one separate egg nearby
    raw_dets = [
        Detection("Fertile", 1, 0.84, (100, 100, 220, 260)),
        Detection("Infertile", 0, 0.71, (104, 102, 218, 258)),
        Detection("Infertile", 0, 0.68, (280, 100, 400, 260)),
    ]
    deduped, suppressed = deduplicate_detections(raw_dets, iou_threshold=0.50)
    assert suppressed == 1
    assert len(deduped) == 2
    assert [round(d.confidence, 2) for d in deduped] == [0.84, 0.68]


def test_egg_detector_passes_agnostic_nms_and_iou():
    seen_kwargs: list[dict] = []

    class _FakeYOLO:
        names = {0: "Infertile", 1: "Fertile"}

        def predict(self, img, **kwargs):
            seen_kwargs.append(kwargs)
            return [type("Res", (), {"boxes": None, "probs": None})()]

    det = EggDetector.__new__(EggDetector)
    det.mock = False
    det.conf = 0.50
    det.iou = 0.45
    det.img_size = 640
    det.embedded_names = {0: "Infertile", 1: "Fertile"}
    det.model = _FakeYOLO()
    import threading
    det._lock = threading.Lock()

    det.predict_all(np.zeros((240, 320, 3), dtype=np.uint8))

    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["agnostic_nms"] is True
    assert seen_kwargs[0]["iou"] == 0.45
    assert seen_kwargs[0]["conf"] == 0.50


def test_multiframe_single_vs_multiple_egg_mode():
    det = _ScenarioDetector(
        [
            Detection("Fertile", 1, 0.83, (100, 120, 240, 300)),
            Detection("Infertile", 0, 0.62, (320, 120, 460, 300)),
        ]
    )
    frame = _encode_jpg(_bright_clutter_egg_bgr())

    mf_single = run_multiframe_prediction(
        det, [frame, frame], analysis_mode="flexible", egg_scan_mode="single"
    )
    assert mf_single["egg_scan_mode"] == "single"
    assert mf_single["detected_count"] == 1
    assert len(mf_single["secondary_candidates"]) == 1

    mf_multi = run_multiframe_prediction(
        det, [frame, frame], analysis_mode="flexible", egg_scan_mode="multiple"
    )
    assert mf_multi["egg_scan_mode"] == "multiple"
    assert mf_multi["detected_count"] == 2
    assert mf_multi["secondary_candidates"] == []


def test_api_predict_accepts_single_and_multiple_egg_scan_mode():
    import api.main as api_main

    fake_det = _ScenarioDetector(
        [
            Detection("Fertile", 1, 0.85, (100, 120, 230, 300)),
            Detection("Infertile", 0, 0.63, (320, 120, 450, 300)),
        ]
    )
    raw = _encode_jpg(_bright_clutter_egg_bgr())

    with TestClient(api_main.app) as client:
        api_main.app.state.detector = fake_det

        r_single = client.post(
            "/predict",
            files={"file": ("clutter.jpg", raw, "image/jpeg")},
            data={"analysis_mode": "flexible"},
        )
        assert r_single.status_code == 200
        js = r_single.json()
        assert js["detection_threshold"] == 0.50
        assert js["egg_scan_mode"] == "single"
        assert js["detected_count"] == 1
        assert len(js["secondary_candidates"]) == 1

        r_multi = client.post(
            "/predict",
            files={"file": ("clutter.jpg", raw, "image/jpeg")},
            data={"analysis_mode": "flexible", "egg_scan_mode": "multiple"},
        )
        assert r_multi.status_code == 200
        jm = r_multi.json()
        assert jm["egg_scan_mode"] == "multiple"
        assert jm["detected_count"] == 2
        assert jm["secondary_candidates"] == []
