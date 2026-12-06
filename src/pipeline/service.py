"""One shared function that turns image BYTES into the prediction dict.
Used by BOTH the FastAPI route (/predict) and the Streamlit 'embedded' mode, so they can never disagree."""
from __future__ import annotations

import base64
import time

from src.pipeline.inference import EggDetector, annotate, decode_image, encode_jpeg
import cv2

from src.serving_config import MAX_UPLOAD_MB, MIN_DARK_FRAC


def dark_fraction(image_bgr) -> float:
    """Share of dark pixels (0..1). Candling photos are mostly dark background."""
    gray = cv2.cvtColor(image_bgr[::4, ::4], cv2.COLOR_BGR2GRAY)
    return float((gray < 40).mean())


def looks_like_candling(image_bgr) -> bool:
    """False for bright room / face / white page photos. Switched off when CANDLE_MIN_DARK_FRAC=0."""
    return MIN_DARK_FRAC <= 0 or dark_fraction(image_bgr) >= MIN_DARK_FRAC


class InputError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def run_prediction(detector: EggDetector, data: bytes) -> dict:
    if not data:
        raise InputError("Empty file.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise InputError(f"Image is larger than {MAX_UPLOAD_MB} MB.", 413)
    try:
        image = decode_image(data)
    except ValueError as exc:
        raise InputError(str(exc))

    h, w = image.shape[:2]
    # The model was only ever trained on images that contain an egg, so it cannot say "no egg" by itself.
    # A candling photo is mostly dark background; a normal room / face / white page is not.
    if not looks_like_candling(image):
        return dict(detected=False, prediction=None, confidence=None, box_xyxy=None,
                    image_width=w, image_height=h, inference_ms=0.0, mock=detector.mock,
                    message="This does not look like a candled egg (no dark background). Candle in a dark room "
                            "with a bright light behind the egg, and keep the egg in the frame.",
                    annotated_image_b64=base64.b64encode(encode_jpeg(image)).decode())
    t0 = time.perf_counter()
    result = detector.predict(image)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    base = dict(image_width=w, image_height=h, inference_ms=ms, mock=detector.mock)

    if result is None:
        return dict(detected=False, prediction=None, confidence=None, box_xyxy=None,
                    message="No egg detected. Use a dark room, a bright light under the egg, and fill the frame.",
                    annotated_image_b64=base64.b64encode(encode_jpeg(image)).decode(), **base)
    out = annotate(image, result)
    return dict(detected=True, prediction=result.label, confidence=round(result.confidence, 4),
                box_xyxy=list(result.box_xyxy) if result.box_xyxy else None,
                message=f"{result.label} ({result.confidence * 100:.0f}% confidence)",
                annotated_image_b64=base64.b64encode(encode_jpeg(out)).decode(), **base)
