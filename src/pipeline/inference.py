"""Image in -> annotated image + fertility prediction + confidence out.

Two modes, chosen automatically:
  * REAL mode : loads Roqaya's YOLO weights (a .pt file) and runs them.
  * MOCK mode : no weights available (or CANDLE_MOCK=1) -> returns a fake but
                stable prediction so the website can be built and tested today.

All images inside this file are BGR numpy arrays (OpenCV / Ultralytics style).
"""
from __future__ import annotations

import hashlib
import io
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.serving_config import CLASS_NAMES, CONF_THRESHOLD, IMG_SIZE

# BGR colours for drawing
COLOURS = {"Fertile": (80, 175, 76), "Infertile": (0, 140, 255)}


@dataclass
class Detection:
    label: str                                  # "Fertile" / "Infertile"
    class_id: int
    confidence: float                           # 0..1
    box_xyxy: Optional[Tuple[int, int, int, int]]  # pixels in the ORIGINAL image; None for pure classifiers


def decode_image(data: bytes) -> np.ndarray:
    """Bytes of a jpg/png -> BGR array. Applies the phone's EXIF rotation. Raises ValueError if not an image."""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:  # PIL raises many different errors
        raise ValueError("The file is not a readable image (use .jpg or .png).") from exc
    return np.asarray(img)[:, :, ::-1].copy()


def encode_jpeg(image_bgr: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode image.")
    return buf.tobytes()


def annotate(image_bgr: np.ndarray, det: Detection) -> np.ndarray:
    """Draw the box + 'Label 93%' on a copy of the image."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    colour = COLOURS.get(det.label, (255, 255, 255))
    thick = max(2, round(min(h, w) / 200))
    scale = max(0.5, min(h, w) / 700)
    if det.box_xyxy is not None:
        x1, y1, x2, y2 = det.box_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
    else:  # classifier-only model: no box, so frame the whole image
        x1, y1 = 0, 0
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), colour, thick)
    text = f"{det.label} {det.confidence * 100:.0f}%"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    top = max(0, y1 - th - base - 6)
    cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + base + 6), colour, -1)
    cv2.putText(out, text, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


class EggDetector:
    def __init__(self, weights_path: Path, force_mock: bool = False,
                 conf: float = CONF_THRESHOLD, img_size: int = IMG_SIZE):
        self.conf = conf
        self.img_size = img_size
        self.model = None
        self._lock = threading.Lock()        # one prediction at a time (live thread + snapshot can overlap)
        self.mock = force_mock or not Path(weights_path).is_file()
        if not self.mock:
            from ultralytics import YOLO  # imported here so mock mode works without torch installed
            self.model = YOLO(str(weights_path))
            self.model.predict(np.zeros((self.img_size, self.img_size, 3), np.uint8), imgsz=self.img_size, verbose=False)  # warm-up

    # ------------------------------------------------------------------ public
    def predict(self, image_bgr: np.ndarray) -> Optional[Detection]:
        """Return the single best Detection, or None if no egg was found."""
        return self._predict_mock(image_bgr) if self.mock else self._predict_real(image_bgr)

    # -------------------------------------------------------------------- real
    def _predict_real(self, image_bgr: np.ndarray) -> Optional[Detection]:
        h, w = image_bgr.shape[:2]
        # Training images were STRETCHED to 640x640 (no padding), so we do the same here.
        resized = cv2.resize(image_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        with self._lock:
            res = self.model.predict(resized, imgsz=self.img_size, conf=self.conf, verbose=False)[0]

        if res.boxes is not None and len(res.boxes) > 0:          # detection model
            i = int(res.boxes.conf.argmax())                        # dataset has exactly 1 egg per image
            cls_id = int(res.boxes.cls[i])
            x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
            sx, sy = w / self.img_size, h / self.img_size           # map back to original size
            box = (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))
            return Detection(CLASS_NAMES[cls_id], cls_id, float(res.boxes.conf[i]), box)

        if getattr(res, "probs", None) is not None:                # classification model
            cls_id = int(res.probs.top1)
            return Detection(CLASS_NAMES[cls_id], cls_id, float(res.probs.top1conf), None)
        return None

    # -------------------------------------------------------------------- mock
    def _predict_mock(self, image_bgr: np.ndarray) -> Optional[Detection]:
        """Fake but stable: same image -> same answer. Very dark image -> 'no egg' (to test that path)."""
        if image_bgr.mean() < 8:
            return None
        h, w = image_bgr.shape[:2]
        seed = int(hashlib.md5(image_bgr[::16, ::16].tobytes()).hexdigest(), 16)
        cls_id = seed % 2
        conf = 0.80 + (seed % 1500) / 10000
        box = (int(w * 0.15), int(h * 0.10), int(w * 0.85), int(h * 0.90))
        return Detection(CLASS_NAMES[cls_id], cls_id, conf, box)
