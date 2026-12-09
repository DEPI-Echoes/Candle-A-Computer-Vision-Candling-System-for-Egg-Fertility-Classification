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
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.serving_config import CLASS_NAMES, CLASSIFIER_PATH, CONF_THRESHOLD, IMG_SIZE, NMS_IOU_THRESHOLD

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


def annotate(
    image_bgr: np.ndarray,
    det: Detection,
    label_override: Optional[str] = None,
    colour_override: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Draw the box + label on a copy of the image."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    colour = colour_override or COLOURS.get(det.label, (255, 255, 255))
    thick = max(2, round(min(h, w) / 200))
    scale = max(0.5, min(h, w) / 700)
    if det.box_xyxy is not None:
        x1, y1, x2, y2 = det.box_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
    else:  # classifier-only model: no box, so frame the whole image
        x1, y1 = 0, 0
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), colour, thick)
    text = label_override or f"{det.label} {det.confidence * 100:.0f}%"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    top = max(0, y1 - th - base - 6)
    cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + base + 6), colour, -1)
    cv2.putText(out, text, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def annotate_multiple(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    primary_index: int = 0,
    label_overrides: Optional[Sequence[Optional[str]]] = None,
    colour_overrides: Optional[Sequence[Optional[Tuple[int, int, int]]]] = None,
) -> np.ndarray:
    """Draw bounding boxes and labels for one or more detected eggs on a copy of the image."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    for idx, det in enumerate(detections):
        base_col = (
            colour_overrides[idx]
            if colour_overrides and idx < len(colour_overrides) and colour_overrides[idx] is not None
            else COLOURS.get(det.label, (255, 255, 255))
        )
        thick = max(2, round(min(h, w) / 200))
        if idx == primary_index and len(detections) > 1:
            thick = max(thick + 1, 3)
        scale = max(0.5, min(h, w) / 700)
        if det.box_xyxy is not None:
            x1, y1, x2, y2 = det.box_xyxy
            cv2.rectangle(out, (x1, y1), (x2, y2), base_col, thick)
        else:
            x1, y1 = 0, 0
            cv2.rectangle(out, (0, 0), (w - 1, h - 1), base_col, thick)
        text = (
            label_overrides[idx]
            if label_overrides and idx < len(label_overrides) and label_overrides[idx]
            else (
                f"#{idx + 1} {det.label} {det.confidence * 100:.0f}%"
                if len(detections) > 1
                else f"{det.label} {det.confidence * 100:.0f}%"
            )
        )
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        top = max(0, y1 - th - base - 6)
        cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + base + 6), base_col, -1)
        cv2.putText(out, text, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def deduplicate_detections(
    dets: Sequence[Detection],
    iou_threshold: float = 0.50,
) -> Tuple[List[Detection], int]:
    """Suppress overlapping class-agnostic duplicate boxes on the same object."""
    kept: List[Detection] = []
    suppressed = 0
    for d in sorted(dets, key=lambda x: x.confidence, reverse=True):
        if d.box_xyxy is not None and any(
            k.box_xyxy is not None and _box_iou(d.box_xyxy, k.box_xyxy) >= iou_threshold for k in kept
        ):
            suppressed += 1
            continue
        kept.append(d)
    return kept, suppressed


class EggDetector:
    def __init__(self, weights_path: Path, force_mock: bool = False,
                 conf: float = CONF_THRESHOLD, img_size: int = IMG_SIZE,
                 iou: float = NMS_IOU_THRESHOLD):
        self.conf = conf
        self.img_size = img_size
        self.iou = iou
        self.weights_path = Path(weights_path)
        self.weights_sha256: Optional[str] = None
        self.model_version: str = "mock"
        self.embedded_names: dict[int, str] = {}
        self.model = None
        self.classifier = None
        self._lock = threading.Lock()        # one prediction at a time (live thread + snapshot can overlap)
        self.mock = force_mock or not self.weights_path.is_file()
        if not self.mock:
            h = hashlib.sha256()
            with open(self.weights_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            self.weights_sha256 = h.hexdigest()
            self.model_version = f"{self.weights_path.name}@{self.weights_sha256[:12]}"
            from ultralytics import YOLO  # imported here so mock mode works without torch installed
            self.model = YOLO(str(self.weights_path))
            names = getattr(self.model, "names", None)
            if isinstance(names, dict):
                self.embedded_names = {int(k): str(v) for k, v in names.items()}
            elif isinstance(names, (list, tuple)):
                self.embedded_names = {i: str(v) for i, v in enumerate(names)}
            self.model.predict(np.zeros((self.img_size, self.img_size, 3), np.uint8), imgsz=self.img_size, verbose=False)  # warm-up
            if CLASSIFIER_PATH.is_file():
                import torch
                import torch.nn as nn
                from torchvision import models, transforms

                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                ckpt = torch.load(str(CLASSIFIER_PATH), map_location=self._device, weights_only=True)
                self._clf_classes = ckpt["classes"]
                clf = models.efficientnet_b0()
                clf.classifier[1] = nn.Linear(clf.classifier[1].in_features, len(self._clf_classes))
                clf.load_state_dict(ckpt["model"])
                self.classifier = clf.to(self._device).eval()
                self._clf_tf = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])
                self.model_version += f"+{CLASSIFIER_PATH.name}"
                self.embedded_names = dict(enumerate(CLASS_NAMES))
            elif len(self.embedded_names) == 1:
                raise RuntimeError(f"This detector only finds eggs. Put the classifier at {CLASSIFIER_PATH}")

    # ------------------------------------------------------------------ public
    def predict(self, image_bgr: np.ndarray, conf_override: Optional[float] = None) -> Optional[Detection]:
        """Return the single best Detection, or None if no egg was found."""
        dets = self.predict_all(image_bgr, conf_override=conf_override)
        return dets[0] if dets else None

    def predict_all(
        self,
        image_bgr: np.ndarray,
        conf_override: Optional[float] = None,
        iou_override: Optional[float] = None,
    ) -> List[Detection]:
        """Return all valid egg detections sorted by confidence descending after class-agnostic NMS."""
        return (
            self._predict_mock_all(image_bgr, conf_override=conf_override)
            if self.mock
            else self._predict_real_all(image_bgr, conf_override=conf_override, iou_override=iou_override)
        )

    # -------------------------------------------------------------- classifier
    def _classify(self, image_bgr: np.ndarray, det: Detection) -> Detection:
        """Replace the detector's class with the EfficientNet classifier's answer for the cropped egg."""
        import torch

        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = det.box_xyxy
        bw, bh = x2 - x1, y2 - y1
        pad = 0.05
        px1, py1 = max(int(x1 - bw * pad), 0), max(int(y1 - bh * pad), 0)
        px2, py2 = min(int(x2 + bw * pad), w), min(int(y2 + bh * pad), h)
        if px2 <= px1 or py2 <= py1:
            return det

        crop_rgb = cv2.cvtColor(image_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2RGB)
        tensor = self._clf_tf(Image.fromarray(crop_rgb)).unsqueeze(0).to(self._device)

        with self._lock, torch.no_grad():
            probs = torch.softmax(self.classifier(tensor), dim=1)[0].cpu()

        idx = int(probs.argmax().item())
        pred_label = self._clf_classes[idx].capitalize()
        class_id = CLASS_NAMES.index(pred_label)
        return Detection(CLASS_NAMES[class_id], class_id, float(probs[idx].item()), det.box_xyxy)

    # -------------------------------------------------------------------- real
    def _predict_real_all(
        self,
        image_bgr: np.ndarray,
        conf_override: Optional[float] = None,
        iou_override: Optional[float] = None,
    ) -> List[Detection]:
        h, w = image_bgr.shape[:2]
        eff_conf = self.conf if conf_override is None else float(conf_override)
        eff_iou = self.iou if iou_override is None else float(iou_override)
        # Training images were STRETCHED to 640x640 (no padding), so we run the full frame consistently.
        resized = cv2.resize(image_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        with self._lock:
            res = self.model.predict(
                resized,
                imgsz=self.img_size,
                conf=eff_conf,
                iou=eff_iou,
                agnostic_nms=True,
                verbose=False,
            )[0]

        if res.boxes is not None and len(res.boxes) > 0:          # detection model
            sx, sy = w / self.img_size, h / self.img_size           # map back to original size
            order = res.boxes.conf.argsort(descending=True)
            raw_out: List[Detection] = []
            for idx_tensor in order:
                i = int(idx_tensor)
                cls_id = int(res.boxes.cls[i])
                x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
                box = (
                    max(0, min(w, int(x1 * sx))),
                    max(0, min(h, int(y1 * sy))),
                    max(0, min(w, int(x2 * sx))),
                    max(0, min(h, int(y2 * sy))),
                )
                label = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                raw_out.append(Detection(label, cls_id, float(res.boxes.conf[i]), box))
            deduped, _ = deduplicate_detections(raw_out, iou_threshold=max(0.50, eff_iou))
            if self.classifier is not None:
                deduped = [self._classify(image_bgr, d) for d in deduped]
            return deduped

        if getattr(res, "probs", None) is not None:                # classification model
            cls_id = int(res.probs.top1)
            conf_val = float(res.probs.top1conf)
            if conf_val >= eff_conf:
                label = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                return [Detection(label, cls_id, conf_val, None)]
        return []

    # -------------------------------------------------------------------- mock
    def _predict_mock_all(self, image_bgr: np.ndarray, conf_override: Optional[float] = None) -> List[Detection]:
        """Fake but stable: blank dark or flat solid frames return no detection."""
        if image_bgr.mean() < 8 or image_bgr.std() < 5:
            return []
        eff_conf = self.conf if conf_override is None else float(conf_override)
        h, w = image_bgr.shape[:2]
        seed = int(hashlib.md5(image_bgr[::16, ::16].tobytes()).hexdigest(), 16)
        cls_id = seed % 2
        conf = 0.65 + (seed % 3000) / 10000  # 0.65 .. 0.9499
        if conf < eff_conf:
            return []
        box = (int(w * 0.15), int(h * 0.10), int(w * 0.85), int(h * 0.90))
        return [Detection(CLASS_NAMES[cls_id], cls_id, conf, box)]
