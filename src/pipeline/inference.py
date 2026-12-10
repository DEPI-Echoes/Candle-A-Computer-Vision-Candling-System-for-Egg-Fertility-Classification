"""Two-stage inference pipeline: Stage-1 YOLO egg detector + Stage-2 EfficientNet-B0 fertility classifier.

Two modes, chosen automatically:
  * REAL mode : loads Stage-1 YOLO weights (weights/best.pt) and Stage-2 EfficientNet-B0
                weights (effnet_best.pt).
  * MOCK mode : no weights available (or CANDLE_MOCK=1) -> returns deterministic fake
                two-stage predictions for UI/API development without weights.

All images inside this module are BGR numpy arrays (OpenCV / Ultralytics style).
"""
from __future__ import annotations

import hashlib
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.serving_config import CLASSIFIER_PATH, CONF_THRESHOLD, IMG_SIZE, NMS_IOU_THRESHOLD

# BGR colours for drawing
COLOURS = {"Fertile": (80, 175, 76), "Infertile": (0, 140, 255)}


@dataclass
class Detection:
    label: Optional[str]                          # "Fertile" / "Infertile" from classifier, or None
    class_id: Optional[int]                       # classifier class index (0=Fertile, 1=Infertile), or None
    confidence: Optional[float]                   # classification_confidence (never averaged with detector)
    box_xyxy: Optional[Tuple[int, int, int, int]] # pixels in ORIGINAL image
    detection_confidence: Optional[float] = None  # Stage-1 YOLO box confidence
    classification_confidence: Optional[float] = None  # Stage-2 EfficientNet-B0 softmax confidence
    classifier_class_id: Optional[int] = None
    classifier_probabilities: Optional[Dict[str, float]] = None
    classification_status: str = "classified"     # "classified" | "unavailable" | "mock" | "skipped_secondary"
    classification_error: Optional[str] = None
    detector_class_id: Optional[int] = None       # internal Stage-1 diagnostic only
    detector_ms: Optional[float] = None
    classifier_ms: Optional[float] = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_image(data: bytes) -> np.ndarray:
    """Bytes of a jpg/png -> BGR array. Applies EXIF orientation. Raises ValueError if unreadable."""
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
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
    colour = colour_override or COLOURS.get(det.label or "", (45, 191, 240))
    thick = max(2, round(min(h, w) / 200))
    scale = max(0.5, min(h, w) / 700)
    if det.box_xyxy is not None:
        x1, y1, x2, y2 = det.box_xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
    else:
        x1, y1 = 0, 0
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), colour, thick)

    if label_override:
        text = label_override
    elif det.label is not None and det.confidence is not None:
        text = f"{det.label} {det.confidence * 100:.0f}%"
    elif det.detection_confidence is not None:
        text = f"Egg {det.detection_confidence * 100:.0f}% (unclassified)"
    else:
        text = "Egg detected"

    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    top = max(0, y1 - th - base - 6)
    cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + base + 6), colour, -1)
    cv2.putText(
        out,
        text,
        (x1 + 4, top + th + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thick,
        cv2.LINE_AA,
    )
    return out


def annotate_multiple(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    primary_index: int = 0,
    label_overrides: Optional[Sequence[Optional[str]]] = None,
    colour_overrides: Optional[Sequence[Optional[Tuple[int, int, int]]]] = None,
) -> np.ndarray:
    """Draw bounding boxes and labels on a copy of the image."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    for idx, det in enumerate(detections):
        base_col = (
            colour_overrides[idx]
            if colour_overrides and idx < len(colour_overrides) and colour_overrides[idx] is not None
            else COLOURS.get(det.label or "", (45, 191, 240))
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
        if label_overrides and idx < len(label_overrides) and label_overrides[idx]:
            text = str(label_overrides[idx])
        elif det.label is not None and det.confidence is not None:
            text = f"{det.label} {det.confidence * 100:.0f}%"
        elif det.detection_confidence is not None:
            text = f"Egg {det.detection_confidence * 100:.0f}% (unclassified)"
        else:
            text = "Egg detected"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        top = max(0, y1 - th - base - 6)
        cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + base + 6), base_col, -1)
        cv2.putText(
            out,
            text,
            (x1 + 4, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thick,
            cv2.LINE_AA,
        )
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


def _det_rank_score(d: Detection) -> float:
    if d.detection_confidence is not None:
        return float(d.detection_confidence)
    return float(d.confidence or 0.0)


def deduplicate_detections(
    dets: Sequence[Detection],
    iou_threshold: float = 0.50,
) -> Tuple[List[Detection], int]:
    """Suppress overlapping class-agnostic duplicate boxes on the same object."""
    kept: List[Detection] = []
    suppressed = 0
    for d in sorted(dets, key=_det_rank_score, reverse=True):
        if d.box_xyxy is not None and any(
            k.box_xyxy is not None and _box_iou(d.box_xyxy, k.box_xyxy) >= iou_threshold for k in kept
        ):
            suppressed += 1
            continue
        kept.append(d)
    return kept, suppressed


class EggDetector:
    def __init__(
        self,
        weights_path: Path,
        force_mock: bool = False,
        conf: float = CONF_THRESHOLD,
        img_size: int = IMG_SIZE,
        iou: float = NMS_IOU_THRESHOLD,
        classifier_path: Optional[Path] = None,
    ):
        self.conf = conf
        self.img_size = img_size
        self.iou = iou
        self.weights_path = Path(weights_path)
        self.classifier_path = Path(classifier_path) if classifier_path is not None else CLASSIFIER_PATH

        self.weights_sha256: Optional[str] = None
        self.detector_sha256: Optional[str] = None
        self.detector_version: str = "mock"
        self.detector_loaded: bool = False
        self.detector_embedded_names: dict[int, str] = {}

        self.classifier_sha256: Optional[str] = None
        self.classifier_version: Optional[str] = None
        self.classifier_loaded: bool = False
        self.classifier_architecture: str = "EfficientNet-B0"
        self.classifier_error: Optional[str] = None
        self._clf_classes: List[str] = []

        self.model_version: str = "mock"
        self.embedded_names: dict[int, str] = {}
        self.model = None
        self.classifier = None
        self._clf_tf = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self.mock = force_mock or not self.weights_path.is_file()

        if not self.mock:
            sha = _sha256_file(self.weights_path)
            self.weights_sha256 = sha
            self.detector_sha256 = sha
            self.detector_version = f"{self.weights_path.name}@{sha[:12]}"
            self.model_version = self.detector_version

            from ultralytics import YOLO

            self.model = YOLO(str(self.weights_path))
            names = getattr(self.model, "names", None)
            if isinstance(names, dict):
                self.detector_embedded_names = {int(k): str(v) for k, v in names.items()}
            elif isinstance(names, (list, tuple)):
                self.detector_embedded_names = {i: str(v) for i, v in enumerate(names)}
            self.embedded_names = dict(self.detector_embedded_names)
            self.model.predict(
                np.zeros((self.img_size, self.img_size, 3), np.uint8),
                imgsz=self.img_size,
                verbose=False,
            )
            self.detector_loaded = True

            self._load_classifier()

    def _load_classifier(self) -> None:
        if not self.classifier_path.is_file():
            self.classifier = None
            self.classifier_loaded = False
            self.classifier_error = f"Classifier checkpoint not found at {self.classifier_path}"
            return

        try:
            import torch
            import torch.nn as nn
            from torchvision import models, transforms

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            clf_sha = _sha256_file(self.classifier_path)
            ckpt = torch.load(str(self.classifier_path), map_location=self._device, weights_only=True)
            classes = ckpt.get("classes")
            if not isinstance(classes, (list, tuple)) or len(classes) < 2:
                raise ValueError(f"Invalid classifier classes metadata in {self.classifier_path}: {classes!r}")

            self._clf_classes = [str(c) for c in classes]
            clf = models.efficientnet_b0()
            clf.classifier[1] = nn.Linear(clf.classifier[1].in_features, len(self._clf_classes))
            clf.load_state_dict(ckpt["model"])
            self.classifier = clf.to(self._device).eval()
            self._clf_tf = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            with torch.no_grad():
                _ = self.classifier(torch.zeros((1, 3, 224, 224), device=self._device))

            self.classifier_sha256 = clf_sha
            self.classifier_version = f"{self.classifier_path.name}@{clf_sha[:12]}"
            self.classifier_loaded = True
            self.classifier_error = None
            self.model_version = f"{self.detector_version}+{self.classifier_version}"
            self.embedded_names = {i: c.capitalize() for i, c in enumerate(self._clf_classes)}
        except Exception as exc:
            self.classifier = None
            self.classifier_loaded = False
            self.classifier_error = f"{type(exc).__name__}: {exc}"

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
        classify_all: bool = False,
    ) -> List[Detection]:
        """Return deduplicated egg detections sorted by detection confidence descending."""
        return (
            self._predict_mock_all(image_bgr, conf_override=conf_override)
            if self.mock
            else self._predict_real_all(
                image_bgr,
                conf_override=conf_override,
                iou_override=iou_override,
                classify_all=classify_all,
            )
        )

    # -------------------------------------------------------------- classifier
    def _classify(self, image_bgr: np.ndarray, det: Detection) -> Detection:
        """Classify the cropped egg ROI with EfficientNet-B0. Never falls back to YOLO labels."""
        if self.classifier is None or self._clf_tf is None:
            return Detection(
                label=None,
                class_id=None,
                confidence=None,
                box_xyxy=det.box_xyxy,
                detection_confidence=det.detection_confidence,
                classification_confidence=None,
                classifier_class_id=None,
                classifier_probabilities=None,
                classification_status="unavailable",
                classification_error=self.classifier_error or "Classifier not loaded",
                detector_class_id=det.detector_class_id,
                detector_ms=det.detector_ms,
                classifier_ms=0.0,
            )

        if det.box_xyxy is None:
            return Detection(
                label=None,
                class_id=None,
                confidence=None,
                box_xyxy=None,
                detection_confidence=det.detection_confidence,
                classification_confidence=None,
                classifier_class_id=None,
                classifier_probabilities=None,
                classification_status="unavailable",
                classification_error="Missing bounding box for ROI extraction",
                detector_class_id=det.detector_class_id,
                detector_ms=det.detector_ms,
                classifier_ms=0.0,
            )

        t_clf = time.perf_counter()
        try:
            import torch

            h, w = image_bgr.shape[:2]
            x1, y1, x2, y2 = det.box_xyxy
            bw, bh = x2 - x1, y2 - y1
            pad = 0.05
            px1, py1 = max(int(x1 - bw * pad), 0), max(int(y1 - bh * pad), 0)
            px2, py2 = min(int(x2 + bw * pad), w), min(int(y2 + bh * pad), h)
            if px2 <= px1 or py2 <= py1:
                raise ValueError("Empty ROI crop after bounding-box clamping")

            crop_rgb = cv2.cvtColor(image_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2RGB)
            tensor = self._clf_tf(Image.fromarray(crop_rgb)).unsqueeze(0).to(self._device)

            with self._lock, torch.no_grad():
                probs = torch.softmax(self.classifier(tensor), dim=1)[0].cpu()

            clf_ms = round((time.perf_counter() - t_clf) * 1000, 2)
            idx = int(probs.argmax().item())
            pred_label = self._clf_classes[idx].capitalize()
            prob_map = {
                c.capitalize(): round(float(probs[i].item()), 4)
                for i, c in enumerate(self._clf_classes)
            }
            clf_conf = float(probs[idx].item())
            return Detection(
                label=pred_label,
                class_id=idx,
                confidence=clf_conf,
                box_xyxy=det.box_xyxy,
                detection_confidence=det.detection_confidence,
                classification_confidence=clf_conf,
                classifier_class_id=idx,
                classifier_probabilities=prob_map,
                classification_status="classified",
                classification_error=None,
                detector_class_id=det.detector_class_id,
                detector_ms=det.detector_ms,
                classifier_ms=clf_ms,
            )
        except Exception as exc:
            clf_ms = round((time.perf_counter() - t_clf) * 1000, 2)
            return Detection(
                label=None,
                class_id=None,
                confidence=None,
                box_xyxy=det.box_xyxy,
                detection_confidence=det.detection_confidence,
                classification_confidence=None,
                classifier_class_id=None,
                classifier_probabilities=None,
                classification_status="unavailable",
                classification_error=f"{type(exc).__name__}: {exc}",
                detector_class_id=det.detector_class_id,
                detector_ms=det.detector_ms,
                classifier_ms=clf_ms,
            )

    # -------------------------------------------------------------------- real
    def _predict_real_all(
        self,
        image_bgr: np.ndarray,
        conf_override: Optional[float] = None,
        iou_override: Optional[float] = None,
        classify_all: bool = False,
    ) -> List[Detection]:
        h, w = image_bgr.shape[:2]
        eff_conf = self.conf if conf_override is None else float(conf_override)
        eff_iou = self.iou if iou_override is None else float(iou_override)
        # Stage-1 YOLO detector was trained on 640x640 stretched frames.
        resized = cv2.resize(image_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        t_det = time.perf_counter()
        with self._lock:
            res = self.model.predict(
                resized,
                imgsz=self.img_size,
                conf=eff_conf,
                iou=eff_iou,
                agnostic_nms=True,
                verbose=False,
            )[0]
        det_ms = round((time.perf_counter() - t_det) * 1000, 2)

        if res.boxes is None or len(res.boxes) == 0:
            return []

        sx, sy = w / self.img_size, h / self.img_size
        order = res.boxes.conf.argsort(descending=True)
        raw_out: List[Detection] = []
        for idx_tensor in order:
            i = int(idx_tensor)
            det_cls_id = int(res.boxes.cls[i])
            det_conf = float(res.boxes.conf[i])
            x1, y1, x2, y2 = res.boxes.xyxy[i].tolist()
            box = (
                max(0, min(w, int(x1 * sx))),
                max(0, min(h, int(y1 * sy))),
                max(0, min(w, int(x2 * sx))),
                max(0, min(h, int(y2 * sy))),
            )
            raw_out.append(
                Detection(
                    label=None,
                    class_id=None,
                    confidence=None,
                    box_xyxy=box,
                    detection_confidence=det_conf,
                    classification_confidence=None,
                    classifier_class_id=None,
                    classifier_probabilities=None,
                    classification_status="pending",
                    detector_class_id=det_cls_id,
                    detector_ms=det_ms,
                )
            )

        deduped, _ = deduplicate_detections(raw_out, iou_threshold=max(0.50, eff_iou))
        out: List[Detection] = []
        for idx, d in enumerate(deduped):
            if idx == 0 or classify_all:
                out.append(self._classify(image_bgr, d))
            else:
                out.append(
                    Detection(
                        label=None,
                        class_id=None,
                        confidence=None,
                        box_xyxy=d.box_xyxy,
                        detection_confidence=d.detection_confidence,
                        classification_confidence=None,
                        classifier_class_id=None,
                        classifier_probabilities=None,
                        classification_status="skipped_secondary",
                        detector_class_id=d.detector_class_id,
                        detector_ms=d.detector_ms,
                    )
                )
        return out

    # -------------------------------------------------------------------- mock
    def _predict_mock_all(self, image_bgr: np.ndarray, conf_override: Optional[float] = None) -> List[Detection]:
        """Deterministic two-stage mock: blank dark or flat solid frames return no detection."""
        if image_bgr.mean() < 8 or image_bgr.std() < 5:
            return []
        eff_conf = self.conf if conf_override is None else float(conf_override)
        h, w = image_bgr.shape[:2]
        seed = int(hashlib.md5(image_bgr[::16, ::16].tobytes()).hexdigest(), 16)
        det_conf = 0.78 + ((seed >> 4) % 2000) / 10000.0  # 0.78 .. 0.9799
        if det_conf < eff_conf:
            return []
        cls_id = seed % 2  # 0=Fertile, 1=Infertile (matching effnet_best.pt order)
        clf_conf = 0.65 + (seed % 3000) / 10000.0        # 0.65 .. 0.9499
        label = "Fertile" if cls_id == 0 else "Infertile"
        other_label = "Infertile" if cls_id == 0 else "Fertile"
        probs = {label: round(clf_conf, 4), other_label: round(1.0 - clf_conf, 4)}
        box = (int(w * 0.15), int(h * 0.10), int(w * 0.85), int(h * 0.90))
        return [
            Detection(
                label=label,
                class_id=cls_id,
                confidence=clf_conf,
                box_xyxy=box,
                detection_confidence=det_conf,
                classification_confidence=clf_conf,
                classifier_class_id=cls_id,
                classifier_probabilities=probs,
                classification_status="mock",
                detector_class_id=0,
                detector_ms=1.2,
                classifier_ms=0.8,
            )
        ]
