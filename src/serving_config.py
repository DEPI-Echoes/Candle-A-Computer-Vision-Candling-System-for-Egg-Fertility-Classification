"""Settings for the web app (API + model serving).

Every value can be overridden with an environment variable:
    CANDLE_MOCK=1                  force fake predictions (UI development, no weights needed)
    CANDLE_MODEL_PATH=...          path to the Stage-1 YOLO detector .pt file (default: weights/best.pt)
    CANDLE_CLASSIFIER_PATH=...     path to the Stage-2 EfficientNet-B0 classifier .pt file (default: effnet_best.pt)
    CANDLE_ANALYSIS_MODE=flexible  default analysis mode: flexible | scientific | debug
    CANDLE_FLEXIBLE_CONF=0.50      default detection confidence threshold in flexible/debug mode
    CANDLE_DEBUG_CANDIDATE_CONF=0.15  candidate threshold logged in debug_telemetry only
    CANDLE_CONF=0.25               default detection confidence threshold in scientific mode
    CANDLE_NMS_IOU=0.45            class-agnostic NMS IoU threshold for duplicate suppression
    CANDLE_MODERATE_CONF=0.50      moderate-confidence band threshold
    CANDLE_HIGH_CONF=0.80          high-confidence band threshold
    CANDLE_ACCEPT_CONF=0.80        minimum fertility classification confidence required for scientific acceptance
    CANDLE_MIN_DARK_FRAC=0.10      dark-background check used in Scientific Mode (0 = off)
"""
from __future__ import annotations

import os
from pathlib import Path

from src.config import CLASS_NAMES as _CONFIG_CLASS_NAMES
from src.config import PROJECT_ROOT, WEIGHTS_DIR
from src.pipeline.class_mapping import PROVISIONAL_SERVING_CLASS_NAMES

CLASS_NAMES = PROVISIONAL_SERVING_CLASS_NAMES


def _flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(int(default))).strip().lower() in ("1", "true", "yes")


def _resolve_repo_path(env_name: str, default: Path) -> Path:
    raw = os.environ.get(env_name)
    if not raw or not raw.strip():
        return default
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def _default_classifier_path() -> Path:
    primary = PROJECT_ROOT / "effnet_best.pt"
    legacy = WEIGHTS_DIR / "classifier.pt"
    if primary.is_file() or not legacy.is_file():
        return primary
    return legacy


WEIGHTS_PATH: Path = _resolve_repo_path("CANDLE_MODEL_PATH", WEIGHTS_DIR / "best.pt")
CLASSIFIER_PATH: Path = _resolve_repo_path("CANDLE_CLASSIFIER_PATH", _default_classifier_path())
FORCE_MOCK: bool = _flag("CANDLE_MOCK", False)
DEFAULT_ANALYSIS_MODE: str = os.environ.get("CANDLE_ANALYSIS_MODE", "flexible").strip().lower()
DEFAULT_EGG_SCAN_MODE: str = "single"
FLEXIBLE_CONF_THRESHOLD: float = float(os.environ.get("CANDLE_FLEXIBLE_CONF", "0.50"))
DEBUG_CANDIDATE_CONF_THRESHOLD: float = float(os.environ.get("CANDLE_DEBUG_CANDIDATE_CONF", "0.15"))
CONF_THRESHOLD: float = float(os.environ.get("CANDLE_CONF", "0.25"))
NMS_IOU_THRESHOLD: float = float(os.environ.get("CANDLE_NMS_IOU", "0.45"))
MODERATE_CONF_THRESHOLD: float = float(os.environ.get("CANDLE_MODERATE_CONF", "0.50"))
HIGH_CONF_THRESHOLD: float = float(os.environ.get("CANDLE_HIGH_CONF", "0.80"))
ACCEPTANCE_CONF_THRESHOLD: float = float(os.environ.get("CANDLE_ACCEPT_CONF", "0.80"))
MIN_DARK_FRAC: float = float(os.environ.get("CANDLE_MIN_DARK_FRAC", "0.10"))
IMG_SIZE: int = 640
MAX_UPLOAD_MB: int = 10
