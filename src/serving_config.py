"""Settings for the web app (API + model serving).

Kept separate from src/config.py so we do not touch Roqaya's/Mahmoud's file.
Every value can be overridden with an environment variable, which is how we
will configure the hosted version later without changing code.

    CANDLE_MOCK=1          force fake predictions (UI development, no weights needed)
    CANDLE_MODEL_PATH=...  path to the YOLO .pt file (default: weights/best.pt)
    CANDLE_CONF=0.25       minimum confidence for a detection to count
    CANDLE_MIN_DARK_FRAC=0.10  reject bright, non-candling photos (0 = off)
"""
from __future__ import annotations

import os
from pathlib import Path

from src.config import WEIGHTS_DIR

# CLASS ID -> NAME used by the whole web app.  The team verified that the dataset's data.yaml has the names
# in the WRONG order: in the images, class 0 is INFERTILE (bright, clear egg) and class 1 is FERTILE (darker, red,
# opaque embryo). This constant is deliberately independent of src/config.py and data.yaml - change it ONLY here.
CLASS_NAMES = ("Infertile", "Fertile")


def _flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(int(default))).strip().lower() in ("1", "true", "yes")


WEIGHTS_PATH: Path = Path(os.environ.get("CANDLE_MODEL_PATH", WEIGHTS_DIR / "best.pt"))
FORCE_MOCK: bool = _flag("CANDLE_MOCK", False)
CONF_THRESHOLD: float = float(os.environ.get("CANDLE_CONF", "0.25"))
# Candling photos are mostly dark background (in the 4,396-image dataset at least 20% of pixels are dark).
# Photos with less than this fraction of dark pixels are rejected as "not a candling photo". 0 = switch the check off.
MIN_DARK_FRAC: float = float(os.environ.get("CANDLE_MIN_DARK_FRAC", "0.10"))
IMG_SIZE: int = 640            # the dataset images are 640x640 (stretched, not padded)
MAX_UPLOAD_MB: int = 10
