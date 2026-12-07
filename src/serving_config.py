"""Settings for the web app (API + model serving).

Web-app settings. Shared constants (paths, CLASS_NAMES) come from src/config.py.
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

from src.config import CLASS_NAMES as _CONFIG_CLASS_NAMES
from src.config import WEIGHTS_DIR

# CLASS ID -> NAME. The single source of truth is src/config.py. The team verified: id 0 = INFERTILE, id 1 = FERTILE
# (the dataset's data.yaml has them the other way round, which is wrong). If someone changes the order in src/config.py
# (e.g. a bad merge restores the old one), the app must NOT silently flip every Fertile/Infertile label - so we stop loudly.
CLASS_NAMES = tuple(_CONFIG_CLASS_NAMES)
if CLASS_NAMES != ("Infertile", "Fertile"):
    raise RuntimeError(
        f"src/config.py CLASS_NAMES is {CLASS_NAMES}, but the verified mapping is ('Infertile', 'Fertile') "
        "(id 0 = Infertile, id 1 = Fertile). See docs/01_PROJECT_OVERVIEW.md section 6 before changing it.")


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
