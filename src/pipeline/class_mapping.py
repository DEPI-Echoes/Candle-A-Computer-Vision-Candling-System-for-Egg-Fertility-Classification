"""Single source of truth for Candle class IDs, provisional mapping, and provenance.

Current checkpoint (`weights/best.pt`, `train_yolov8n_50ep_v3-2`) was trained with
`cls_remap=True` and embeds:
    0 = Infertile, 1 = Fertile

The web serving configuration also uses:
    0 = Infertile, 1 = Fertile

Historical `datasets_clean/data.yaml` (and previous v3 checkpoint `47f008f0...`) listed:
    0 = Fertile, 1 = Infertile

While the active checkpoint and serving configuration are now technically consistent
(0 = Infertile, 1 = Fertile), independent poultry-expert biological confirmation
against representative real-world eggs has not yet been completed, so `MAPPING_VERIFIED`
remains False and biological labels are marked provisional across API, UI, and chat.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

PROVISIONAL_SERVING_CLASS_NAMES: Tuple[str, str] = ("Infertile", "Fertile")
CHECKPOINT_YAML_CLASS_NAMES: Tuple[str, str] = ("Infertile", "Fertile")
DATASET_YAML_CLASS_NAMES: Tuple[str, str] = ("Fertile", "Infertile")

MAPPING_VERIFIED: bool = False
DATASET_INCUBATION_STAGE: str = "unknown"  # Roboflow egg-candling dataset does not record incubation day/stage.

CLASS_MAPPING_WARNING: str = (
    "Class mapping is provisional and awaits independent poultry-expert confirmation: "
    "the active checkpoint and serving configuration both align on 0=Infertile, 1=Fertile "
    "(whereas historical datasets_clean/data.yaml listed 0=Fertile, 1=Infertile)."
)


def resolve_class_mapping(
    raw_class_id: int,
    checkpoint_names: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Return provisional serving label, checkpoint label, and verification metadata for a raw class ID."""
    provisional = (
        PROVISIONAL_SERVING_CLASS_NAMES[raw_class_id]
        if 0 <= raw_class_id < len(PROVISIONAL_SERVING_CLASS_NAMES)
        else f"class_{raw_class_id}"
    )
    if checkpoint_names and raw_class_id in checkpoint_names:
        checkpoint_lbl = str(checkpoint_names[raw_class_id])
    elif 0 <= raw_class_id < len(CHECKPOINT_YAML_CLASS_NAMES):
        checkpoint_lbl = CHECKPOINT_YAML_CLASS_NAMES[raw_class_id]
    else:
        checkpoint_lbl = f"class_{raw_class_id}"
    return {
        "raw_class_id": int(raw_class_id),
        "provisional_label": provisional,
        "checkpoint_label": checkpoint_lbl,
        "mapping_verified": MAPPING_VERIFIED,
        "mapping_warning": CLASS_MAPPING_WARNING,
    }
