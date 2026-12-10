"""Single source of truth for Candle class IDs, two-stage classifier mapping, and provenance.

Two-Stage Pipeline (Active):
- Stage 1 (Detector): `weights/best.pt` (`train_yolov8n_50ep_v3-2`) locates the egg bounding box.
  Its embedded YOLO class names are `{0: 'Infertile', 1: 'Fertile'}`, which are NOT used as
  the final fertility prediction.
- Stage 2 (Classifier): `effnet_best.pt` (EfficientNet-B0) classifies the cropped egg ROI.
  Verified checkpoint metadata `ckpt['classes'] == ['fertile', 'infertile']`:
      0 = Fertile, 1 = Infertile

Note on Biological Verification:
While the EfficientNet-B0 checkpoint's technical class order (`0=Fertile, 1=Infertile`) is
verified directly from `effnet_best.pt` and matches `src/data/classifier_cropping.py` +
`torchvision.datasets.ImageFolder` alphabetical ordering, independent poultry-expert
biological confirmation against representative real-world eggs has not yet been completed,
so `MAPPING_VERIFIED` remains False.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

# Active Stage-2 EfficientNet-B0 classifier class order (from effnet_best.pt ckpt['classes'])
CLASSIFIER_CLASS_NAMES: Tuple[str, str] = ("Fertile", "Infertile")

# Legacy Stage-1 YOLO detector constants (kept for backward compatibility & historical audit)
PROVISIONAL_SERVING_CLASS_NAMES: Tuple[str, str] = ("Infertile", "Fertile")
CHECKPOINT_YAML_CLASS_NAMES: Tuple[str, str] = ("Infertile", "Fertile")
DATASET_YAML_CLASS_NAMES: Tuple[str, str] = ("Fertile", "Infertile")

MAPPING_VERIFIED: bool = False
DATASET_INCUBATION_STAGE: str = "unknown"

CLASSIFIER_MAPPING_WARNING: str = (
    "EfficientNet-B0 classifier class order (0=Fertile, 1=Infertile) is technically verified "
    "from effnet_best.pt metadata, but independent poultry-expert biological confirmation "
    "against representative real-world eggs remains pending."
)

CLASS_MAPPING_WARNING: str = (
    "Legacy YOLO detector mapping (0=Infertile, 1=Fertile) is provisional and awaits "
    "independent poultry-expert confirmation."
)


def resolve_classifier_mapping(
    class_id: Optional[int],
    classifier_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Return technical label, checkpoint label, and biological verification metadata for Stage-2 classifier."""
    if class_id is None:
        return {
            "raw_class_id": None,
            "provisional_label": None,
            "checkpoint_label": None,
            "mapping_verified": MAPPING_VERIFIED,
            "mapping_warning": CLASSIFIER_MAPPING_WARNING,
        }
    idx = int(class_id)
    names = tuple(str(c).capitalize() for c in classifier_classes) if classifier_classes else CLASSIFIER_CLASS_NAMES
    label = names[idx] if 0 <= idx < len(names) else f"class_{idx}"
    return {
        "raw_class_id": idx,
        "provisional_label": label,
        "checkpoint_label": label,
        "mapping_verified": MAPPING_VERIFIED,
        "mapping_warning": CLASSIFIER_MAPPING_WARNING,
    }


def resolve_class_mapping(
    raw_class_id: int,
    checkpoint_names: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Legacy Stage-1 YOLO class mapping helper (kept for backward compatibility)."""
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
