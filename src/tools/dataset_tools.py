"""Deterministic dataset profile builder and read-only query tools.

Calculates verified statistics directly from `data/datasets_clean.zip`, compares
against documented original dataset figures in `docs/01_PROJECT_OVERVIEW.md`,
and caches the resulting profile at `data/dataset_profile.json`.
"""
from __future__ import annotations

import collections
import json
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.config import CLASS_NAMES as CONFIG_CLASS_NAMES, PROJECT_ROOT
from src.serving_config import CLASS_NAMES as SERVING_CLASS_NAMES

DEFAULT_ZIP_PATH = PROJECT_ROOT / "data" / "datasets_clean.zip"
DEFAULT_PROFILE_PATH = PROJECT_ROOT / "data" / "dataset_profile.json"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_CACHE_LOCK = threading.Lock()
_CACHED_PROFILE: Optional[Dict[str, Any]] = None


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal parser for YOLO data.yaml without requiring PyYAML."""
    info: Dict[str, Any] = {}
    names: list[str] = []
    in_names = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if in_names and line.startswith("- "):
            names.append(line[2:].strip().strip("'\""))
            continue
        in_names = False
        if ":" in line:
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            if k == "names":
                if v.startswith("[") and v.endswith("]"):
                    names = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
                elif not v:
                    in_names = True
                else:
                    names = [v]
            elif k == "nc":
                try:
                    info["nc"] = int(v)
                except ValueError:
                    info["nc"] = v
            else:
                info[k] = v
    if names:
        info["names"] = names
    return info


def build_dataset_profile(
    zip_path: Path = DEFAULT_ZIP_PATH,
    out_path: Path = DEFAULT_PROFILE_PATH,
    write_file: bool = True,
) -> Dict[str, Any]:
    """Inspect `data/datasets_clean.zip` and generate the verified dataset profile."""
    zip_path = Path(zip_path)
    cleaned_section: Dict[str, Any] = {
        "available": zip_path.is_file(),
        "archive_path": str(zip_path.relative_to(PROJECT_ROOT)) if zip_path.is_relative_to(PROJECT_ROOT) else str(zip_path),
        "status": "missing",
    }

    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            data_yaml_raw = zf.read("datasets_clean/data.yaml").decode("utf-8", errors="replace") if "datasets_clean/data.yaml" in names else ""
            data_yaml = _parse_simple_yaml(data_yaml_raw)
            report_json = json.loads(zf.read("datasets_clean/report.json").decode("utf-8")) if "datasets_clean/report.json" in names else {}

            yaml_names = data_yaml.get("names") or report_json.get("classes") or list(CONFIG_CLASS_NAMES)
            splits_out: Dict[str, Any] = {}
            total_images = 0
            total_labels = 0
            total_instances = 0
            total_empty = 0
            total_multi_box = 0
            total_cls_instances = collections.Counter()
            total_cls_images = collections.Counter()

            for split_key, split_label in (("train", "train"), ("val", "valid"), ("test", "test")):
                img_prefix = f"datasets_clean/{split_key}/images/"
                lbl_prefix = f"datasets_clean/{split_key}/labels/"
                img_files = [n for n in names if n.startswith(img_prefix) and not n.endswith("/") and Path(n).suffix.lower() in IMAGE_EXTS]
                lbl_files = [n for n in names if n.startswith(lbl_prefix) and n.endswith(".txt")]

                img_stems = {Path(n).stem for n in img_files}
                lbl_stems = {Path(n).stem for n in lbl_files}

                cls_inst = collections.Counter()
                cls_imgs = collections.Counter()
                empty_cnt = 0
                multi_cnt = 0

                for ln in lbl_files:
                    lines = [ln_txt.strip() for ln_txt in zf.read(ln).decode("utf-8", errors="replace").splitlines() if ln_txt.strip()]
                    if not lines:
                        empty_cnt += 1
                    if len(lines) > 1:
                        multi_cnt += 1
                    seen_cls = set()
                    for row in lines:
                        parts = row.split()
                        try:
                            cid = int(parts[0])
                        except (ValueError, IndexError):
                            continue
                        cls_inst[cid] += 1
                        seen_cls.add(cid)
                    for cid in seen_cls:
                        cls_imgs[cid] += 1

                total_images += len(img_files)
                total_labels += len(lbl_files)
                total_instances += sum(cls_inst.values())
                total_empty += empty_cnt
                total_multi_box += multi_cnt
                total_cls_instances.update(cls_inst)
                total_cls_images.update(cls_imgs)

                splits_out[split_label] = {
                    "archive_folder": split_key,
                    "images": len(img_files),
                    "label_files": len(lbl_files),
                    "matched_pairs": len(img_stems & lbl_stems),
                    "images_without_labels": len(img_stems - lbl_stems),
                    "labels_without_images": len(lbl_stems - img_stems),
                    "empty_label_files": empty_cnt,
                    "multi_box_images": multi_cnt,
                    "instances_total": sum(cls_inst.values()),
                    "raw_class_instances": {str(k): int(v) for k, v in sorted(cls_inst.items())},
                    "raw_class_images": {str(k): int(v) for k, v in sorted(cls_imgs.items())},
                    "per_data_yaml_labels": {
                        yaml_names[cid] if cid < len(yaml_names) else f"class_{cid}": int(cnt)
                        for cid, cnt in sorted(cls_inst.items())
                    },
                    "per_serving_config_labels": {
                        SERVING_CLASS_NAMES[cid] if cid < len(SERVING_CLASS_NAMES) else f"class_{cid}": int(cnt)
                        for cid, cnt in sorted(cls_inst.items())
                    },
                }

            cleaned_section = {
                "available": True,
                "status": "verified_from_archive",
                "archive_path": "data/datasets_clean.zip",
                "archive_size_bytes": zip_path.stat().st_size,
                "total_images": total_images,
                "total_label_files": total_labels,
                "total_annotations": total_instances,
                "empty_label_files": total_empty,
                "multi_box_images": total_multi_box,
                "one_box_per_image": (total_empty == 0 and total_multi_box == 0 and total_instances == total_images),
                "data_yaml_classes": yaml_names,
                "serving_config_classes": list(SERVING_CLASS_NAMES),
                "raw_class_instances": {str(k): int(v) for k, v in sorted(total_cls_instances.items())},
                "raw_class_images": {str(k): int(v) for k, v in sorted(total_cls_images.items())},
                "per_data_yaml_totals": {
                    yaml_names[cid] if cid < len(yaml_names) else f"class_{cid}": int(cnt)
                    for cid, cnt in sorted(total_cls_instances.items())
                },
                "per_serving_config_totals": {
                    SERVING_CLASS_NAMES[cid] if cid < len(SERVING_CLASS_NAMES) else f"class_{cid}": int(cnt)
                    for cid, cnt in sorted(total_cls_instances.items())
                },
                "splits": splits_out,
                "cleaning_report": {
                    "seed": report_json.get("seed"),
                    "hamming_threshold": report_json.get("hamming"),
                    "balance": report_json.get("balance"),
                    "deduplicated_groups": report_json.get("groups"),
                    "reported_classes": report_json.get("classes"),
                    "reported_splits": report_json.get("splits"),
                },
            }

    documented_original = {
        "status": "documented_from_project_docs_archive_not_in_repo",
        "source_name": "Roboflow 'egg-candling' dataset (version 1)",
        "license": "CC BY 4.0",
        "image_format": "640x640 RGB stretched (not padded), YOLOv8 detection format",
        "splits": {
            "train": {"images": 3077},
            "valid": {"images": 879},
            "test": {"images": 440},
        },
        "total_images": 4396,
        "one_box_per_image": True,
        "data_yaml_classes": list(CONFIG_CLASS_NAMES),
        "known_issues": [
            "Probable data leakage across splits due to mirrored/shifted variants sharing base filenames (608 train∩valid, 348 train∩test, 156 valid∩test).",
            "Possible label noise: 16 of 1,237 multi-variant groups had conflicting labels.",
            "Egg breed/species and incubation day are not recorded in the dataset.",
            "Dataset data.yaml class order ['Fertile', 'Infertile'] conflicts with serving_config.py ('Infertile', 'Fertile').",
        ],
    }

    discrepancies = [
        {
            "id": "original_vs_cleaned_counts",
            "summary": (
                "The documented original dataset has 4,396 images (3,077 train / 879 valid / 440 test), "
                "whereas the cleaned dataset archive (`data/datasets_clean.zip`) has 3,527 images "
                "(3,149 train / 189 val / 189 test) across 1,255 perceptual-hash groups (hamming=3, seed=42)."
            ),
            "details": (
                "Cleaning removed near-duplicate variants across validation/test splits and re-grouped images "
                "by perceptual hash so validation and test each hold 189 images (869 fewer total images overall, "
                "while training increased slightly from 3,077 to 3,149)."
            ),
        },
        {
            "id": "class_mapping_discrepancy",
            "summary": (
                "Dataset files (`data.yaml`, `report.json`, `src/config.py`) list class 0='Fertile', class 1='Infertile', "
                "while `src/serving_config.py` uses class 0='Infertile', class 1='Fertile'."
            ),
            "details": (
                "Team visual inspection of predictions and sample images indicated class 0 corresponds to bright/clear "
                "eggs and class 1 to darker/redder eggs, but this swap has not yet been independently audited by a poultry expert."
            ),
        },
        {
            "id": "training_provenance",
            "summary": "Training dataset provenance for `weights/best.pt` is unverified from dataset files alone.",
            "details": (
                "Do not assume `weights/best.pt` was trained on `datasets_clean.zip` versus the original 4,396-image split "
                "unless confirmed by checkpoint training arguments."
            ),
        },
    ]

    profile = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cleaned_dataset": cleaned_section,
        "original_dataset": documented_original,
        "discrepancies": discrepancies,
    }

    if write_file:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

    if Path(out_path) == DEFAULT_PROFILE_PATH and (cleaned_section.get("available") or not DEFAULT_PROFILE_PATH.is_file()):
        with _CACHE_LOCK:
            global _CACHED_PROFILE
            _CACHED_PROFILE = profile
    return profile


def load_dataset_profile(
    profile_path: Path = DEFAULT_PROFILE_PATH,
    zip_path: Path = DEFAULT_ZIP_PATH,
    refresh: bool = False,
) -> Dict[str, Any]:
    """Load the cached dataset profile, building it from the archive if needed."""
    global _CACHED_PROFILE
    with _CACHE_LOCK:
        if _CACHED_PROFILE is not None and not refresh:
            return _CACHED_PROFILE

    profile_path = Path(profile_path)
    if not refresh and profile_path.is_file():
        data = json.loads(profile_path.read_text(encoding="utf-8"))
        with _CACHE_LOCK:
            _CACHED_PROFILE = data
        return data

    return build_dataset_profile(zip_path=zip_path, out_path=profile_path, write_file=True)


def get_dataset_summary() -> Dict[str, Any]:
    """High-level verified summary distinguishing cleaned vs original dataset."""
    p = load_dataset_profile()
    c = p["cleaned_dataset"]
    o = p["original_dataset"]
    return {
        "cleaned_dataset": {
            "available": c.get("available", False),
            "status": c.get("status"),
            "archive_path": c.get("archive_path"),
            "total_images": c.get("total_images"),
            "total_annotations": c.get("total_annotations"),
            "splits": {k: v["images"] for k, v in c.get("splits", {}).items()},
            "deduplicated_groups": c.get("cleaning_report", {}).get("deduplicated_groups"),
        },
        "original_dataset": {
            "status": o.get("status"),
            "source_name": o.get("source_name"),
            "license": o.get("license"),
            "total_images": o.get("total_images"),
            "splits": {k: v["images"] for k, v in o.get("splits", {}).items()},
        },
        "discrepancies": [d["summary"] for d in p.get("discrepancies", [])],
    }


def get_dataset_split_statistics() -> Dict[str, Any]:
    """Exact split-level image, annotation, and class counts."""
    p = load_dataset_profile()
    return {
        "cleaned_splits": p["cleaned_dataset"].get("splits", {}),
        "original_splits": p["original_dataset"].get("splits", {}),
        "cleaned_total_images": p["cleaned_dataset"].get("total_images"),
        "original_total_images": p["original_dataset"].get("total_images"),
    }


def get_class_distribution() -> Dict[str, Any]:
    """Class counts with both raw IDs and both label-order interpretations."""
    p = load_dataset_profile()
    c = p["cleaned_dataset"]
    return {
        "cleaned_available": c.get("available", False),
        "raw_class_instances": c.get("raw_class_instances", {}),
        "raw_class_images": c.get("raw_class_images", {}),
        "per_data_yaml_totals": c.get("per_data_yaml_totals", {}),
        "per_serving_config_totals": c.get("per_serving_config_totals", {}),
        "per_split": {
            sp: {
                "images": info["images"],
                "raw_class_instances": info["raw_class_instances"],
                "raw_class_images": info["raw_class_images"],
                "per_data_yaml_labels": info["per_data_yaml_labels"],
                "per_serving_config_labels": info["per_serving_config_labels"],
            }
            for sp, info in c.get("splits", {}).items()
        },
        "class_mapping_note": (
            "Dataset YAML/report.json labels id 0='Fertile', id 1='Infertile'. "
            "Serving config (`src/serving_config.py`) maps id 0='Infertile', id 1='Fertile' "
            "based on visual inspection (not yet audited by a poultry expert)."
        ),
    }


def get_dataset_sources() -> Dict[str, Any]:
    """Dataset source, license, format, and provenance notes."""
    p = load_dataset_profile()
    o = p["original_dataset"]
    return {
        "source_name": o.get("source_name"),
        "license": o.get("license"),
        "image_format": o.get("image_format"),
        "cleaned_archive": p["cleaned_dataset"].get("archive_path"),
        "species_and_incubation_day_recorded": False,
        "training_provenance_verified": False,
    }


def get_dataset_cleaning_report() -> Dict[str, Any]:
    """Cleaning parameters, group counts, and original-vs-cleaned differences."""
    p = load_dataset_profile()
    c = p["cleaned_dataset"]
    return {
        "cleaning_report": c.get("cleaning_report", {}),
        "cleaned_total_images": c.get("total_images"),
        "original_total_images": p["original_dataset"].get("total_images"),
        "difference_images": (
            (p["original_dataset"].get("total_images") or 0) - (c.get("total_images") or 0)
        ),
        "discrepancies": p.get("discrepancies", []),
    }


def get_dataset_quality_information() -> Dict[str, Any]:
    """Known dataset limitations, leakage, label noise, and missing metadata."""
    p = load_dataset_profile()
    c = p["cleaned_dataset"]
    return {
        "original_known_issues": p["original_dataset"].get("known_issues", []),
        "cleaned_integrity": {
            "one_box_per_image": c.get("one_box_per_image"),
            "empty_label_files": c.get("empty_label_files"),
            "multi_box_images": c.get("multi_box_images"),
        },
        "discrepancies": p.get("discrepancies", []),
    }


if __name__ == "__main__":
    prof = build_dataset_profile()
    print(json.dumps(get_dataset_summary(), indent=2))
