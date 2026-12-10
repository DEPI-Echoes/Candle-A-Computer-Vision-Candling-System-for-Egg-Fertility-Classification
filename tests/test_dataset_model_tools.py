"""Tests for verified dataset statistics, class distributions, and model metadata tools."""
from __future__ import annotations

from pathlib import Path
import pytest

from src.tools.dataset_tools import (
    DEFAULT_ZIP_PATH,
    build_dataset_profile,
    get_class_distribution,
    get_dataset_cleaning_report,
    get_dataset_quality_information,
    get_dataset_split_statistics,
    get_dataset_summary,
)
from src.tools.model_tools import (
    get_available_model_metrics,
    get_model_information,
    get_model_limitations,
    get_training_configuration,
)
from src.tools.project_tools import get_project_capabilities


@pytest.mark.skipif(not DEFAULT_ZIP_PATH.is_file(), reason="data/datasets_clean.zip not present in workspace")
def test_dataset_profile_matches_actual_zip_counts(tmp_path):
    out_file = tmp_path / "profile.json"
    prof = build_dataset_profile(out_path=out_file, write_file=True)
    assert out_file.is_file()

    cleaned = prof["cleaned_dataset"]
    assert cleaned["available"] is True
    assert cleaned["total_images"] == 3527
    assert cleaned["total_annotations"] == 3527
    assert cleaned["one_box_per_image"] is True
    assert cleaned["splits"]["train"]["images"] == 3149
    assert cleaned["splits"]["valid"]["images"] == 189
    assert cleaned["splits"]["test"]["images"] == 189

    orig = prof["original_dataset"]
    assert orig["total_images"] == 4396
    assert orig["splits"]["train"]["images"] == 3077
    assert orig["splits"]["valid"]["images"] == 879
    assert orig["splits"]["test"]["images"] == 440


def test_dataset_query_tools():
    summary = get_dataset_summary()
    assert summary["cleaned_dataset"]["total_images"] == 3527
    assert summary["original_dataset"]["total_images"] == 4396

    splits = get_dataset_split_statistics()
    assert splits["cleaned_splits"]["train"]["images"] == 3149
    assert splits["cleaned_splits"]["valid"]["images"] == 189
    assert splits["cleaned_splits"]["test"]["images"] == 189

    dist = get_class_distribution()
    assert dist["raw_class_instances"]["0"] == 1828  # 1616 + 106 + 106
    assert dist["raw_class_instances"]["1"] == 1699  # 1533 + 83 + 83
    assert "serving_config" in dist["class_mapping_note"]

    cleaning = get_dataset_cleaning_report()
    assert cleaning["difference_images"] == 4396 - 3527
    assert cleaning["cleaning_report"]["deduplicated_groups"] == 1255

    qual = get_dataset_quality_information()
    assert qual["cleaned_integrity"]["one_box_per_image"] is True


def test_model_tools_and_no_invented_metrics():
    info = get_model_information()
    assert info["input_image_size"] == 640
    assert info["serving_class_names"] == {0: "Fertile", 1: "Infertile"}
    assert info["detector"]["embedded_names"] == {0: "Infertile", 1: "Fertile"}
    assert info["dataset_config_class_names"] == {0: "Infertile", 1: "Fertile"}
    assert info["class_mapping_verified_by_expert"] is False

    metrics = get_available_model_metrics()
    assert metrics["biological_mapping_verified"] is False
    if metrics["independent_metrics_available"]:
        assert metrics["total_images"] == 189
        assert 0.0 < metrics["precision"] <= 1.0
        assert 0.0 < metrics["mAP50"] <= 1.0
    else:
        assert metrics["precision"] is None
        assert metrics["mAP50"] is None

    tr = get_training_configuration()
    assert "640" in tr["documented_summary"]

    lim = get_model_limitations()
    assert len(lim["limitations"]) >= 5

    caps = get_project_capabilities()
    assert "freshness" in " ".join(caps["out_of_scope"]).lower()


def test_missing_weights_graceful_handling():
    info = get_model_information(weights_path=Path("weights/nonexistent_model.pt"))
    assert info["weights_exists"] is False
    assert info["checkpoint_loaded"] is False
