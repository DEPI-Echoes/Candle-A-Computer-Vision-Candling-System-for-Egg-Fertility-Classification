"""Deterministic read-only tools for Candle project capabilities and scope."""
from __future__ import annotations

from typing import Any, Dict


def get_project_capabilities() -> Dict[str, Any]:
    """Return verified system capabilities, out-of-scope items, and usage guidance."""
    return {
        "project_name": "Candle",
        "purpose": "Non-destructive chicken-egg fertility classification (Fertile vs Infertile) from RGB candling images or webcam video.",
        "supported_features": [
            "Static image upload (.jpg, .jpeg, .png), webcam snapshot, 3-frame burst, and continuous browser Live Camera analysis.",
            "Two-stage single-egg CV pipeline: YOLOv8n egg localization + EfficientNet-B0 Fertile/Infertile classification.",
            "Separate egg detection confidence and fertility classification confidence.",
            "Bilingual (English and Arabic / Egyptian Arabic) Hybrid RAG AI Assistant with active scan context integration.",
            "Real inference mode (`weights/best.pt` + `effnet_best.pt`) and deterministic mock demo mode (`CANDLE_MOCK=1`).",
            "FastAPI REST backend (/health, /predict, /predict/multiframe, /chat) and React TypeScript UI.",
        ],
        "out_of_scope": [
            "Egg freshness grading (fresh vs spoiled table eggs) — planned as a possible future phase only, NOT supported now.",
            "External shell crack, dirt, or shell strength inspection.",
            "Hyperspectral (HSI), NIR spectroscopy, or infrared thermal imaging.",
            "Veterinary diagnosis, hatchery medical treatment, or food-safety certification.",
            "Direct visual observation of blood vessels/embryos inside a specific uploaded photo.",
        ],
        "good_scan_tips": [
            "Candle the egg in a dark room with a bright focused LED light directly behind/under the egg.",
            "Hold the egg steady and fill most of the camera frame while minimizing shell glare.",
            "If confidence is below 60%, re-scan in better lighting or verify manually (and re-check after day 5–7 if candled early).",
        ],
    }
