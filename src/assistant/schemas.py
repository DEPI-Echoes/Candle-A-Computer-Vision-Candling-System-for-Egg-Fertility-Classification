"""Schemas and enums for the Candle AI Assistant."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Intent(str, Enum):
    SCIENTIFIC_FERTILITY = "scientific_fertility"
    INFERTILITY_CAUSES = "infertility_causes"
    EMBRYO_DEVELOPMENT = "embryo_development"
    CANDLING_INTERPRETATION = "candling_interpretation"
    INCUBATION = "incubation"
    CURRENT_SCAN = "current_scan"
    PREVIOUS_SCAN = "previous_scan"
    DATASET_STATS = "dataset_stats"
    DATASET_CLEANING = "dataset_cleaning"
    MODEL_ARCHITECTURE = "model_architecture"
    MODEL_TRAINING = "model_training"
    MODEL_EVALUATION = "model_evaluation"
    PROJECT_DOCS = "project_docs"
    RECOMMENDATIONS = "recommendations"
    COMPARISON = "comparison"
    FOLLOWUP = "followup"
    APP_HELP = "app_help"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass
class RouteDecision:
    primary_intent: Intent
    secondary_intents: List[Intent] = field(default_factory=list)
    language: str = "en"  # "ar" or "en"
    dialect: str = "en"  # "egyptian_ar", "msa_ar", or "en"
    response_style: str = "concise_factual"  # short_confirmation | concise_factual | scan_explanation | scientific_explanation | technical_detail
    wants_technical_details: bool = False
    user_provided_egg_fact: bool = False
    needs_rag: bool = True
    needs_scan: bool = False
    allow_freshness: bool = False
    prefer_curated: bool = False
    is_followup: bool = False
    is_prompt_injection: bool = False
    use_deterministic_only: bool = False
    tools_to_call: List[str] = field(default_factory=list)
    resolved_query: str = ""
    subtopics: Optional[List[str]] = None
