"""Pydantic schemas = the 'contract' between frontend and FastAPI.
Pydantic checks that data has the right shape and gives clear errors if not.
"""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EggMetadata(BaseModel):
    """Optional contextual metadata about the scanned egg."""
    egg_source: Optional[str] = "unknown"          # "table_egg" | "hatching_egg" | "unknown"
    incubation_status: Optional[str] = "unknown"   # "incubated" | "not_incubated" | "unknown"
    incubation_day: Optional[int] = Field(default=None, ge=0, le=30)
    storage_condition: Optional[str] = "unknown"   # "refrigerated" | "room_temp" | "incubator" | "unknown"
    shell_color: Optional[str] = "unknown"         # "white" | "brown" | "tinted" | "unknown"
    notes: Optional[str] = Field(default=None, max_length=500)


class HealthResponse(BaseModel):
    status: str
    mode: str            # "mock" or "model"
    model_loaded: bool
    detector_loaded: bool = False
    classifier_loaded: bool = False
    knowledge_chunks: int = 0
    gemini_key: bool = False
    retrieval_mode: str = "bm25_fallback"
    dataset_profile_ready: bool = False
    weights_sha256: Optional[str] = None
    model_version: Optional[str] = None
    detector_version: Optional[str] = None
    classifier_version: Optional[str] = None
    detector_sha256: Optional[str] = None
    classifier_sha256: Optional[str] = None
    classifier_error: Optional[str] = None


class PredictResponse(BaseModel):
    detected: bool
    prediction: Optional[str] = None          # Provisional label from EfficientNet-B0: "Fertile" / "Infertile" / None
    confidence: Optional[float] = None        # 0..1 (classification_confidence; never averaged with detector)
    detection_confidence: Optional[float] = None
    classification_confidence: Optional[float] = None
    classifier_class_id: Optional[int] = None
    classifier_probabilities: Optional[Dict[str, float]] = None
    classification_status: Optional[str] = None
    classification_error: Optional[str] = None
    detector_version: Optional[str] = None
    detector_sha256: Optional[str] = None
    classifier_version: Optional[str] = None
    classifier_sha256: Optional[str] = None
    detector_ms: Optional[float] = None
    classifier_ms: Optional[float] = None
    input_mode: Optional[str] = None
    confidence_level: Optional[str] = None  # "high" | "moderate" | "low" | "none"
    analysis_mode: Optional[str] = None     # "flexible" | "scientific" | "debug"
    image_valid: bool = True
    detection_threshold: Optional[float] = None
    egg_scan_mode: Optional[str] = "single"
    scientifically_verified: bool = False
    quality_status: Optional[str] = None
    quality_warnings: List[str] = []
    detections: List[Dict[str, Any]] = []
    secondary_candidates: List[Dict[str, Any]] = []
    detected_count: int = 0
    debug_telemetry: Optional[Dict[str, Any]] = None
    box_xyxy: Optional[List[int]] = None      # pixels in the original image
    image_width: int
    image_height: int
    inference_ms: float
    mock: bool
    message: str
    annotated_image_b64: str                  # JPEG, base64 text
    scan_id: Optional[str] = None
    model_identifier: Optional[str] = None
    model_sha256: Optional[str] = None
    model_version: Optional[str] = None
    class_mapping_used: Optional[Dict[str, str]] = None
    scan_timestamp: Optional[str] = None
    image_quality_status: Optional[str] = None
    image_quality: Optional[Dict[str, Any]] = None
    raw_class_id: Optional[int] = None
    mapping_verified: bool = False
    mapping_warning: Optional[str] = None
    provisional_prediction: Optional[str] = None
    checkpoint_label: Optional[str] = None
    decision_status: Optional[str] = None
    decision_accepted: bool = False
    acceptance_threshold: float = 0.80
    warning_reasons: List[str] = []
    recommendations: List[str] = []
    egg_metadata: Optional[EggMetadata] = None
    multiframe: Optional[Dict[str, Any]] = None


class ScanContext(BaseModel):
    """The most recent scan, sent along with chat questions."""
    detected: bool = False
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    detection_confidence: Optional[float] = None
    classification_confidence: Optional[float] = None
    classifier_class_id: Optional[int] = None
    classifier_probabilities: Optional[Dict[str, float]] = None
    classification_status: Optional[str] = None
    classification_error: Optional[str] = None
    detector_version: Optional[str] = None
    detector_sha256: Optional[str] = None
    classifier_version: Optional[str] = None
    classifier_sha256: Optional[str] = None
    detector_ms: Optional[float] = None
    classifier_ms: Optional[float] = None
    input_mode: Optional[str] = None
    confidence_level: Optional[str] = None
    analysis_mode: Optional[str] = None
    egg_scan_mode: Optional[str] = None
    scientifically_verified: Optional[bool] = None
    quality_status: Optional[str] = None
    quality_warnings: List[str] = []
    detections: List[Dict[str, Any]] = []
    secondary_candidates: List[Dict[str, Any]] = []
    detected_count: Optional[int] = None
    scan_id: Optional[str] = None
    mock: Optional[bool] = None
    box_xyxy: Optional[List[int]] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    inference_ms: Optional[float] = None
    model_identifier: Optional[str] = None
    model_sha256: Optional[str] = None
    model_version: Optional[str] = None
    class_mapping_used: Optional[Dict[str, str]] = None
    scan_timestamp: Optional[str] = None
    image_quality_status: Optional[str] = None
    image_quality: Optional[Dict[str, Any]] = None
    raw_class_id: Optional[int] = None
    mapping_verified: Optional[bool] = None
    mapping_warning: Optional[str] = None
    provisional_prediction: Optional[str] = None
    checkpoint_label: Optional[str] = None
    decision_status: Optional[str] = None
    decision_accepted: Optional[bool] = None
    acceptance_threshold: Optional[float] = None
    warning_reasons: List[str] = []
    recommendations: List[str] = []
    egg_metadata: Optional[EggMetadata] = None
    multiframe: Optional[Dict[str, Any]] = None


class ChatResetRequest(BaseModel):
    session_id: Optional[str] = None


class ChatResetResponse(BaseModel):
    status: str
    session_id: str


class ChatTurn(BaseModel):
    role: str            # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    last_scan: Optional[ScanContext] = None
    history: List[ChatTurn] = []
    session_id: Optional[str] = None
    scan_history: List[ScanContext] = []


class ChatResponse(BaseModel):
    answer: str
    sources: List[str] = []
    rag_ready: bool = False
    intent: Optional[str] = None
    scan_id: Optional[str] = None
    provider_status: Optional[str] = None
    retrieval_mode: Optional[str] = None
    warnings: List[str] = []
    structured_sources: List[Dict[str, Any]] = []
    response_time_ms: Optional[float] = None
    follow_up_suggestions: List[str] = []
    technical_details: Optional[Dict[str, Any]] = None
