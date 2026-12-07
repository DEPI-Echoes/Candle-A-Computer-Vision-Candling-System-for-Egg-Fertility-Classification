"""Pydantic schemas = the 'contract' between Streamlit and FastAPI.
Pydantic checks that data has the right shape and gives clear errors if not."""
from typing import List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    mode: str            # "mock" or "model"
    model_loaded: bool
    knowledge_chunks: int = 0
    gemini_key: bool = False


class PredictResponse(BaseModel):
    detected: bool
    prediction: Optional[str] = None          # "Fertile" / "Infertile" / None
    confidence: Optional[float] = None        # 0..1
    box_xyxy: Optional[List[int]] = None      # pixels in the original image
    image_width: int
    image_height: int
    inference_ms: float
    mock: bool
    message: str
    annotated_image_b64: str                  # JPEG, base64 text


class ScanContext(BaseModel):
    """The most recent scan, sent along with chat questions."""
    detected: bool = False
    prediction: Optional[str] = None
    confidence: Optional[float] = None


class ChatTurn(BaseModel):
    role: str            # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    last_scan: Optional[ScanContext] = None
    history: List[ChatTurn] = []


class ChatResponse(BaseModel):
    answer: str
    sources: List[str] = []
    rag_ready: bool = False
