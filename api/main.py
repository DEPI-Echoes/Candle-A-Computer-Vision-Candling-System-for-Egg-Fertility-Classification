"""FastAPI backend.  Run from the repo root:   python -m uvicorn api.main:app --reload --port 8000
Interactive docs (free!):  http://127.0.0.1:8000/docs
"""
from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY etc. from the .env file (must run before the imports below)

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    ChatRequest,
    ChatResetRequest,
    ChatResetResponse,
    ChatResponse,
    EggMetadata,
    HealthResponse,
    PredictResponse,
)
from src.config import PROJECT_ROOT
from src.pipeline.inference import EggDetector
from src.pipeline.service import InputError, run_multiframe_prediction, run_prediction
from src.rag import llm
from src.rag.chatbot import Chatbot
from src.serving_config import DEFAULT_ANALYSIS_MODE, DEFAULT_EGG_SCAN_MODE, FORCE_MOCK, WEIGHTS_PATH
from src.tools.dataset_tools import (
    get_class_distribution,
    get_dataset_cleaning_report,
    get_dataset_quality_information,
    get_dataset_sources,
    get_dataset_split_statistics,
    get_dataset_summary,
    load_dataset_profile,
)
from src.tools.model_tools import (
    get_available_model_metrics,
    get_model_information,
    get_model_limitations,
    get_training_configuration,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at start-up: load the model, Hybrid RAG index, and dataset profile ONCE.
    app.state.detector = EggDetector(WEIGHTS_PATH, force_mock=FORCE_MOCK)
    app.state.chatbot = Chatbot()
    try:
        profile = load_dataset_profile()
        app.state.dataset_profile_ready = bool(profile.get("cleaned_dataset", {}).get("available"))
    except Exception:
        app.state.dataset_profile_ready = False

    retr = app.state.chatbot.retriever
    print(
        f"[candle] knowledge base: {len(retr.chunks)} chunks "
        f"(mode={getattr(retr, 'retrieval_mode', 'unknown')}), Gemini key: {bool(llm.api_key())}"
    )
    mode = "MOCK (no weights)" if app.state.detector.mock else f"MODEL {WEIGHTS_PATH.name}"
    clf_state = "ready" if getattr(app.state.detector, "classifier_loaded", False) else "unavailable"
    print(f"[candle] detector ready in {mode} mode; classifier={clf_state}")
    yield


app = FastAPI(title="Candle API", version="0.3.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    det = app.state.detector
    retr = app.state.chatbot.retriever
    det_loaded = bool(getattr(det, "detector_loaded", not det.mock))
    clf_loaded = bool(getattr(det, "classifier_loaded", False))
    det_sha = getattr(det, "detector_sha256", None) or getattr(det, "weights_sha256", None)
    return HealthResponse(
        status="ok",
        mode="mock" if det.mock else "model",
        model_loaded=not det.mock,
        detector_loaded=det_loaded,
        classifier_loaded=clf_loaded,
        knowledge_chunks=len(retr.chunks),
        gemini_key=bool(llm.api_key()),
        retrieval_mode=getattr(retr, "retrieval_mode", "bm25_fallback"),
        dataset_profile_ready=bool(getattr(app.state, "dataset_profile_ready", False)),
        weights_sha256=det_sha,
        model_version=getattr(det, "model_version", "mock" if det.mock else WEIGHTS_PATH.name),
        detector_version=getattr(det, "detector_version", "mock" if det.mock else WEIGHTS_PATH.name),
        classifier_version=getattr(det, "classifier_version", None),
        detector_sha256=det_sha,
        classifier_sha256=getattr(det, "classifier_sha256", None),
        classifier_error=getattr(det, "classifier_error", None),
    )


def _parse_metadata(
    egg_source: Optional[str],
    incubation_status: Optional[str],
    incubation_day: Optional[int],
    storage_condition: Optional[str],
    shell_color: Optional[str],
    notes: Optional[str],
) -> Optional[dict]:
    if all(v is None for v in (egg_source, incubation_status, incubation_day, storage_condition, shell_color, notes)):
        return None
    meta = EggMetadata(
        egg_source=egg_source or "unknown",
        incubation_status=incubation_status or "unknown",
        incubation_day=incubation_day,
        storage_condition=storage_condition or "unknown",
        shell_color=shell_color or "unknown",
        notes=notes,
    )
    return meta.model_dump()


@app.post("/predict", response_model=PredictResponse)
def predict(
    file: UploadFile = File(...),
    egg_source: Optional[str] = Form(default=None),
    incubation_status: Optional[str] = Form(default=None),
    incubation_day: Optional[int] = Form(default=None),
    storage_condition: Optional[str] = Form(default=None),
    shell_color: Optional[str] = Form(default=None),
    notes: Optional[str] = Form(default=None),
    analysis_mode: Optional[str] = Form(default=DEFAULT_ANALYSIS_MODE),
    conf_threshold: Optional[float] = Form(default=None),
    egg_scan_mode: Optional[str] = Form(default=DEFAULT_EGG_SCAN_MODE),
    include_annotated: bool = Form(default=True),
    input_mode: Optional[str] = Form(default=None),
):
    try:
        meta = _parse_metadata(egg_source, incubation_status, incubation_day, storage_condition, shell_color, notes)
        return PredictResponse(
            **run_prediction(
                app.state.detector,
                file.file.read(),
                egg_metadata=meta,
                analysis_mode=analysis_mode,
                conf_threshold=conf_threshold,
                egg_scan_mode=egg_scan_mode,
                include_annotated=include_annotated,
                input_mode=input_mode,
            )
        )
    except InputError as exc:
        raise HTTPException(exc.status, str(exc))


@app.post("/predict/multiframe", response_model=PredictResponse)
def predict_multiframe(
    files: List[UploadFile] = File(...),
    egg_source: Optional[str] = Form(default=None),
    incubation_status: Optional[str] = Form(default=None),
    incubation_day: Optional[int] = Form(default=None),
    storage_condition: Optional[str] = Form(default=None),
    shell_color: Optional[str] = Form(default=None),
    notes: Optional[str] = Form(default=None),
    analysis_mode: Optional[str] = Form(default=DEFAULT_ANALYSIS_MODE),
    conf_threshold: Optional[float] = Form(default=None),
    egg_scan_mode: Optional[str] = Form(default=DEFAULT_EGG_SCAN_MODE),
):
    try:
        meta = _parse_metadata(egg_source, incubation_status, incubation_day, storage_condition, shell_color, notes)
        frames = [f.file.read() for f in files]
        return PredictResponse(
            **run_multiframe_prediction(
                app.state.detector,
                frames,
                egg_metadata=meta,
                analysis_mode=analysis_mode,
                conf_threshold=conf_threshold,
                egg_scan_mode=egg_scan_mode,
            )
        )
    except InputError as exc:
        raise HTTPException(exc.status, str(exc))


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Hybrid RAG + deterministic tools chat with scan context and session isolation."""
    result = app.state.chatbot.answer(
        req.message,
        history=[t.model_dump() for t in req.history],
        last_scan=req.last_scan.model_dump() if req.last_scan else None,
        session_id=req.session_id,
        scan_history=[s.model_dump() for s in req.scan_history],
    )
    return ChatResponse(**result)


@app.post("/api/chat/reset", response_model=ChatResetResponse)
def reset_chat(req: ChatResetRequest):
    """Reset session-local chat & scan context on the server."""
    sid = req.session_id or "default"
    app.state.chatbot.reset_session(sid)
    return ChatResetResponse(status="ok", session_id=sid)


@app.get("/api/model-info")
def model_info():
    """Return verified YOLO model metadata, training config, limitations, and metrics."""
    retr = app.state.chatbot.retriever
    return {
        "model": get_model_information(),
        "training": get_training_configuration(),
        "metrics": get_available_model_metrics(),
        "limitations": get_model_limitations(),
        "rag": {
            "chunks": len(retr.chunks),
            "retrieval_mode": getattr(retr, "retrieval_mode", "bm25_fallback"),
            "embedding_model": "intfloat/multilingual-e5-small",
        },
    }


@app.get("/api/dataset-info")
def dataset_info():
    """Return verified dataset statistics, splits, class counts, and discrepancies."""
    return {
        "summary": get_dataset_summary(),
        "splits": get_dataset_split_statistics(),
        "class_distribution": get_class_distribution(),
        "sources": get_dataset_sources(),
        "cleaning_report": get_dataset_cleaning_report(),
        "quality": get_dataset_quality_information(),
    }


# Serve built React frontend at / when frontend/dist exists (registered after API routes)
_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
_ASSETS_DIR = _FRONTEND_DIST / "assets"
if _ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="frontend-assets")


@app.get("/", include_in_schema=False)
def serve_spa_root():
    index_file = _FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    return {"service": "Candle API", "docs": "/docs", "health": "/health"}


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa_fallback(full_path: str):
    if full_path.startswith(("api/", "health", "predict", "chat", "docs", "redoc", "openapi.json")):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = (_FRONTEND_DIST / full_path).resolve()
    if candidate.is_file() and candidate.is_relative_to(_FRONTEND_DIST.resolve()):
        return FileResponse(str(candidate))
    index_file = _FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="Frontend bundle not built")
