"""FastAPI backend.  Run from the repo root:   python -m uvicorn api.main:app --reload --port 8000
Interactive docs (free!):  http://127.0.0.1:8000/docs
"""
from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_API_KEY etc. from the .env file (must run before the imports below)

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from api.schemas import ChatRequest, ChatResponse, HealthResponse, PredictResponse
from src.rag import llm
from src.rag.chatbot import Chatbot
from src.pipeline.inference import EggDetector
from src.pipeline.service import InputError, run_prediction
from src.serving_config import FORCE_MOCK, WEIGHTS_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at start-up: load the model ONE time, not on every request.
    app.state.detector = EggDetector(WEIGHTS_PATH, force_mock=FORCE_MOCK)
    app.state.chatbot = Chatbot()
    print(f"[candle] knowledge base: {len(app.state.chatbot.retriever.chunks)} chunks, Gemini key: {bool(llm.api_key())}")
    mode = "MOCK (no weights)" if app.state.detector.mock else f"MODEL {WEIGHTS_PATH.name}"
    print(f"[candle] detector ready in {mode} mode")
    yield


app = FastAPI(title="Candle API", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    det = app.state.detector
    return HealthResponse(status="ok", mode="mock" if det.mock else "model", model_loaded=not det.mock,
                          knowledge_chunks=len(app.state.chatbot.retriever.chunks), gemini_key=bool(llm.api_key()))


@app.post("/predict", response_model=PredictResponse)
def predict(file: UploadFile = File(...)):
    try:
        return PredictResponse(**run_prediction(app.state.detector, file.file.read()))
    except InputError as exc:
        raise HTTPException(exc.status, str(exc))


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """RAG chat: retrieves passages, asks Gemini, falls back to the best passage if Gemini is unavailable."""
    result = app.state.chatbot.answer(
        req.message,
        history=[t.model_dump() for t in req.history],
        last_scan=req.last_scan.model_dump() if req.last_scan else None,
    )
    return ChatResponse(**result)
