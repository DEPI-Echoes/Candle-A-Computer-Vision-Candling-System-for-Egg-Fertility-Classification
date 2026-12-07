"""How the website talks to the 'brain'.
  * Normal mode  : HTTP calls to the FastAPI server (local dev, Docker/Hugging Face).
  * Embedded mode: CANDLE_EMBEDDED=1 -> the model + chatbot run INSIDE Streamlit (no FastAPI needed).
                   This is what lets us host on Streamlit Community Cloud (free), which only runs Streamlit.
Both modes return exactly the same dictionaries, so app.py does not care which one is active.
"""
import os
import sys
from pathlib import Path
from typing import List, Optional

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EMBEDDED = os.environ.get("CANDLE_EMBEDDED", "0").strip() == "1"
API_URL = os.environ.get("CANDLE_API_URL", "http://127.0.0.1:8000")


def _load_settings():
    """Local: read .env.  Streamlit Cloud: copy keys from the app's Secrets into environment variables."""
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:
        pass
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "CANDLE_MOCK", "CANDLE_CONF", "CANDLE_MIN_DARK_FRAC", "CANDLE_ICE_SERVERS_JSON"):
        try:
            if key in st.secrets and key not in os.environ:
                os.environ[key] = str(st.secrets[key])
        except Exception:
            pass


_load_settings()      # must happen BEFORE anything imports src.serving_config (it reads the environment once)


@st.cache_resource(show_spinner="Loading model…")
def get_detector():
    """The YOLO model inside THIS Streamlit process. Used by embedded mode and by the live camera."""
    from src.pipeline.inference import EggDetector
    from src.serving_config import FORCE_MOCK, WEIGHTS_PATH
    return EggDetector(WEIGHTS_PATH, force_mock=FORCE_MOCK)


@st.cache_resource(show_spinner="Loading knowledge base…")
def _chatbot():
    from src.rag.chatbot import Chatbot
    return Chatbot()


def _embedded():
    return get_detector(), _chatbot()


@st.cache_data(ttl=5, show_spinner=False)
def _api_health(api_url: str):
    try:
        return requests.get(f"{api_url}/health", timeout=2).json()
    except Exception:
        return None


def health():
    if EMBEDDED:
        from src.rag import llm
        from src.tools.dataset_tools import load_dataset_profile
        det, bot = _embedded()
        try:
            prof_ok = bool(load_dataset_profile().get("cleaned_dataset", {}).get("available"))
        except Exception:
            prof_ok = False
        return {
            "status": "ok",
            "mode": "mock" if det.mock else "model",
            "model_loaded": not det.mock,
            "knowledge_chunks": len(bot.retriever.chunks),
            "gemini_key": bool(llm.api_key()),
            "retrieval_mode": getattr(bot.retriever, "retrieval_mode", "bm25_fallback"),
            "dataset_profile_ready": prof_ok,
        }
    return _api_health(API_URL)


def predict(data: bytes, name: str) -> dict:
    if EMBEDDED:
        from src.pipeline.service import InputError, run_prediction
        det, _ = _embedded()
        try:
            return run_prediction(det, data)
        except InputError as exc:
            raise RuntimeError(str(exc))
    r = requests.post(f"{API_URL}/predict", files={"file": (name, data)}, timeout=60)
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise RuntimeError(str(detail))
    return r.json()


def chat(
    message: str,
    history: list,
    last_scan: Optional[dict],
    session_id: Optional[str] = None,
    scan_history: Optional[List[dict]] = None,
) -> dict:
    recent_history = history[-10:]
    recent_scans = (scan_history or [])[-10:]
    if EMBEDDED:
        _, bot = _embedded()
        return bot.answer(
            message,
            history=recent_history,
            last_scan=last_scan,
            session_id=session_id,
            scan_history=recent_scans,
        )
    payload = {
        "message": message,
        "history": recent_history,
        "last_scan": last_scan,
        "session_id": session_id,
        "scan_history": recent_scans,
    }
    r = requests.post(f"{API_URL}/chat", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


def reset_chat(session_id: Optional[str] = None) -> None:
    if EMBEDDED and session_id:
        _, bot = _embedded()
        bot.reset_session(session_id)
