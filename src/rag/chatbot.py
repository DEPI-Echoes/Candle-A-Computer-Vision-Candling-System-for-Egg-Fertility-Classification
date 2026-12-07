"""Backward-compatible Chatbot entrypoint delegating to AssistantOrchestrator."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.assistant.orchestrator import AssistantOrchestrator
from src.rag.retriever import Retriever


class Chatbot:
    """Compatibility wrapper preserving `.retriever` and `.answer(...)` contract."""

    def __init__(self, retriever: Optional[Retriever] = None):
        self.orchestrator = AssistantOrchestrator(retriever=retriever)
        self.retriever = self.orchestrator.retriever

    def reset_session(self, session_id: str = "default") -> None:
        self.orchestrator.sessions.reset(session_id)

    def answer(
        self,
        message: str,
        history: Optional[List[dict]] = None,
        last_scan: Optional[dict] = None,
        session_id: Optional[str] = None,
        scan_history: Optional[List[dict]] = None,
    ) -> Dict[str, Any]:
        return self.orchestrator.answer(
            message=message,
            history=history,
            last_scan=last_scan,
            session_id=session_id,
            scan_history=scan_history,
        )
