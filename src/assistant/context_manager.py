"""Session-isolated conversation, scan memory, and conversational egg-context manager."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set

from src.assistant.schemas import Intent

MAX_HISTORY_TURNS = 10
MAX_SCAN_HISTORY = 10


def extract_conversational_egg_facts(message: str) -> Dict[str, Any]:
    """Extract egg context explicitly stated by the user in conversation.

    Note: Refrigeration alone does NOT automatically imply `not_incubated` —
    we only record what the user explicitly stated and tag the source.
    """
    text = (message or "").strip()
    lower = text.lower()
    extracted: Dict[str, Any] = {}

    if re.search(r"تلاجة|ثلاجة|مبرد|\brefrigerat|\bfridge\b", lower):
        extracted["storage_condition"] = "refrigerated"
    elif re.search(r"درجة حرارة الغرفة|room temp", lower):
        extracted["storage_condition"] = "room_temp"
    elif re.search(r"في الحضانة|في الفقاسة|\bin (the )?incubator\b", lower):
        extracted["storage_condition"] = "incubator"

    if re.search(r"سوبرماركت|سوبر ماركت|بيض[ةه]?\s*(أكل|اكل|مائدة)|\btable egg\b|\bsupermarket\b|\bstore[- ]bought\b", lower):
        extracted["egg_source"] = "table_egg"
    elif re.search(r"بيض\s*تفريخ|بيض\s*مزارع\s*للتفريخ|\bhatching egg\b", lower):
        extracted["egg_source"] = "hatching_egg"

    if re.search(r"مش محضن[ةه]?|غير محضن[ةه]?|ما اتحطتش في الحضانة|لم تحضن|\bnot incubated\b|\bunincubated\b", lower):
        extracted["incubation_status"] = "not_incubated"
    elif re.search(r"محضن[ةه]|اتحضنت|في الحضانة|\bincubated\b", lower):
        extracted["incubation_status"] = "incubated"

    day_match = re.search(r"(?:day\s*(\d{1,2})|اليوم\s*(?:الـ?\s*)?(\d{1,2}))", lower)
    if day_match:
        day_val = int(day_match.group(1) or day_match.group(2))
        if 0 <= day_val <= 30:
            extracted["incubation_day"] = day_val

    if re.search(r"قشرة بني|قشرة بنية|\bbrown (shell|egg)\b", lower):
        extracted["shell_color"] = "brown"
    elif re.search(r"قشرة بيضا|قشرة بيضاء|\bwhite (shell|egg)\b", lower):
        extracted["shell_color"] = "white"

    if extracted:
        extracted["source"] = "user_conversation"
    return extracted


@dataclass
class SessionState:
    session_id: str
    history: List[Dict[str, str]] = field(default_factory=list)
    scan_history: List[Dict[str, Any]] = field(default_factory=list)
    active_scan: Optional[Dict[str, Any]] = None
    last_intent: Optional[Intent] = None
    last_user_message: Optional[str] = None
    explained_topics_by_scan: Dict[str, Set[str]] = field(default_factory=dict)
    conversational_egg_notes_by_scan: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    current_topic: Optional[str] = None
    user_dialect: Optional[str] = None


class SessionManager:
    """Thread-safe in-memory session store isolating conversation and scans per session_id."""

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS, max_scans: int = MAX_SCAN_HISTORY):
        self.max_turns = max_turns
        self.max_scans = max_scans
        self._lock = threading.Lock()
        self._sessions: Dict[str, SessionState] = {}

    def get_or_create(self, session_id: str) -> SessionState:
        sid = session_id or "default"
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = SessionState(session_id=sid)
            return self._sessions[sid]

    def reset(self, session_id: str) -> None:
        sid = session_id or "default"
        with self._lock:
            self._sessions[sid] = SessionState(session_id=sid)

    def sync_context(
        self,
        session_id: str,
        *,
        history: Optional[List[Dict[str, Any]]] = None,
        last_scan: Optional[Dict[str, Any]] = None,
        scan_history: Optional[List[Dict[str, Any]]] = None,
    ) -> SessionState:
        """Synchronize stateless request context into the isolated session state."""
        sid = session_id or "default"
        with self._lock:
            state = self._sessions.get(sid)
            if state is None:
                state = SessionState(session_id=sid)
                self._sessions[sid] = state

            if history is not None:
                cleaned_hist = [
                    {"role": str(t.get("role", "user")), "content": str(t.get("content", ""))[:600]}
                    for t in history[-self.max_turns :]
                    if t.get("content")
                ]
                if cleaned_hist:
                    state.history = cleaned_hist
                    for turn in reversed(cleaned_hist):
                        if turn["role"] == "user":
                            state.last_user_message = turn["content"]
                            break

            if scan_history:
                for sc in scan_history[-self.max_scans :]:
                    self._append_scan_unlocked(state, sc)

            if last_scan is not None:
                state.active_scan = dict(last_scan)
                self._append_scan_unlocked(state, last_scan)

            return SessionState(
                session_id=state.session_id,
                history=list(state.history),
                scan_history=list(state.scan_history),
                active_scan=dict(state.active_scan) if state.active_scan else None,
                last_intent=state.last_intent,
                last_user_message=state.last_user_message,
                explained_topics_by_scan={k: set(v) for k, v in state.explained_topics_by_scan.items()},
                conversational_egg_notes_by_scan={
                    k: dict(v) for k, v in state.conversational_egg_notes_by_scan.items()
                },
                current_topic=state.current_topic,
                user_dialect=state.user_dialect,
            )

    def _append_scan_unlocked(self, state: SessionState, scan: Optional[Dict[str, Any]]) -> None:
        if not scan:
            return
        scan_copy = dict(scan)
        sid = scan_copy.get("scan_id")
        if sid:
            for existing in state.scan_history:
                if existing.get("scan_id") == sid:
                    return
        elif state.scan_history and state.scan_history[-1] == scan_copy:
            return
        state.scan_history.append(scan_copy)
        if len(state.scan_history) > self.max_scans:
            state.scan_history = state.scan_history[-self.max_scans :]

    @staticmethod
    def _scan_bucket_key(scan_id: Optional[str]) -> str:
        return scan_id or "__no_scan__"

    def update_conversational_egg_notes(
        self,
        session_id: str,
        scan_id: Optional[str],
        notes: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Store user-provided egg facts separately without mutating historical scan records."""
        sid = session_id or "default"
        key = self._scan_bucket_key(scan_id)
        with self._lock:
            state = self._sessions.setdefault(sid, SessionState(session_id=sid))
            bucket = state.conversational_egg_notes_by_scan.setdefault(key, {})
            if notes:
                bucket.update(notes)
            return dict(bucket)

    def get_conversational_egg_notes(self, session_id: str, scan_id: Optional[str]) -> Dict[str, Any]:
        sid = session_id or "default"
        key = self._scan_bucket_key(scan_id)
        with self._lock:
            state = self._sessions.get(sid)
            if not state:
                return {}
            return dict(state.conversational_egg_notes_by_scan.get(key) or {})

    def get_explained_topics(self, session_id: str, scan_id: Optional[str]) -> Set[str]:
        sid = session_id or "default"
        key = self._scan_bucket_key(scan_id)
        with self._lock:
            state = self._sessions.get(sid)
            if not state:
                return set()
            return set(state.explained_topics_by_scan.get(key) or set())

    def mark_explained_topics(
        self,
        session_id: str,
        scan_id: Optional[str],
        topics: Iterable[str],
    ) -> None:
        sid = session_id or "default"
        key = self._scan_bucket_key(scan_id)
        with self._lock:
            state = self._sessions.setdefault(sid, SessionState(session_id=sid))
            bucket = state.explained_topics_by_scan.setdefault(key, set())
            for topic in topics:
                if topic:
                    bucket.add(topic)

    def record_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_answer: str,
        intent: Intent,
        dialect: Optional[str] = None,
    ) -> None:
        sid = session_id or "default"
        with self._lock:
            state = self._sessions.setdefault(sid, SessionState(session_id=sid))
            state.history.append({"role": "user", "content": user_message[:600]})
            state.history.append({"role": "assistant", "content": assistant_answer[:900]})
            if len(state.history) > self.max_turns:
                state.history = state.history[-self.max_turns :]
            state.last_intent = intent
            state.current_topic = intent.value
            if dialect:
                state.user_dialect = dialect
            state.last_user_message = user_message[:400]
