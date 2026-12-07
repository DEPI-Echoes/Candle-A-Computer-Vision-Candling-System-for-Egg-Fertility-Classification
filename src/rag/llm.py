"""Hardened Gemini REST client with rate limiting, deadlines, retries, and safe errors."""
from __future__ import annotations

import collections
import os
import threading
import time
from typing import List, Optional

import requests

BASE = "https://generativelanguage.googleapis.com/v1beta"
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

_RPM_LOCK = threading.Lock()
_CALL_TIMESTAMPS: collections.deque = collections.deque()


class LLMError(Exception):
    """Structured error from Gemini provider without leaking credentials."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(code)


def api_key() -> Optional[str]:
    val = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    return val.strip() if val and val.strip() else None


def candidate_models() -> List[str]:
    first = os.environ.get("GEMINI_MODEL", "").strip()
    return ([first] if first else []) + [m for m in FALLBACK_MODELS if m != first]


def _consume_rate_limit(rpm: Optional[int] = None) -> bool:
    limit = rpm if rpm is not None else int(os.environ.get("CANDLE_CHAT_RPM", "20"))
    if limit <= 0:
        return True
    now = time.time()
    with _RPM_LOCK:
        while _CALL_TIMESTAMPS and now - _CALL_TIMESTAMPS[0] > 60.0:
            _CALL_TIMESTAMPS.popleft()
        if len(_CALL_TIMESTAMPS) >= limit:
            return False
        _CALL_TIMESTAMPS.append(now)
        return True


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit timestamps (mainly for tests)."""
    with _RPM_LOCK:
        _CALL_TIMESTAMPS.clear()


def generate(
    system: str,
    user: str,
    temperature: float = 0.25,
    max_tokens: int = 2048,
    timeout: int = 25,
    deadline_s: float = 40.0,
    enforce_rate_limit: bool = True,
) -> str:
    """Generate text via Gemini REST API with bounded retries, deadline, and safe errors."""
    key = api_key()
    if not key:
        raise LLMError("no_key", "GEMINI_API_KEY is not configured.")

    if enforce_rate_limit and not _consume_rate_limit():
        raise LLMError("rate_limited", "Local RPM quota reached.")

    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }

    start_t = time.monotonic()
    last_code = "model_unavailable"
    last_detail = "All candidate Gemini models failed."

    for model in candidate_models():
        tokens = max_tokens
        for attempt in range(2):
            elapsed = time.monotonic() - start_t
            remaining = deadline_s - elapsed
            if remaining <= 1.0:
                raise LLMError("timeout", "Total Gemini request deadline exceeded.")

            req_timeout = min(float(timeout), remaining)
            body["generationConfig"]["maxOutputTokens"] = tokens
            try:
                r = requests.post(
                    f"{BASE}/models/{model}:generateContent",
                    json=body,
                    headers={"x-goog-api-key": key},
                    timeout=req_timeout,
                )
            except requests.Timeout:
                last_code, last_detail = "timeout", f"{model}: request timed out"
                break
            except requests.RequestException as exc:
                # Never expose full request URL/headers in errors
                last_code, last_detail = "network", f"{model}: {type(exc).__name__}"
                break

            if r.status_code == 200:
                try:
                    data = r.json()
                    cand = data["candidates"][0]
                    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])).strip()
                    finish = cand.get("finishReason", "")
                except (KeyError, IndexError, ValueError, TypeError):
                    last_code, last_detail = "invalid_response", f"{model}: malformed JSON payload"
                    break

                if finish == "MAX_TOKENS" and attempt == 0:
                    tokens *= 2
                    continue
                if text:
                    return text
                last_code, last_detail = "empty_response", f"{model}: empty text"
                break

            if r.status_code in (400, 401, 403) and "api key" in r.text.lower():
                raise LLMError("bad_key", "Gemini API key rejected.")
            if r.status_code == 429:
                last_code, last_detail = "rate_limited", f"{model}: HTTP 429"
                if attempt == 0 and (deadline_s - (time.monotonic() - start_t)) > 3.0:
                    time.sleep(0.5)
                    continue
                break
            if r.status_code in (500, 502, 503, 504):
                last_code, last_detail = "network", f"{model}: HTTP {r.status_code}"
                if attempt == 0 and (deadline_s - (time.monotonic() - start_t)) > 3.0:
                    time.sleep(0.4)
                    continue
                break
            if r.status_code == 404:
                last_code, last_detail = "model_unavailable", f"{model}: HTTP 404"
                break

            last_code, last_detail = "invalid_response", f"{model}: HTTP {r.status_code}"
            break

    raise LLMError(last_code, last_detail)
