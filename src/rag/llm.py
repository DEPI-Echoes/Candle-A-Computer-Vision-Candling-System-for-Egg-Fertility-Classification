"""Tiny Gemini client using plain HTTP (the `requests` library) - no extra SDK to install.

Gemini model names change often, so:
  * the model is set with GEMINI_MODEL in .env, and
  * if it fails we automatically try the models in FALLBACK_MODELS.
Run `python -m src.rag.check_gemini` to see which model your key can use.
"""
from __future__ import annotations

import os
from typing import List, Optional

import requests

BASE = "https://generativelanguage.googleapis.com/v1beta"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]


class LLMError(Exception):
    pass


def api_key() -> Optional[str]:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def candidate_models() -> List[str]:
    first = os.environ.get("GEMINI_MODEL")
    models = ([first] if first else []) + [m for m in FALLBACK_MODELS if m != first]
    return models


def generate(system: str, user: str, temperature: float = 0.3, max_tokens: int = 2048, timeout: int = 45) -> str:
    """Newer Gemini models 'think' before answering and that thinking counts toward maxOutputTokens,
    so the budget is generous and we retry once with double the budget if the answer got cut off."""
    key = api_key()
    if not key:
        raise LLMError("no_key")
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    last = "unknown error"
    for model in candidate_models():
        tokens = max_tokens
        for attempt in range(2):
            body["generationConfig"]["maxOutputTokens"] = tokens
            try:
                r = requests.post(f"{BASE}/models/{model}:generateContent", json=body,
                                  headers={"x-goog-api-key": key}, timeout=timeout)
            except requests.RequestException as exc:
                last = f"network: {exc}"
                break
            if r.status_code == 200:
                try:
                    cand = r.json()["candidates"][0]
                    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])).strip()
                    finish = cand.get("finishReason", "")
                except (KeyError, IndexError, ValueError):
                    last = f"{model}: unexpected response"
                    break
                if finish == "MAX_TOKENS" and attempt == 0:
                    tokens *= 2            # thinking used up the budget -> try again with more room
                    continue
                if text:
                    return text
                last = f"{model}: empty answer"
                break
            last = f"{model}: HTTP {r.status_code}"
            if r.status_code in (400, 401, 403) and "API key" in r.text:
                raise LLMError("bad_key")
            break                            # 404 / 429 / 503 ... -> try the next model
    raise LLMError(last)
