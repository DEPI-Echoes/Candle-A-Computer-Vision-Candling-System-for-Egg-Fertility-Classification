"""Local CPU embedding client using intfloat/multilingual-e5-small.

Loads the model once per process and generates L2-normalized embeddings with
E5 'query: ' and 'passage: ' prefixes. Degrades gracefully if unavailable.
"""
from __future__ import annotations

import os
import threading
from typing import Iterable, List, Optional

import numpy as np

DEFAULT_EMBEDDING_MODEL = os.environ.get("CANDLE_EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

_LOCK = threading.Lock()
_INSTANCES: dict[str, "E5Embedder"] = {}


class EmbeddingError(RuntimeError):
    """Raised when semantic embeddings cannot be initialized or computed."""


class E5Embedder:
    """Singleton-backed local CPU embedder for E5 multilingual models."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()
        self._error: Optional[str] = None

    @property
    def _disabled(self) -> bool:
        return os.environ.get("CANDLE_DISABLE_EMBEDDINGS", "0").strip().lower() in ("1", "true", "yes")

    @property
    def available(self) -> bool:
        if self._disabled:
            return False
        if self._model is not None:
            return True
        if self._error is not None:
            return False
        return self._ensure_loaded(raise_on_error=False)

    @property
    def error(self) -> Optional[str]:
        if self._disabled:
            return "disabled_by_env"
        return self._error

    def _ensure_loaded(self, raise_on_error: bool = True) -> bool:
        if self._disabled:
            if raise_on_error:
                raise EmbeddingError("Embeddings disabled via CANDLE_DISABLE_EMBEDDINGS.")
            return False
        if self._model is not None:
            return True
        with self._load_lock:
            if self._model is not None:
                return True
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device="cpu")
                self._error = None
                return True
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                if raise_on_error:
                    raise EmbeddingError(self._error) from exc
                return False

    def encode_passages(self, texts: Iterable[str], batch_size: int = 64) -> np.ndarray:
        """Encode passage texts with E5 'passage: ' prefix into normalized float32 matrix."""
        self._ensure_loaded(raise_on_error=True)
        items = [f"passage: {t.strip()}" for t in texts]
        if not items:
            return np.zeros((0, 384), dtype=np.float32)
        vecs = self._model.encode(
            items,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query with E5 'query: ' prefix into a normalized float32 vector."""
        self._ensure_loaded(raise_on_error=True)
        vec = self._model.encode(
            [f"query: {query.strip()}"],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vec[0], dtype=np.float32)


def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> E5Embedder:
    """Return a process-wide cached E5Embedder instance."""
    with _LOCK:
        if model_name not in _INSTANCES:
            _INSTANCES[model_name] = E5Embedder(model_name=model_name)
        return _INSTANCES[model_name]
