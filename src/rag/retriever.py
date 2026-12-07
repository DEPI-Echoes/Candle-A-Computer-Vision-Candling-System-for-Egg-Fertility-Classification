"""Backward-compatible Retriever facade over Hybrid RAG and BM25 baseline."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.rag.hybrid_search import BM25Index, HybridSearchEngine, TOPIC_WEIGHT, tokenize
from src.rag.index_manager import (
    CURATED_DIR,
    EMBEDDINGS_PATH,
    LEGACY_INDEX_PATH,
    META_PATH,
    IndexManager,
    load_base_chunks,
)


class BM25Retriever:
    """Pure BM25 retriever retained for baseline comparisons and lightweight tests."""

    def __init__(self, index_path: Path = LEGACY_INDEX_PATH, k1: float = 1.5, b: float = 0.75):
        self.chunks: List[Dict[str, Any]] = load_base_chunks(index_path, CURATED_DIR)
        self.bm25 = BM25Index(self.chunks, k1=k1, b=b)

    @property
    def ready(self) -> bool:
        return len(self.chunks) > 0

    def search(
        self,
        query: str,
        k: int = 5,
        max_per_source: int = 2,
        allow_freshness: bool = True,
    ) -> List[Dict[str, Any]]:
        if not self.ready or not query or not query.strip():
            return []
        import numpy as np
        from collections import Counter

        scores = self.bm25.score_all(query)
        weights = [TOPIC_WEIGHT.get(c.get("topic", "other"), 1.0) for c in self.chunks]
        scores = scores * np.array(weights, dtype=np.float32)
        if not allow_freshness:
            mask = np.array([c.get("topic") != "freshness" for c in self.chunks], dtype=bool)
            scores = np.where(mask, scores, 0.0)

        out: List[Dict[str, Any]] = []
        per_source: Counter = Counter()
        for idx in np.argsort(-scores):
            if scores[idx] <= 0 or len(out) >= k:
                break
            src = self.chunks[idx]["source"]
            if per_source[src] >= max_per_source:
                continue
            per_source[src] += 1
            out.append({**self.chunks[idx], "score": float(scores[idx]), "retrieval_mode": "bm25_only"})
        return out


class Retriever:
    """Hybrid multilingual retriever (E5 + bilingual BM25 via RRF) with safe BM25 fallback."""

    def __init__(
        self,
        index_path: Path = LEGACY_INDEX_PATH,
        curated_dir: Path = CURATED_DIR,
        embeddings_path: Path = EMBEDDINGS_PATH,
        meta_path: Path = META_PATH,
        allow_build: bool = True,
    ):
        self.manager = IndexManager(
            legacy_index_path=index_path,
            curated_dir=curated_dir,
            embeddings_path=embeddings_path,
            meta_path=meta_path,
        )
        self.chunks, self.embeddings, self.index_status = self.manager.load_or_build(
            force_rebuild=False,
            allow_build=allow_build,
        )
        self.engine = HybridSearchEngine(self.chunks, self.embeddings)

    @property
    def ready(self) -> bool:
        return len(self.chunks) > 0

    @property
    def retrieval_mode(self) -> str:
        return self.engine.retrieval_mode

    def search(
        self,
        query: str,
        k: int = 5,
        max_per_source: int = 2,
        allow_freshness: bool = False,
        topics: Optional[Sequence[str]] = None,
        subtopics: Optional[Sequence[str]] = None,
        prefer_curated: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.engine.search(
            query=query,
            k=k,
            max_per_source=max_per_source,
            allow_freshness=allow_freshness,
            topics=topics,
            subtopics=subtopics,
            prefer_curated=prefer_curated,
        )


__all__ = ["Retriever", "BM25Retriever", "tokenize"]
