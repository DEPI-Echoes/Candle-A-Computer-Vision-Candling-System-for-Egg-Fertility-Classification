"""Multilingual Hybrid Search combining E5 dense vectors and bilingual BM25 via RRF."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.rag.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, get_embedder

EN_STOP = set(
    "the a an of and or to in on for with is are was were be been it this that as by at from which what how why "
    "do does can i my me you your we our not no if then than so such these those their there also may more most one two".split()
)
AR_STOP = set(
    "في من على الى عن مع هو هي هم هن هذا هذه ذلك تلك التي الذي الذين اللاتي ما ماذا لماذا كيف هل كل بعض غير "
    "او و ثم لكن ان كان كانت يكون تكون قد لم لن لا مش ايه اللي ده دي دول عشان علشان بس يعني لو".split()
)

TOPIC_WEIGHT = {
    "core": 1.40,
    "fertility": 1.05,
    "other": 0.85,
    "freshness": 0.70,
}

_AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0600-\u06FF]+")


def normalize_arabic(token: str) -> str:
    """Normalize common Arabic letter variants and strip common proclitic prefixes."""
    t = _AR_DIACRITICS.sub("", token)
    t = re.sub(r"[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if len(t) > len(prefix) + 2 and t.startswith(prefix):
            t = t[len(prefix) :]
            break
    return t


def tokenize(text: str) -> List[str]:
    """Bilingual English + Arabic tokenizer with stopword filtering."""
    out: List[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if "a" <= raw[0] <= "z" or raw[0].isdigit():
            if len(raw) > 1 and raw not in EN_STOP:
                out.append(raw)
        else:
            norm = normalize_arabic(raw)
            if len(norm) > 1 and norm not in AR_STOP:
                out.append(norm)
    return out


class BM25Index:
    """Pure BM25 lexical index over chunk texts and titles."""

    def __init__(self, chunks: Sequence[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.docs = [Counter(tokenize(f"{c.get('title', '')} {c.get('text', '')}")) for c in self.chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs] or [1], dtype=np.float32)
        self.avg = float(self.lens.mean()) if self.chunks else 1.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = max(len(self.docs), 1)
        self.idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score_all(self, query: str) -> np.ndarray:
        q = tokenize(query)
        scores = np.zeros(len(self.docs), dtype=np.float32)
        if not q or not self.docs:
            return scores
        for i, d in enumerate(self.docs):
            s = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * float(self.lens[i]) / self.avg)
            for t in q:
                f = d.get(t)
                if f:
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1.0) / (f + norm)
            scores[i] = s
        return scores


class HybridSearchEngine:
    """Combines normalized E5 dense similarity and BM25 using Reciprocal Rank Fusion."""

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: Optional[np.ndarray] = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        rrf_k: int = 60,
        sem_weight: float = 1.25,
        bm25_weight: float = 1.0,
        min_semantic_sim: float = 0.72,
    ):
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self.sem_weight = sem_weight
        self.bm25_weight = bm25_weight
        self.min_semantic_sim = min_semantic_sim
        self.bm25 = BM25Index(chunks)
        self.topic_weights = np.array([TOPIC_WEIGHT.get(c.get("topic", "other"), 1.0) for c in chunks], dtype=np.float32)

    @property
    def semantic_ready(self) -> bool:
        if self.embeddings is None or len(self.embeddings) != len(self.chunks) or not self.chunks:
            return False
        return get_embedder(self.embedding_model).available

    @property
    def retrieval_mode(self) -> str:
        return "hybrid" if self.semantic_ready else "bm25_fallback"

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
        if not self.chunks or not query or not query.strip():
            return []

        n = len(self.chunks)
        allowed = np.ones(n, dtype=bool)
        if not allow_freshness:
            allowed &= np.array([c.get("topic") != "freshness" for c in self.chunks], dtype=bool)
        if topics:
            tset = set(topics)
            allowed &= np.array([c.get("topic") in tset for c in self.chunks], dtype=bool)
        if subtopics:
            sset = set(subtopics)
            sub_mask = np.array([c.get("subtopic") in sset for c in self.chunks], dtype=bool)
            if sub_mask.any():
                allowed &= sub_mask

        if not allowed.any():
            return []

        bm25_scores = self.bm25.score_all(query)
        bm25_masked = np.where(allowed, bm25_scores, -1.0)
        bm25_order = [int(i) for i in np.argsort(-bm25_masked) if bm25_masked[i] > 0][: max(40, k * 8)]
        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        sem_scores: Optional[np.ndarray] = None
        sem_ranks: Dict[int, int] = {}
        mode = "bm25_fallback"

        if self.embeddings is not None and len(self.embeddings) == n:
            embedder = get_embedder(self.embedding_model)
            if embedder.available:
                try:
                    q_vec = embedder.encode_query(query)
                    sem_scores = self.embeddings @ q_vec
                    sem_masked = np.where(allowed, sem_scores, -1.0)
                    top_sem = [int(i) for i in np.argsort(-sem_masked) if sem_masked[i] >= self.min_semantic_sim][: max(40, k * 8)]
                    # If nothing cleared the absolute threshold, keep top few above a soft floor
                    if not top_sem:
                        top_sem = [int(i) for i in np.argsort(-sem_masked) if sem_masked[i] >= 0.65][: max(15, k * 3)]
                    sem_ranks = {idx: rank for rank, idx in enumerate(top_sem, start=1)}
                    mode = "hybrid"
                except EmbeddingError:
                    sem_scores = None
                    mode = "bm25_fallback"

        candidate_ids = set(bm25_ranks.keys()) | set(sem_ranks.keys())
        if not candidate_ids:
            return []

        scored: List[tuple[float, int]] = []
        for idx in candidate_ids:
            rrf = 0.0
            if idx in sem_ranks:
                rrf += self.sem_weight / (self.rrf_k + sem_ranks[idx])
            if idx in bm25_ranks:
                rrf += self.bm25_weight / (self.rrf_k + bm25_ranks[idx])
            boost = float(self.topic_weights[idx])
            if prefer_curated and self.chunks[idx].get("kind") == "curated":
                boost *= 1.25
            scored.append((rrf * boost, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        results: List[Dict[str, Any]] = []
        per_source: Counter = Counter()
        for final_score, idx in scored:
            if len(results) >= k:
                break
            chunk = self.chunks[idx]
            src_key = chunk.get("source_id") or chunk.get("source")
            if per_source[src_key] >= max_per_source:
                continue
            per_source[src_key] += 1
            results.append(
                {
                    **chunk,
                    "score": round(float(final_score), 6),
                    "bm25_score": round(float(bm25_scores[idx]), 4),
                    "semantic_score": round(float(sem_scores[idx]), 4) if sem_scores is not None else None,
                    "retrieval_mode": mode,
                }
            )
        return results
