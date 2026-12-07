"""Held-out retrieval benchmark: Original English-only BM25 vs Current Bilingual BM25 vs Hybrid RAG.

Run:
    python -m evaluation.evaluate_heldout_retrieval
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.rag.index_manager import CURATED_DIR, LEGACY_INDEX_PATH, load_base_chunks
from src.rag.retriever import BM25Retriever, Retriever

QUESTIONS_PATH = Path(__file__).resolve().parent / "heldout_questions.json"
OUT_PATH = Path(__file__).resolve().parent / "results" / "heldout_retrieval_eval.json"

OLD_STOP = set(
    "the a an of and or to in on for with is are was were be been it this that as by at from which what how why "
    "do does can i my me you your we our not no if then than so such these those their there also may more most one two".split()
)
OLD_WEIGHT = {"core": 1.6, "fertility": 1.0, "other": 0.8, "freshness": 0.55}


class OriginalEnglishBM25:
    """Reproduces the pre-rebuild English-only BM25 baseline."""

    def __init__(self):
        self.chunks = load_base_chunks(LEGACY_INDEX_PATH, CURATED_DIR)
        self.docs = [Counter(self._tok(c["text"])) for c in self.chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs] or [1], dtype=float)
        self.avg = float(self.lens.mean()) if self.chunks else 1.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = max(len(self.docs), 1)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.weights = np.array([OLD_WEIGHT.get(c["topic"], 1.0) for c in self.chunks])

    @staticmethod
    def _tok(text: str) -> List[str]:
        return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in OLD_STOP and len(t) > 1]

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        q = self._tok(query)
        if not q:
            return []
        scores = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            s = 0.0
            norm = 1.5 * (1 - 0.75 + 0.75 * self.lens[i] / self.avg)
            for t in q:
                f = d.get(t)
                if f:
                    s += self.idf.get(t, 0) * f * 2.5 / (f + norm)
            scores[i] = s
        scores = scores * self.weights
        out, per_src = [], Counter()
        for i in np.argsort(-scores):
            if scores[i] <= 0 or len(out) >= k:
                break
            src = self.chunks[i]["source"]
            if per_src[src] >= 2:
                continue
            per_src[src] += 1
            out.append({**self.chunks[i], "score": float(scores[i])})
        return out


def _is_relevant(hit: Dict[str, Any], q: Dict[str, Any]) -> bool:
    txt = f"{hit.get('title', '')} {hit.get('text', '')}".lower()
    topics = q.get("expected_topics") or []
    return (not topics or hit.get("topic") in topics) and any(kw.lower() in txt for kw in q["relevant_keywords"])


def score_system(name: str, fn, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
    h1 = h3 = h5 = 0
    mrr = 0.0
    leaks = 0
    lats: List[float] = []
    for q in questions:
        t0 = time.perf_counter()
        hits = fn(q["question"])
        lats.append((time.perf_counter() - t0) * 1000)
        leaks += sum(1 for h in hits if h.get("topic") == "freshness")
        rank = next((i for i, h in enumerate(hits[:5], 1) if _is_relevant(h, q)), None)
        if rank is not None:
            if rank <= 1:
                h1 += 1
            if rank <= 3:
                h3 += 1
            if rank <= 5:
                h5 += 1
            mrr += 1.0 / rank
    n = max(len(questions), 1)
    return {
        "system": name,
        "questions": len(questions),
        "hit_at_1": round(h1 / n, 4),
        "hit_at_3": round(h3 / n, 4),
        "hit_at_5": round(h5 / n, 4),
        "mrr": round(mrr / n, 4),
        "freshness_leaks": leaks,
        "mean_latency_ms": round(sum(lats) / n, 2),
    }


def main() -> None:
    qs = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    orig = OriginalEnglishBM25()
    bilingual_bm25 = BM25Retriever()
    hybrid = Retriever()
    if hybrid.ready:
        _ = hybrid.search("warmup", k=2)

    ar_qs = [q for q in qs if q["language"] == "ar"]
    en_qs = [q for q in qs if q["language"] == "en"]

    report = {
        "overall": [
            score_system("Original_English_BM25", lambda q: orig.search(q, k=5), qs),
            score_system("Current_Bilingual_BM25", lambda q: bilingual_bm25.search(q, k=5, allow_freshness=False), qs),
            score_system(f"Hybrid_RAG ({hybrid.retrieval_mode})", lambda q: hybrid.search(q, k=5, allow_freshness=False), qs),
        ],
        "arabic": [
            score_system("Original_English_BM25_AR", lambda q: orig.search(q, k=5), ar_qs),
            score_system("Current_Bilingual_BM25_AR", lambda q: bilingual_bm25.search(q, k=5, allow_freshness=False), ar_qs),
            score_system("Hybrid_RAG_AR", lambda q: hybrid.search(q, k=5, allow_freshness=False), ar_qs),
        ],
        "english": [
            score_system("Original_English_BM25_EN", lambda q: orig.search(q, k=5), en_qs),
            score_system("Current_Bilingual_BM25_EN", lambda q: bilingual_bm25.search(q, k=5, allow_freshness=False), en_qs),
            score_system("Hybrid_RAG_EN", lambda q: hybrid.search(q, k=5, allow_freshness=False), en_qs),
        ],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
