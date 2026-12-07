"""Compare BM25 baseline vs Multilingual Hybrid RAG on labeled evaluation questions.

Run:
    python -m evaluation.evaluate_retrieval
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from src.rag.retriever import BM25Retriever, Retriever

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


def _is_relevant(hit: Dict[str, Any], q: Dict[str, Any]) -> bool:
    text_l = f"{hit.get('title', '')} {hit.get('text', '')}".lower()
    topics = q.get("expected_topics") or []
    topic_ok = not topics or hit.get("topic") in topics
    kws = q.get("relevant_keywords") or []
    kw_ok = any(kw.lower() in text_l for kw in kws)
    return topic_ok and kw_ok


def evaluate_retriever(name: str, search_fn, questions: List[Dict[str, Any]], k: int = 5) -> Dict[str, Any]:
    hit1 = 0
    hit3 = 0
    hit5 = 0
    rr_sum = 0.0
    freshness_leaks = 0
    latencies_ms: List[float] = []

    for q in questions:
        t0 = time.perf_counter()
        hits = search_fn(q)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        if not q.get("allow_freshness", False):
            freshness_leaks += sum(1 for h in hits if h.get("topic") == "freshness")

        first_rank = None
        for rank, h in enumerate(hits[:k], start=1):
            if _is_relevant(h, q):
                first_rank = rank
                break

        if first_rank is not None:
            if first_rank <= 1:
                hit1 += 1
            if first_rank <= 3:
                hit3 += 1
            if first_rank <= 5:
                hit5 += 1
            rr_sum += 1.0 / first_rank

    n = max(len(questions), 1)
    return {
        "system": name,
        "evaluated_questions": len(questions),
        "hit_at_1": round(hit1 / n, 4),
        "hit_at_3": round(hit3 / n, 4),
        "hit_at_5": round(hit5 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "freshness_leaks": freshness_leaks,
        "mean_latency_ms": round(sum(latencies_ms) / n, 2),
        "p95_latency_ms": round(sorted(latencies_ms)[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))], 2),
    }


def main() -> None:
    all_q = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    ret_q = [q for q in all_q if q.get("relevant_keywords")]

    t0 = time.perf_counter()
    bm25 = BM25Retriever()
    bm25_load_ms = round((time.perf_counter() - t0) * 1000, 1)

    t1 = time.perf_counter()
    hybrid = Retriever()
    hybrid_load_ms = round((time.perf_counter() - t1) * 1000, 1)

    # Warm up embedding model once so query latency reflects warm serving
    if hybrid.ready:
        _ = hybrid.search("egg candling warmup", k=3)

    bm25_res = evaluate_retriever(
        "BM25_Baseline",
        lambda q: bm25.search(q["question"], k=5, allow_freshness=True),
        ret_q,
    )
    bm25_res["cold_load_ms"] = bm25_load_ms

    hybrid_res = evaluate_retriever(
        f"Hybrid_RAG ({hybrid.retrieval_mode})",
        lambda q: hybrid.search(q["question"], k=5, allow_freshness=q.get("allow_freshness", False)),
        ret_q,
    )
    hybrid_res["cold_load_ms"] = hybrid_load_ms

    ar_q = [q for q in ret_q if q.get("language") == "ar"]
    en_q = [q for q in ret_q if q.get("language") == "en"]
    bm25_ar = evaluate_retriever("BM25_Arabic", lambda q: bm25.search(q["question"], k=5, allow_freshness=True), ar_q)
    hyb_ar = evaluate_retriever("Hybrid_Arabic", lambda q: hybrid.search(q["question"], k=5, allow_freshness=False), ar_q)
    bm25_en = evaluate_retriever("BM25_English", lambda q: bm25.search(q["question"], k=5, allow_freshness=True), en_q)
    hyb_en = evaluate_retriever("Hybrid_English", lambda q: hybrid.search(q["question"], k=5, allow_freshness=False), en_q)

    report = {
        "overall": [bm25_res, hybrid_res],
        "arabic_subset": [bm25_ar, hyb_ar],
        "english_subset": [bm25_en, hyb_en],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
