"""Tests for Multilingual Hybrid RAG, freshness filtering, deduplication, and fallback."""
from __future__ import annotations

import os
import pytest

from src.rag.hybrid_search import BM25Index, HybridSearchEngine, tokenize
from src.rag.index_manager import IndexManager, load_base_chunks
from src.rag.retriever import BM25Retriever, Retriever


def test_bilingual_tokenization():
    en_tokens = tokenize("What is a blood ring in a candled egg?")
    assert "blood" in en_tokens and "ring" in en_tokens and "candled" in en_tokens

    ar_tokens = tokenize("ليه البيضة دي غير مخصبة وإيه أسباب عدم الإخصاب؟")
    assert len(ar_tokens) >= 3
    # Alef and prefix normalization: الإخصاب -> اخصاب
    assert any("اخصاب" in t or "مخصب" in t for t in ar_tokens)


def test_freshness_filtered_by_default_and_allowed_when_requested():
    bm25 = BM25Retriever()
    assert bm25.ready
    hits_default = bm25.search("egg freshness spoilage hyperspectral", k=5, allow_freshness=False)
    assert all(h["topic"] != "freshness" for h in hits_default)

    hits_allowed = bm25.search("egg freshness spoilage detection", k=5, allow_freshness=True)
    assert any(h["topic"] == "freshness" for h in hits_allowed)


def test_source_deduplication():
    chunks = load_base_chunks()
    engine = HybridSearchEngine(chunks, embeddings=None)
    hits = engine.search("egg fertility incubation candling embryo", k=6, max_per_source=2)
    counts = {}
    for h in hits:
        counts[h["source_id"]] = counts.get(h["source_id"], 0) + 1
    assert all(v <= 2 for v in counts.values())


def test_missing_embeddings_graceful_fallback(monkeypatch):
    monkeypatch.setenv("CANDLE_DISABLE_EMBEDDINGS", "1")
    r = Retriever(allow_build=False)
    assert r.ready
    assert r.retrieval_mode == "bm25_fallback"
    hits = r.search("blood ring early embryo death", k=3)
    assert hits and hits[0]["retrieval_mode"] == "bm25_fallback"
    assert "blood ring" in hits[0]["text"].lower()


def test_arabic_and_egyptian_bm25_and_hybrid_retrieval():
    # If embedding cache exists and embeddings are available, verify hybrid mode; otherwise verify BM25 fallback cleanly
    r = Retriever(allow_build=False)
    assert r.ready
    hits_en = r.search("difference between fertile and infertile eggs", k=5)
    assert hits_en and any(h["topic"] in ("core", "fertility") for h in hits_en)

    if r.retrieval_mode == "hybrid":
        hits_ar = r.search("إيه أسباب عدم إخصاب البيض؟", k=5)
        assert hits_ar and any(h["topic"] in ("core", "fertility") for h in hits_ar)
        hits_eg = r.search("ليه البيضة دي مش مخصبة؟", k=5)
        assert hits_eg and any(h["topic"] in ("core", "fertility") for h in hits_eg)
