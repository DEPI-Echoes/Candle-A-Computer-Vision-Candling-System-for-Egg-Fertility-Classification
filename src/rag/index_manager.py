"""Knowledge base & persistent embedding index manager.

Reuses existing research paper chunks from `knowledge/index.json.gz`, refreshes
curated markdown notes from `knowledge/curated/*.md`, normalizes metadata without
fabricating missing fields, and persists versioned E5 embeddings to
`knowledge/indexes/`.

Rebuild command:
    python -m src.rag.index_manager --rebuild
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import PROJECT_ROOT
from src.rag.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, get_embedder

CURATED_DIR = PROJECT_ROOT / "knowledge" / "curated"
LEGACY_INDEX_PATH = PROJECT_ROOT / "knowledge" / "index.json.gz"
INDEXES_DIR = PROJECT_ROOT / "knowledge" / "indexes"
EMBEDDINGS_PATH = INDEXES_DIR / "e5_small_embeddings.npz"
META_PATH = INDEXES_DIR / "e5_small_meta.json"
CACHE_VERSION = "v1"


def _stable_id(prefix: str, value: str, length: int = 12) -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def _infer_subtopic(text: str, title: str, topic: str, kind: str) -> str:
    combined = f"{title} {text[:350]}".lower()
    if topic == "freshness":
        return "freshness"
    if kind == "curated":
        if any(w in combined for w in ("dataset", "roboflow", "datasets_clean", "class mapping", "discrepancy")):
            return "dataset"
        if any(w in combined for w in ("architecture", "yolov8", "hybrid rag", "fastapi", "streamlit", "pipeline")):
            return "project_docs"
        if any(w in combined for w in ("confidence", "mock", "faq", "scope", "limits", "good scan")):
            return "faq_and_limits"
        if any(w in combined for w in ("infertility", "rooster", "breeder", "mating")):
            return "infertility_causes"
        if any(w in combined for w in ("mortality", "blood ring", "early embryonic")):
            return "mortality"
        if any(w in combined for w in ("incubation", "temperature", "humidity", "turning", "storage")):
            return "incubation"
        if any(w in combined for w in ("candl", "timeline", "by day", "fertile vs infertile")):
            return "candling"
        return "project_docs"

    if any(w in combined for w in ("blood ring", "mortality", "dead", "viability")):
        return "embryo_development"
    if any(w in combined for w in ("incubat", "hatch", "storage", "temperature", "humidity")):
        return "incubation"
    if any(w in combined for w in ("candl", "light", "image", "defect", "blood spot")):
        return "candling"
    if any(w in combined for w in ("fertility", "fertile", "infertile")):
        return "fertility"
    return "general"


def load_curated_chunks(curated_dir: Path = CURATED_DIR) -> List[Dict[str, Any]]:
    """Read curated markdown files from `knowledge/curated/*.md` split by '# ' headings."""
    chunks: List[Dict[str, Any]] = []
    if not Path(curated_dir).is_dir():
        return chunks
    for md in sorted(Path(curated_dir).glob("*.md")):
        raw = md.read_text(encoding="utf-8")
        for idx, block in enumerate(re.split(r"\n(?=# )", raw)):
            block = block.strip()
            if len(block) <= 40:
                continue
            title = block.splitlines()[0].lstrip("# ").strip()
            source = f"Candle knowledge base: {title}"
            chunks.append(
                {
                    "text": block,
                    "source": source,
                    "title": title,
                    "topic": "core",
                    "kind": "curated",
                    "source_file": md.name,
                    "chunk_idx": idx,
                }
            )
    return chunks


def normalize_chunk(raw: Dict[str, Any], order_idx: int) -> Dict[str, Any]:
    """Normalize chunk schema while never fabricating missing source metadata."""
    text = str(raw.get("text", "")).strip()
    source = str(raw.get("source", "Unknown source")).strip()
    kind = str(raw.get("kind", "paper")).strip()
    topic = str(raw.get("topic", "other")).strip()
    title = str(raw.get("title") or source.replace("Candle knowledge base: ", "")).strip()

    source_type = "project_doc" if kind == "curated" else "scientific_paper"
    source_id = str(raw.get("source_id") or _stable_id("src", f"{kind}:{source}", 10))
    chunk_id = str(raw.get("chunk_id") or _stable_id("chk", f"{source_id}:{order_idx}:{text[:120]}", 12))
    subtopic = str(raw.get("subtopic") or _infer_subtopic(text, title, topic, kind))

    return {
        "chunk_id": chunk_id,
        "source_id": source_id,
        "source": source,
        "title": title,
        "topic": topic,
        "subtopic": subtopic,
        "kind": kind,
        "source_type": source_type,
        "authors": raw.get("authors"),
        "year": raw.get("year"),
        "page": raw.get("page"),
        "doi_or_url": raw.get("doi_or_url"),
        "text": text,
    }


def load_base_chunks(
    legacy_index_path: Path = LEGACY_INDEX_PATH,
    curated_dir: Path = CURATED_DIR,
) -> List[Dict[str, Any]]:
    """Combine refreshed curated notes with preserved paper chunks from index.json.gz."""
    curated_raw = load_curated_chunks(curated_dir)
    paper_raw: List[Dict[str, Any]] = []
    legacy_path = Path(legacy_index_path)
    if legacy_path.is_file():
        with gzip.open(legacy_path, "rt", encoding="utf-8") as f:
            existing = json.load(f)
        for item in existing:
            if item.get("kind") != "curated":
                paper_raw.append(item)
            elif not curated_raw:
                paper_raw.append(item)

    combined_raw = curated_raw + paper_raw
    return [normalize_chunk(item, idx) for idx, item in enumerate(combined_raw) if item.get("text")]


def compute_content_hash(chunks: List[Dict[str, Any]], embedding_model: str) -> str:
    h = hashlib.sha256()
    h.update(f"{CACHE_VERSION}|{embedding_model}|{len(chunks)}|".encode("utf-8"))
    for c in chunks:
        h.update(f"{c['chunk_id']}|{c['topic']}|{len(c['text'])}|".encode("utf-8"))
    return h.hexdigest()


class IndexManager:
    """Loads, validates, and optionally rebuilds the hybrid knowledge & embedding index."""

    def __init__(
        self,
        legacy_index_path: Path = LEGACY_INDEX_PATH,
        curated_dir: Path = CURATED_DIR,
        embeddings_path: Path = EMBEDDINGS_PATH,
        meta_path: Path = META_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ):
        self.legacy_index_path = Path(legacy_index_path)
        self.curated_dir = Path(curated_dir)
        self.embeddings_path = Path(embeddings_path)
        self.meta_path = Path(meta_path)
        self.embedding_model = embedding_model

    def load_or_build(self, force_rebuild: bool = False, allow_build: bool = True) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray], str]:
        """Return (chunks, normalized_embeddings_or_None, status_message)."""
        chunks = load_base_chunks(self.legacy_index_path, self.curated_dir)
        if not chunks:
            return [], None, "empty_knowledge_base"

        expected_hash = compute_content_hash(chunks, self.embedding_model)

        if not force_rebuild and self.meta_path.is_file() and self.embeddings_path.is_file():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("cache_version") == CACHE_VERSION
                    and meta.get("embedding_model") == self.embedding_model
                    and meta.get("content_hash") == expected_hash
                    and meta.get("chunk_count") == len(chunks)
                ):
                    with np.load(self.embeddings_path) as data:
                        emb = np.asarray(data["embeddings"], dtype=np.float32)
                    if emb.shape[0] == len(chunks):
                        norms = np.linalg.norm(emb, axis=1, keepdims=True)
                        norms[norms == 0] = 1.0
                        emb = emb / norms
                        return meta["chunks"], emb, "cache_hit"
            except Exception:
                pass

        if not allow_build:
            return chunks, None, "cache_miss_no_build"

        embedder = get_embedder(self.embedding_model)
        if not embedder.available:
            return chunks, None, f"embeddings_unavailable:{embedder.error}"

        try:
            emb = embedder.encode_passages([c["text"] for c in chunks], batch_size=64)
            self._save_cache(chunks, emb, expected_hash)
            return chunks, emb, "rebuilt"
        except EmbeddingError as exc:
            return chunks, None, f"embedding_build_failed:{exc}"

    def _save_cache(self, chunks: List[Dict[str, Any]], emb: np.ndarray, content_hash: str) -> None:
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        # Store as float16 compressed to keep disk footprint ~1.4 MB; cast back to float32 on load
        np.savez_compressed(self.embeddings_path, embeddings=emb.astype(np.float16))
        meta = {
            "cache_version": CACHE_VERSION,
            "embedding_model": self.embedding_model,
            "content_hash": content_hash,
            "chunk_count": len(chunks),
            "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 else 0,
            "chunks": chunks,
        }
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or verify Candle Hybrid RAG embedding cache.")
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of the persistent embedding cache.")
    args = ap.parse_args()

    mgr = IndexManager()
    chunks, emb, status = mgr.load_or_build(force_rebuild=args.rebuild, allow_build=True)
    print(f"Status: {status}")
    print(f"Chunks: {len(chunks)}")
    if emb is not None:
        print(f"Embeddings shape: {emb.shape}, dtype: {emb.dtype}")
        print(f"Saved cache: {mgr.embeddings_path} ({mgr.embeddings_path.stat().st_size / 1e6:.2f} MB)")
    else:
        print("Embeddings not built; BM25 fallback mode active.")


if __name__ == "__main__":
    main()
