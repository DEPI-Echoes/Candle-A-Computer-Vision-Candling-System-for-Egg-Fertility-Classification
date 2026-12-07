"""Build the search index from PDFs + curated notes.   Run (only when papers change):
    python -m src.rag.build_index --papers "C:/path/to/papers"
Output: knowledge/index.json.gz  (small file that ships with the app; PDFs never leave your PC)
Uses 'pdftotext' (poppler) if installed, otherwise the pure-Python 'pypdf' package (pip install pypdf).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = ROOT / "knowledge" / "curated"
INDEX_PATH = ROOT / "knowledge" / "index.json.gz"

SKIP_FILES = ("gemini-code",)                     # not a paper
FRESHNESS_WORDS = ("freshness", "fresh ", "spoil")
FERTILITY_WORDS = ("fertil", "embryo", "hatch", "viab", "incubat", "candl", "blood", "defect", "abnormal")
CHUNK_WORDS = 170
MAX_CHUNKS_PER_PAPER = 120   # stops one very long paper from dominating the search


def topic_of(title: str) -> str:
    t = title.lower()
    if any(w in t for w in FERTILITY_WORDS):
        return "fertility"
    if any(w in t for w in FRESHNESS_WORDS):
        return "freshness"
    return "other"


def pdf_text(path: Path) -> str:
    """Prefer poppler's pdftotext (best quality). If it is not installed (typical on Windows) use pure-Python pypdf."""
    try:
        out = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"], capture_output=True, text=True, timeout=120)
        return out.stdout
    except FileNotFoundError:
        from pypdf import PdfReader          # pip install pypdf
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)


def clean(text: str) -> str:
    text = text.replace("\x0c", "\n")
    text = re.sub(r"-\n(?=[a-z])", "", text)              # re-join hyphenated words
    text = re.sub(r"\n(?!\n)", " ", text)                 # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)
    # cut the reference list (last occurrence of a References heading in the final 40%)
    m = [x for x in re.finditer(r"\n\s*(references|bibliography)\s*\n", text, re.I)]
    cut = len(text) * 0.6
    for x in reversed(m):
        if x.start() > cut:
            text = text[: x.start()]
            break
    return text


def good_chunk(c: str) -> bool:
    letters = sum(ch.isalpha() for ch in c)
    return len(c) > 300 and letters / max(len(c), 1) > 0.7


def chunk_words(text: str, size: int = CHUNK_WORDS, overlap: int = 30):
    words = text.split()
    step = size - overlap
    for i in range(0, len(words), step):
        piece = " ".join(words[i : i + size])
        if good_chunk(piece):
            yield piece


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", type=Path, help="folder with the PDF papers")
    args = ap.parse_args()

    chunks = []
    for md in sorted(CURATED_DIR.glob("*.md")):                      # curated notes: split by '# ' headings
        for block in re.split(r"\n(?=# )", md.read_text(encoding="utf-8")):
            block = block.strip()
            if len(block) > 50:
                title = block.splitlines()[0].lstrip("# ").strip()
                chunks.append({"text": block, "source": f"Candle knowledge base: {title}", "topic": "core", "kind": "curated"})

    if args.papers:
        for pdf in sorted(args.papers.glob("*.pdf")) + sorted(args.papers.glob("*.PDF")):
            if any(s in pdf.name.lower() for s in SKIP_FILES):
                continue
            title = re.sub(r"\s+", " ", pdf.stem).strip()
            topic = topic_of(title)
            n = 0
            for c in chunk_words(clean(pdf_text(pdf))):
                if n >= MAX_CHUNKS_PER_PAPER:
                    break
                chunks.append({"text": c, "source": title, "topic": topic, "kind": "paper"})
                n += 1
            print(f"{n:4d} chunks  [{topic}]  {title[:80]}")

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(INDEX_PATH, "wt", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    print(f"\nSaved {len(chunks)} chunks -> {INDEX_PATH} ({INDEX_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
