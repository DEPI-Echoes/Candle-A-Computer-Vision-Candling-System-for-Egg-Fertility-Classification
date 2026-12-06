"""Keyword search over the knowledge base using BM25 (a classic, fast ranking formula).
No API, no vector database, no heavy libraries: it loads in about a second and runs offline.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

INDEX_PATH = Path(__file__).resolve().parents[2] / "knowledge" / "index.json.gz"
STOP = set("the a an of and or to in on for with is are was were be been it this that as by at from which what how why do does can i my me you your we our not no if then than so such these those their there also may more most one two".split())
# papers about these topics are out of scope for Phase 1, so they rank a bit lower
TOPIC_WEIGHT = {"core": 1.6, "fertility": 1.0, "other": 0.8, "freshness": 0.55}


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


class Retriever:
    def __init__(self, index_path: Path = INDEX_PATH, k1: float = 1.5, b: float = 0.75):
        self.chunks: List[dict] = []
        if Path(index_path).is_file():
            with gzip.open(index_path, "rt", encoding="utf-8") as f:
                self.chunks = json.load(f)
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c["text"])) for c in self.chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs] or [1], dtype=float)
        self.avg = float(self.lens.mean()) if len(self.chunks) else 1.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = max(len(self.docs), 1)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.weights = np.array([TOPIC_WEIGHT.get(c["topic"], 1.0) for c in self.chunks]) if self.chunks else np.array([])

    @property
    def ready(self) -> bool:
        return len(self.chunks) > 0

    def search(self, query: str, k: int = 5, max_per_source: int = 2) -> List[Dict]:
        q = tokenize(query)
        if not q or not self.ready:
            return []
        scores = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            for t in q:
                f = d.get(t)
                if f:
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + norm)
            scores[i] = s
        scores = scores * self.weights
        out, per_source = [], Counter()
        for i in np.argsort(-scores):
            if scores[i] <= 0 or len(out) >= k:
                break
            src = self.chunks[i]["source"]
            if per_source[src] >= max_per_source:
                continue
            per_source[src] += 1
            out.append({**self.chunks[i], "score": float(scores[i])})
        return out
