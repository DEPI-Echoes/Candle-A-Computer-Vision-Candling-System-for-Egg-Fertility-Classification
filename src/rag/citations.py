"""Citation formatting, validation, deduplication, and source mapping."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def format_excerpts(hits: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks as numbered excerpts labeled with source_type and title."""
    if not hits:
        return "(no excerpts found)"
    blocks: List[str] = []
    for i, hit in enumerate(hits, start=1):
        stype = "Project Doc" if hit.get("source_type") == "project_doc" else "Research Paper"
        title = hit.get("title") or hit.get("source") or "Unknown source"
        meta_bits = [stype, title]
        if hit.get("year"):
            meta_bits.append(str(hit["year"]))
        if hit.get("page") is not None:
            meta_bits.append(f"p.{hit['page']}")
        header = " | ".join(meta_bits)
        blocks.append(f"[{i}] ({header})\n{hit.get('text', '').strip()}")
    return "\n\n".join(blocks)


def _expand_multi_citations(text: str) -> str:
    """Normalize grouped citations like `[1, 3]` or `[1، 3]` into `[1], [3]`."""
    def _sub(match: re.Match) -> str:
        nums = re.findall(r"\d+", match.group(0))
        return ", ".join(f"[{n}]" for n in nums)

    return re.sub(r"\[\s*\d+(?:\s*[,،]\s*\d+)+\s*\]", _sub, text)


def validate_and_renumber_citations(
    answer_text: str,
    hits: List[Dict[str, Any]],
) -> Tuple[str, List[str], List[Dict[str, Any]], List[str]]:
    """Validate `[n]` citations in `answer_text` against `hits`.

    - Removes invalid citation numbers (0, negative, or > len(hits)).
    - Deduplicates repeated research sources so multiple chunks from the same
      paper share one clean citation number.
    - Renumbers cited sources sequentially [1], [2], ...
    - Returns: (cleaned_text, sources_str_list, structured_sources, warnings)
    """
    warnings: List[str] = []
    normalized = _expand_multi_citations(answer_text)
    if not hits:
        cleaned = re.sub(r"\s*\[\d+\]", "", normalized).strip()
        if cleaned != normalized.strip():
            warnings.append("stripped_invalid_citations_no_hits")
        return cleaned, [], [], warnings

    raw_nums = [int(m) for m in re.findall(r"\[(\d+)\]", normalized)]
    invalid_nums = [n for n in raw_nums if n < 1 or n > len(hits)]
    if invalid_nums:
        warnings.append(f"stripped_invalid_citation_ids:{sorted(set(invalid_nums))}")

    valid_in_order: List[int] = []
    for n in raw_nums:
        if 1 <= n <= len(hits) and n not in valid_in_order:
            valid_in_order.append(n)

    if not valid_in_order:
        # Remove any invalid markers, attach NO unrelated sources
        cleaned = re.sub(r"\s*\[(\d+)\]", "", normalized).strip()
        return cleaned, [], [], warnings

    # Deduplicate by source_id (or source name) while keeping first appearance order
    src_key_to_new_idx: Dict[str, int] = {}
    old_to_new_idx: Dict[int, int] = {}
    structured_sources: List[Dict[str, Any]] = []

    for old_idx in valid_in_order:
        hit = hits[old_idx - 1]
        src_key = str(hit.get("source_id") or hit.get("source"))
        if src_key not in src_key_to_new_idx:
            new_idx = len(structured_sources) + 1
            src_key_to_new_idx[src_key] = new_idx
            structured_sources.append(
                {
                    "index": new_idx,
                    "source_id": hit.get("source_id"),
                    "title": hit.get("title") or hit.get("source"),
                    "source": hit.get("source"),
                    "source_type": hit.get("source_type", "scientific_paper" if hit.get("kind") == "paper" else "project_doc"),
                    "topic": hit.get("topic"),
                    "chunk_id": hit.get("chunk_id"),
                    "authors": hit.get("authors"),
                    "year": hit.get("year"),
                    "page": hit.get("page"),
                    "doi_or_url": hit.get("doi_or_url"),
                }
            )
        old_to_new_idx[old_idx] = src_key_to_new_idx[src_key]

    def _replace(match: re.Match) -> str:
        n = int(match.group(1))
        if n in old_to_new_idx:
            return f"[{old_to_new_idx[n]}]"
        return ""

    cleaned = re.sub(r"\[(\d+)\]", _replace, normalized)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    sources_str = [f"[{s['index']}] {s['source']}" for s in structured_sources]
    return cleaned, sources_str, structured_sources, warnings
