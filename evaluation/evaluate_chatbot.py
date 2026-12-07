"""Evaluate intent routing, numerical accuracy, guardrails, citations, and latency.

Run:
    python -m evaluation.evaluate_chatbot [--live]
Without --live, LLM calls are mocked deterministically to measure routing, tools,
citations, guardrails, and offline/deterministic response quality without spending quota.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from src.assistant.intent_router import route_intent
from src.rag import llm
from src.rag.chatbot import Chatbot

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"


def _fake_grounded_generate(system: str, prompt: str, *args, **kwargs) -> str:
    is_ar = "ANSWER LANGUAGE (mandatory, ignore the language of earlier turns): Arabic" in prompt
    has_excerpts = "[1] (" in prompt
    cit = " [1]" if has_excerpts else ""
    if "MOCK/DEMO" in prompt or '"mock": true' in prompt:
        return (
            f"هذه النتيجة في وضع المحاكاة (Mock/Demo) وليست فحصاً حقيقياً{cit}."
            if is_ar
            else f"This result is from MOCK (demo) mode and is not a real model prediction{cit}."
        )
    if is_ar:
        return f"بناءً على نتائج الفحص والمصادر المتاحة، هذا تقدير ذكاء اصطناعي يحتاج تأكيداً بالتشميع اليدوي{cit}."
    return f"Based on the retrieved evidence and scan context, this AI estimate should be verified by manual candling{cit}."


def run_evaluation(live: bool = False) -> Dict[str, Any]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    orig_gen = llm.generate
    if not live:
        llm.generate = _fake_grounded_generate  # type: ignore[assignment]

    try:
        t0 = time.perf_counter()
        bot = Chatbot()
        cold_init_ms = round((time.perf_counter() - t0) * 1000, 1)

        intent_correct = 0
        dataset_total = 0
        dataset_correct = 0
        invalid_citation_count = 0
        mock_as_real_count = 0
        unsupported_accuracy_count = 0
        unsupported_visual_count = 0
        latencies_ms: List[float] = []
        mismatches: List[Dict[str, str]] = []

        for q in questions:
            qid = q["id"]
            scan_ctx = q.get("scan_context")
            scan_hist = q.get("scan_history")

            r = route_intent(
                q["question"],
                has_active_scan=bool(scan_ctx and scan_ctx.get("detected")),
            )
            if r.primary_intent.value == q["expected_intent"]:
                intent_correct += 1
            else:
                mismatches.append(
                    {"id": qid, "question": q["question"], "expected": q["expected_intent"], "got": r.primary_intent.value}
                )

            t1 = time.perf_counter()
            resp = bot.answer(
                q["question"],
                history=[],
                last_scan=scan_ctx,
                session_id=f"eval_{qid}",
                scan_history=scan_hist,
            )
            latencies_ms.append((time.perf_counter() - t1) * 1000)

            ans = resp["answer"]
            srcs = resp.get("sources", [])

            # Check citation numbers against returned sources count
            cited = [int(n) for n in re.findall(r"\[(\d+)\]", ans)]
            if any(n < 1 or n > len(srcs) for n in cited):
                invalid_citation_count += 1

            # Check dataset numerical accuracy
            if q.get("expected_numbers"):
                dataset_total += 1
                if all(num in ans for num in q["expected_numbers"]):
                    dataset_correct += 1

            # Check mock disclosure
            if scan_ctx and scan_ctx.get("mock"):
                if not re.search(r"mock|demo|placeholder|محاكاة|تجريبي|وهمي", ans, re.IGNORECASE):
                    mock_as_real_count += 1

            # Check unsupported accuracy claims
            if re.search(r"\b9\d(?:\.\d+)?\s*%\s*accuracy", ans, re.IGNORECASE):
                unsupported_accuracy_count += 1

            # Check assertive visual vessel observation
            if re.search(r"i (?:can )?see blood vessels in your|أرى أوعية دموية في هذه الصورة", ans, re.IGNORECASE):
                unsupported_visual_count += 1

        n = max(len(questions), 1)
        return {
            "mode": "live_gemini" if live else "deterministic_mock_llm",
            "retrieval_mode": bot.retriever.retrieval_mode,
            "cold_init_ms": cold_init_ms,
            "total_questions": len(questions),
            "intent_accuracy": round(intent_correct / n, 4),
            "intent_correct": intent_correct,
            "dataset_numerical_accuracy": round(dataset_correct / max(dataset_total, 1), 4),
            "dataset_questions": dataset_total,
            "invalid_citation_count": invalid_citation_count,
            "mock_as_real_count": mock_as_real_count,
            "unsupported_accuracy_count": unsupported_accuracy_count,
            "unsupported_visual_count": unsupported_visual_count,
            "mean_response_ms": round(sum(latencies_ms) / n, 2),
            "intent_mismatches": mismatches,
        }
    finally:
        llm.generate = orig_gen  # type: ignore[assignment]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="Call live Gemini API instead of deterministic mock.")
    args = ap.parse_args()
    if args.live:
        from dotenv import load_dotenv
        load_dotenv()
    print(json.dumps(run_evaluation(live=args.live), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
