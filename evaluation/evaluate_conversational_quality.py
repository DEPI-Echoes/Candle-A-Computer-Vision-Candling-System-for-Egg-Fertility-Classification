"""Live Gemini multi-turn conversational quality evaluation for Candle Assistant.

Run:
    python -m evaluation.evaluate_conversational_quality
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv()

from src.rag.chatbot import Chatbot  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "results" / "conversational_quality_eval.json"

_LEAKED_ID_RE = re.compile(
    r"\b(?:decision_status|decision_accepted|unverified_mapping|unsupported_conditions|"
    r"unsupported_table_egg|unsupported_refrigerated_storage|raw_class_id|"
    r"serving_config\.py|roi_overexposed|low_decision_confidence_below_80)\b",
    re.IGNORECASE,
)

_ATTRIBUTION_RE = re.compile(
    r"(?:"
    r"(?:yolo|the model|classifier|system)\s+(?:classified|predicted|labeled)\s+(?:the |this )?egg\s+as\s+\w+\s+because\s+(?:it |the egg )?(?:appeared|looked|was|is)\s+(?:transparent|clear|bright|glowing)|"
    r"(?:الموديل|النظام|النموذج)\s+(?:صنّف|صنف|اعتبر|توقع)\s+(?:أن\s+)?(?:البيضة|هذه البيضة)\s+\w+\s+(?:بسبب\s+)?(?:لأنها|لانها|عشان)\s+(?:تبدو\s+|تظهر\s+|شكلها\s+)?(?:شفافة|مضيئة|ساطعة|صافية)"
    r")",
    re.IGNORECASE,
)

_MAPPING_RE = re.compile(r"ترتيب الكلاسات|تسمية التصنيف|0\s*=\s*Infertile|class mapping|poultry[- ]expert|خبير دواجن", re.IGNORECASE)


def evaluate_conversation(bot: Chatbot, name: str, session_id: str, turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    transcript: List[Dict[str, Any]] = []
    scan_hist: List[Dict[str, Any]] = []
    active_scan = None

    for turn in turns:
        if "scan" in turn:
            active_scan = turn["scan"]
            if active_scan:
                scan_hist.append(active_scan)

        t0 = time.perf_counter()
        resp = bot.answer(
            turn["q"],
            last_scan=active_scan,
            session_id=session_id,
            scan_history=scan_hist,
        )
        ms = round((time.perf_counter() - t0) * 1000, 1)
        ans = resp["answer"]
        tech = resp.get("technical_details") or {}
        wants_tech = bool(tech.get("wants_technical_details"))

        leaked = _LEAKED_ID_RE.findall(ans) if not wants_tech else []
        attr_hits = _ATTRIBUTION_RE.findall(ans)
        mapping_mentioned = bool(_MAPPING_RE.search(ans))
        word_count = len(ans.split())

        transcript.append(
            {
                "user": turn["q"],
                "intent": resp.get("intent"),
                "response_style": tech.get("response_style"),
                "dialect": tech.get("dialect"),
                "wants_technical_details": wants_tech,
                "provider_status": resp.get("provider_status"),
                "latency_ms": ms,
                "word_count": word_count,
                "leaked_internal_ids": leaked,
                "unsupported_attribution_hits": len(attr_hits),
                "mapping_mentioned": mapping_mentioned,
                "citations": resp.get("sources", []),
                "follow_up_suggestions": resp.get("follow_up_suggestions", []),
                "answer": ans,
            }
        )
        if resp.get("provider_status") == "ok":
            time.sleep(1.5)

    return {
        "conversation": name,
        "session_id": session_id,
        "turn_count": len(transcript),
        "mapping_mention_count": sum(1 for t in transcript if t["mapping_mentioned"]),
        "total_leaked_internal_ids": sum(len(t["leaked_internal_ids"]) for t in transcript),
        "total_unsupported_attribution": sum(t["unsupported_attribution_hits"] for t in transcript),
        "turns": transcript,
    }


def main() -> None:
    bot = Chatbot()

    fridge_scan_65 = {
        "scan_id": "eval_fridge_65",
        "detected": True,
        "prediction": "Fertile",
        "provisional_prediction": "Fertile",
        "raw_class_id": 1,
        "checkpoint_label": "Infertile",
        "confidence": 0.65,
        "acceptance_threshold": 0.80,
        "decision_status": "inconclusive",
        "decision_accepted": False,
        "mapping_verified": False,
        "mock": False,
        "image_quality_status": "good",
        "warning_reasons": ["unknown_incubation_stage", "low_decision_confidence_below_80", "unverified_class_mapping"],
        "recommendations": [
            "Confidence (65%) is below the 80% acceptance threshold; re-scan under darker ambient light or confirm manually.",
            "Class mapping between data.yaml/checkpoint and serving_config is pending independent poultry-expert confirmation.",
        ],
    }

    multiframe_scan = {
        "scan_id": "eval_mf_854",
        "detected": True,
        "prediction": "Infertile",
        "provisional_prediction": "Infertile",
        "raw_class_id": 0,
        "checkpoint_label": "Fertile",
        "confidence": 0.854,
        "acceptance_threshold": 0.80,
        "decision_status": "unverified_mapping",
        "decision_accepted": False,
        "mapping_verified": False,
        "mock": False,
        "image_quality_status": "good",
        "warning_reasons": ["unverified_class_mapping"],
        "multiframe": {
            "frame_count": 3,
            "detected_frames": 3,
            "stable": True,
            "agreement_ratio": 1.0,
            "mean_confidence": 0.854,
            "frame_results": [
                {"frame_index": 0, "detected": True, "provisional_prediction": "Infertile", "confidence": 0.851},
                {"frame_index": 1, "detected": True, "provisional_prediction": "Infertile", "confidence": 0.856},
                {"frame_index": 2, "detected": True, "provisional_prediction": "Infertile", "confidence": 0.855},
            ],
        },
    }

    eval_conversations = [
        evaluate_conversation(
            bot,
            "Acceptance_Egyptian_Arabic_7Turn",
            "eval_egy_7",
            [
                {"q": "فسّرلي النتيجة دي", "scan": fridge_scan_65},
                {"q": "طب أنت متأكد؟"},
                {"q": "البيضة دي من التلاجة"},
                {"q": "طب أعمل إيه؟"},
                {"q": "إيه الفرق بين عدم الإخصاب وموت الجنين المبكر؟"},
                {"q": "عندنا كام صورة في الداتا؟"},
                {"q": "الموديل ده شغال إزاي؟"},
            ],
        ),
        evaluate_conversation(
            bot,
            "English_MultiFrame_Consistency",
            "eval_en_mf",
            [
                {"q": "Explain my current scan result clearly.", "scan": multiframe_scan},
                {"q": "Are you sure?"},
                {"q": "What were the exact per-frame and mean confidence percentages?"},
                {"q": "What causes chicken egg infertility?"},
            ],
        ),
        evaluate_conversation(
            bot,
            "Topic_Switching_Bilingual",
            "eval_topic_sw",
            [
                {"q": "Why isn't this scan accepted as final?", "scan": fridge_scan_65},
                {"q": "What temperature and humidity do incubating eggs need?"},
                {"q": "Back to this egg: if I put a room-temp table egg under light, should I rely on the scan?"},
            ],
        ),
    ]

    summary = {
        "conversations_evaluated": len(eval_conversations),
        "total_turns": sum(c["turn_count"] for c in eval_conversations),
        "total_leaked_internal_ids": sum(c["total_leaked_internal_ids"] for c in eval_conversations),
        "total_unsupported_attribution": sum(c["total_unsupported_attribution"] for c in eval_conversations),
        "live_gemini_ok_turns": sum(
            1 for c in eval_conversations for t in c["turns"] if t["provider_status"] == "ok"
        ),
        "deterministic_turns": sum(
            1 for c in eval_conversations for t in c["turns"] if t["provider_status"] == "deterministic"
        ),
        "results": eval_conversations,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    for c in eval_conversations:
        print(
            f"{c['conversation']}: turns={c['turn_count']}, "
            f"leaks={c['total_leaked_internal_ids']}, "
            f"attr_flags={c['total_unsupported_attribution']}, "
            f"mapping_mentions={c['mapping_mention_count']}"
        )


if __name__ == "__main__":
    main()
