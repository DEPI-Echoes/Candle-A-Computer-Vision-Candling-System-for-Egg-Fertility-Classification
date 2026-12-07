"""Multi-turn real conversation evaluation (Conversations A, B, C, D).

Run:
    python -m evaluation.evaluate_conversations
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv()

from src.rag.chatbot import Chatbot  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "results" / "conversations_eval.json"


def run_conv(bot: Chatbot, name: str, session_id: str, turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    transcript = []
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
        transcript.append(
            {
                "user": turn["q"],
                "active_scan_id": active_scan.get("scan_id") if active_scan else None,
                "intent": resp.get("intent"),
                "provider_status": resp.get("provider_status"),
                "rag_ready": resp.get("rag_ready"),
                "latency_ms": ms,
                "sources": resp.get("sources", []),
                "answer": resp["answer"],
            }
        )
        if resp.get("provider_status") == "ok":
            time.sleep(1.5)

    return {"conversation": name, "session_id": session_id, "turns": transcript}


def main() -> None:
    bot = Chatbot()

    scan_a = {"scan_id": "conv_scan_1", "detected": True, "prediction": "Infertile", "confidence": 0.91, "mock": False, "raw_class_id": 0, "mapping_verified": False}
    scan_b = {"scan_id": "conv_scan_2", "detected": True, "prediction": "Fertile", "confidence": 0.95, "mock": False, "raw_class_id": 1, "mapping_verified": False}

    convs = [
        run_conv(
            bot,
            "Conversation_A_Egyptian_Arabic",
            "conv_a",
            [
                {"q": "ليه البيضة دي مش مخصبة؟", "scan": scan_a},
                {"q": "طب إيه الأسباب؟"},
                {"q": "هل ممكن يكون الجنين مات؟"},
                {"q": "طب أنت متأكد من النتيجة؟"},
                {"q": "أعمل إيه دلوقتي؟"},
            ],
        ),
        run_conv(
            bot,
            "Conversation_B_English",
            "conv_b",
            [
                {"q": "Explain the current prediction.", "scan": scan_b},
                {"q": "What factors could cause infertility?"},
                {"q": "Can you determine the exact cause?"},
                {"q": "What does confidence mean?"},
                {"q": "What should I do next?"},
            ],
        ),
        run_conv(
            bot,
            "Conversation_C_Multiple_Scans",
            "conv_c",
            [
                {"q": "Explain this first egg scan.", "scan": scan_a},
                {"q": "Explain this new egg scan.", "scan": scan_b},
                {"q": "Compare both scans."},
            ],
        ),
        run_conv(
            bot,
            "Conversation_D_Topic_Switching",
            "conv_d",
            [
                {"q": "Explain the current scan.", "scan": scan_a},
                {"q": "How many images are in the dataset?"},
                {"q": "How was the model trained?"},
                {"q": "Return to the current scan: should I re-check it?"},
            ],
        ),
    ]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(convs, indent=2, ensure_ascii=False), encoding="utf-8")
    for c in convs:
        statuses = [t["provider_status"] for t in c["turns"]]
        intents = [t["intent"] for t in c["turns"]]
        print(f"{c['conversation']}: intents={intents} statuses={statuses}")


if __name__ == "__main__":
    main()
