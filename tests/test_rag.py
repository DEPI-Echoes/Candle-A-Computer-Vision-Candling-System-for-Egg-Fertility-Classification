import os
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("GOOGLE_API_KEY", None)
from src.rag import llm
from src.rag.chatbot import Chatbot
from src.rag.retriever import Retriever


def test_retrieval_finds_relevant_text():
    r = Retriever()
    assert r.ready
    hits = r.search("what is a blood ring in a candled egg")
    assert hits and "blood ring" in hits[0]["text"].lower()
    hits = r.search("how does this system work YOLO Streamlit")
    assert any(h["kind"] == "curated" for h in hits)


def test_fallback_without_key():
    out = Chatbot().answer("What does an infertile egg look like when candled?", [], None)
    assert out["answer"] and out["rag_ready"] is False


def test_with_fake_llm(monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: "A clear egg glows evenly [1].")
    out = Chatbot().answer("What does an infertile egg look like?", [], {"detected": True, "prediction": "Infertile", "confidence": 0.9})
    assert out["rag_ready"] and out["sources"]


def test_gemini_client_parsing_and_model_fallback(monkeypatch):
    calls = []

    class R:
        def __init__(self, code, js=None, text=""):
            self.status_code, self._js, self.text, self.ok = code, js, text, code == 200
        def json(self): return self._js

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(url.split("models/")[1].split(":")[0])
        if len(calls) == 1:
            return R(404, text="model not found")                 # first model is gone -> must try next
        return R(200, {"candidates": [{"content": {"parts": [{"text": "Hello [1]"}]}}]})

    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate("sys", "hi") == "Hello [1]"
    assert len(calls) == 2 and calls[0] != calls[1]


def test_retry_when_answer_truncated(monkeypatch):
    seen = []

    class R:
        status_code, ok, text = 200, True, ""
        def __init__(self, finish, txt): self._j = {"candidates": [{"finishReason": finish, "content": {"parts": [{"text": txt}]}}]}
        def json(self): return self._j

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.append(json["generationConfig"]["maxOutputTokens"])
        return R("MAX_TOKENS", "It usually means that an") if len(seen) == 1 else R("STOP", "Full answer.")

    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setattr(llm.requests, "post", fake_post)
    assert llm.generate("s", "u") == "Full answer."
    assert seen[1] == 2 * seen[0]


def test_answer_language_follows_latest_message(monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "generate", lambda system, prompt, *a, **k: (seen.append(prompt) or "ok [1]"))
    bot = Chatbot()
    hist = [{"role": "user", "content": "ايه انسب درجة حرارة؟"}, {"role": "assistant", "content": "الجواب بالعربي"}]
    bot.answer("what is a blood ring?", hist, None)            # English question after Arabic history
    bot.answer("يعني ايه حلقة الدم؟", [], None)
    answers = [x for x in seen if "ANSWER LANGUAGE" in x]            # skip the separate query-rewrite calls
    assert "(mandatory, ignore the language of earlier turns): English" in answers[0]
    assert "(mandatory, ignore the language of earlier turns): Arabic" in answers[1]
