"""Run once:  python -m src.rag.check_gemini      (reads GEMINI_API_KEY from .env)"""
from dotenv import load_dotenv

load_dotenv()
import requests  # noqa: E402

from src.rag import llm  # noqa: E402

key = llm.api_key()
print("API key found:", bool(key))
if not key:
    raise SystemExit("Put GEMINI_API_KEY=... in the .env file in the repo root.")
r = requests.get(f"{llm.BASE}/models", headers={"x-goog-api-key": key}, params={"pageSize": 200}, timeout=20)
print("models.list HTTP", r.status_code)
if r.ok:
    names = [m["name"].split("/")[-1] for m in r.json().get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
    print("Models offered to your key:", ", ".join(n for n in names if "gemini" in n)[:600])
for m in llm.candidate_models():
    rr = requests.post(f"{llm.BASE}/models/{m}:generateContent", headers={"x-goog-api-key": key}, timeout=30,
                       json={"contents": [{"parts": [{"text": "Say OK"}]}]})
    print(f"{m:28s} -> HTTP {rr.status_code}", "WORKS" if rr.ok else rr.text[:120].replace("\n", " "))
print("\nPut a model that says WORKS in .env as  GEMINI_MODEL=<name>")
