# Candle – project documentation

Candle is a non-destructive computer-vision system that classifies **candled chicken eggs** as **Fertile** or **Infertile**
from an ordinary RGB camera, with a web app and a retrieval-augmented chatbot ("Candle Assistant").
It is a DEPI graduation project.

## Read in this order
| File | What it covers | Read it if you... |
|---|---|---|
| [AI_CONTEXT.md](AI_CONTEXT.md) | A paste-ready briefing + rules for AI coding assistants | use an AI assistant (paste it at the start of EVERY new AI session) |
| [01_PROJECT_OVERVIEW.md](01_PROJECT_OVERVIEW.md) | Goals, scope, domain knowledge, dataset facts and caveats, class-label decision, team tracks | are new to the project |
| [02_ARCHITECTURE.md](02_ARCHITECTURE.md) | Components, data flow, file map, API contract, configuration variables | touch any code |
| [03_RAG_GUIDE.md](03_RAG_GUIDE.md) | The chatbot in depth: how it works, how to change it, how to evaluate it, backlog | own the RAG / chatbot |
| [04_SETUP_RUN_TEST.md](04_SETUP_RUN_TEST.md) | Windows setup, running, tests, troubleshooting | are setting up a machine |
| [05_DEPLOYMENT.md](05_DEPLOYMENT.md) | Hosting options, what was verified, live-camera networking | publish the app |
| [06_DECISIONS_AND_KNOWN_ISSUES.md](06_DECISIONS_AND_KNOWN_ISSUES.md) | Why things are the way they are; open problems; what is NOT verified | want to avoid repeating mistakes |

## One-paragraph summary
A browser sends camera frames or images to the app. The **web layer** (Streamlit UI + FastAPI) runs the **YOLOv8n model**
(`weights/best.pt`) and returns an annotated image, the class, and a confidence. The **chatbot** answers questions by searching a
small **knowledge base** (12 hand-written notes + 39 research papers, 1,857 short passages) and asking **Gemini** to write a
cited answer that also knows the latest scan result. The app can run as two processes (local development) or as a single
Streamlit process ("embedded mode", used for free hosting).

## Documentation rules for contributors
- Keep these files in sync with the code. If you change behaviour, update the matching doc in the same commit.
- Mark anything you did not personally verify as **UNVERIFIED**.
- Never put secrets (API keys), research-paper PDFs, or private data in the repository.
