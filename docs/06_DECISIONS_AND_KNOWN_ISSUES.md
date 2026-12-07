# 06 – Decisions, known issues, history

## Decisions (and why)
| Decision | Reason |
|---|---|
| Streamlit + FastAPI (+ embedded mode) | Fast to build; API for clean separation; embedded mode for free hosting |
| Stretch-resize to 640x640 at inference | The training images were stretched, not letterboxed |
| BM25 keyword search, no vector DB | ~2k chunks; zero install risk; offline; a single file. Embeddings optional later (file-based) |
| Gemini via plain REST (`requests`) | No SDK to install; easy to debug |
| Model-name fallback list + configurable `GEMINI_MODEL` | Gemini model names/availability changed several times during the project |
| Mock detector | UI development never blocked by missing weights |
| Brightness (dark-pixel) check before the model | The model was never trained on non-egg images and cannot reject them (white page → "Fertile 68%") |
| Class names live in `src/config.py`; the web app guards them | Dataset YAML order is wrong (see 01 §6); one source of truth, loud failure instead of silently flipped labels |
| Live inference in a background thread + vote smoothing | Model (~100 ms CPU) is slower than video (30 fps); avoids label flicker |
| Live mode always loads the model in the Streamlit process | No HTTP call per frame |
| Global chat rate limit (20/min) | Public site, free API quota |
| Index ships in the repo (0.6 MB) | Hosting must work without access to the PDFs |
| `requirements-app.txt` instead of `requirements.txt` | Do not overwrite the training side's file |

## Open issues / risks
1. **Dataset leakage and possible label noise** → no trustworthy accuracy yet. Re-split by base file name/egg, retrain, re-evaluate.
2. **Class-name mapping not independently confirmed** by a poultry expert (visual evidence only).
3. **Confidence is not a calibrated probability.** The UI shows "Confidence" with an "AI estimate" disclaimer.
4. **False positives on non-egg dim images** can still pass the brightness check.
5. **Curated chatbot facts unverified** against the papers (03 §4.3).
6. **No chatbot evaluation set** (03 §5).
7. **Hosting unverified** (05 §6); Hugging Face free Docker may be unavailable.
8. README of the original repo still says "Freshness classification" in places (old version); fix later.
9. The mock mode label is shown only as small text on results ("Placeholder prediction"); do not present mock output as real results.
10. (Resolved) `src/config.py` had two conflicting blocks (old class order, two dataset folders, `RUNS_DIR` defined twice); merged into one file. Still open: the dataset's own `data.yaml` has the wrong name order - train from the generated portable YAML.

## Things that went wrong before (do not repeat)
- A launcher script forced `CANDLE_MOCK=1`, so the team saw "DEMO mode" results while believing the real model was running. Check the sidebar.
- Gemini answers were truncated because newer models spend output tokens on hidden "thinking"; fixed with larger budget + retry.
- English questions got Arabic answers after an Arabic turn (the LLM followed the history). Fixed by computing the answer language in code and passing `ANSWER LANGUAGE` in the prompt.
- A first build assumed Hugging Face Docker Spaces were free; they are not for new accounts.
- Overwriting an existing `requirements.txt` can delete another track's dependencies.
