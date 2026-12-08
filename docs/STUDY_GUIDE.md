# Study guide

## Follow one scan through the code
1. `frontend/src/pages/ScanStudioPage.tsx` + `api/client.ts`: user picks a photo, it is sent to `/predict`.
2. `api/main.py`: loads the models once at start-up and receives the request.
3. `src/pipeline/service.py`: validates the image and builds the response.
4. `src/pipeline/inference.py`: the YOLO model returns the box and the class. **Most important file.**
5. `src/pipeline/decision_engine.py` + `src/explainability/image_quality.py`: accept, warn or reject.
6. `src/data/data_loader.py`: checks the annotations and writes the training YAML.

Chat: `src/rag/chatbot.py` -> `src/assistant/orchestrator.py` -> `intent_router.py` (what is asked) ->
`src/rag/hybrid_search.py` (BM25 + embeddings) or `src/tools/` (exact facts) -> `src/rag/llm.py` (Gemini).

## Likely questions
**Why annotate by hand?** The Kaggle download has class folders but no boxes, and YOLO detection needs both.

**How accurate is it?** Report the numbers from your own run on the Kaggle test set.

**Limitations (say them first):**
- Results on one photo style do not carry over automatically to another.
- The paper says commercial eggs were added to the infertile class, so egg source and fertility are mixed up.
- Egg colour alone separates the Kaggle classes very well, so a high score does not prove the model sees embryos.
- Confidence is a model score, not a calibrated probability.
