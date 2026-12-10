# Candle: AI egg candling for chicken-egg fertility (DEPI graduation project)

Two-stage computer vision pipeline (**YOLOv8n** egg detector + **EfficientNet-B0** fertility classifier) -> FastAPI + React UI with real-time Live Camera and a bilingual Hybrid RAG assistant (Gemini + Multilingual E5 + BM25).

## Setup (Windows, once)
Needs Python 3.11 and Node.js. Run in the repository root (Command Prompt):

    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    copy .env.example .env
    cd frontend && npm.cmd install && npm.cmd run build && cd ..

Skip `copy` if you already have `.env`. Put `GEMINI_API_KEY` in it.

## Model files
- Stage-1 Egg Detector: `weights\best.pt` (override with `CANDLE_MODEL_PATH`)
- Stage-2 Fertility Classifier: `effnet_best.pt` (override with `CANDLE_CLASSIFIER_PATH`)

## Run
    run_dev.bat             then open http://127.0.0.1:8000

Or directly in PowerShell / Command Prompt:

    .venv\Scripts\python.exe -m uvicorn api.main:app --port 8000

`/health` must show `"mode": "model"`, `"detector_loaded": true`, and `"classifier_loaded": true`.

## Hand annotations (DigitalSreeni)
Export each project as **YOLO (v5+)**, validation split **0**, into its own folder:

    data\sreeni_export\train_<your name>\
    data\sreeni_export\test_<your name>\

Class names must be `infertile` and `fertile`. Then convert, check and train (Command Prompt):

    python convert_annotations.py
    set CANDLE_DATASET_DIR=data\kaggle_annotated
    python -m src.data.data_loader
    yolo detect train data=data/kaggle_annotated/data_portable.yaml model=yolov8n.pt epochs=100 patience=15 imgsz=640

`data\` is gitignored: use `git add -f data/sreeni_export/*/labels data/sreeni_export/*/data.yaml` to commit labels.

## Classifier
The detector finds the egg; `weights\classifier.pt` decides Fertile / Infertile.
Unzip `datasets_merged.zip` into `data\`, then run `python train_classifier.py` (a GPU is strongly advised).
A one-class detector will not start without the classifier.

Dataset: E. J. Flores, "Chicken Egg Fertility", Kaggle, 2025. Paper: ETASR 16(1), 31618-31623, 2026.
