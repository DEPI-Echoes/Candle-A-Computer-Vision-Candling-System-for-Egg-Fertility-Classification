# Candle: AI egg candling for chicken-egg fertility (DEPI graduation project)

Photo -> **YOLOv8n** finds the egg and says Fertile / Infertile -> React UI.
A bilingual RAG assistant (Gemini) answers questions about candling and the project.

## Setup (Windows, once)
Needs Python 3.11 and Node.js. Run in the repository root (Command Prompt):

    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    copy .env.example .env
    cd frontend && npm.cmd install && npm.cmd run build && cd ..

Skip `copy` if you already have `.env`. Put `GEMINI_API_KEY` in it.

## Model file (not in git: share it by Drive)
    weights\best.pt

## Run
    run_dev.bat             then open http://127.0.0.1:8000

`/health` must show `"mode": "model"`.

## Hand annotations (bounding boxes)
    data\kaggle_annotated\train\images\   train\labels\
    data\kaggle_annotated\val\images\     val\labels\
    data\kaggle_annotated\test\images\    test\labels\

Each image has a `.txt` with the same name. Class 0 = infertile, 1 = fertile.
`test` is the Kaggle test folder; `val` is about 15% taken from Kaggle train.

Check the folders, then train (Command Prompt):

    set CANDLE_DATASET_DIR=data\kaggle_annotated
    python -m src.data.data_loader
    yolo detect train data=data/kaggle_annotated/data_portable.yaml model=yolov8n.pt epochs=100 patience=15 imgsz=640

`data\` is gitignored: use `git add -f data/kaggle_annotated` to commit it.

Dataset: E. J. Flores, "Chicken Egg Fertility", Kaggle, 2025. Paper: ETASR 16(1), 31618-31623, 2026.
