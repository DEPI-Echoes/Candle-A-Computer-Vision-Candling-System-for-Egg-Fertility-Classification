r"""Builds a clean deployment folder containing ONLY what the hosted app needs.

Run from the repo root (venv active):
    python deploy/build_space.py --target streamlit --out ..\candle-deploy      # Streamlit Community Cloud (free)
    python deploy/build_space.py --target space     --out ..\candle-space       # Hugging Face Docker Space (needs PRO now)

The folder is a separate little git repo you push to GitHub / Hugging Face (see DEPLOY.md).
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--target", choices=["streamlit", "space"], default="streamlit")
ap.add_argument("--out", type=Path, default=ROOT / "deploy_bundle", help="target folder (created if missing)")
args = ap.parse_args()
OUT = args.out.resolve()

SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "training_pipeline.py", "run_train.py", "evaluation", "tracking")
weights = ROOT / "weights" / "best.pt"
has_weights = weights.is_file()

OUT.mkdir(parents=True, exist_ok=True)
for item in OUT.iterdir():                      # empty the target but keep its .git history
    if item.name == ".git":
        continue
    shutil.rmtree(item) if item.is_dir() else item.unlink()

dirs = ["ui", ".streamlit", "knowledge", "src"] + (["api"] if args.target == "space" else [])
for d in dirs:
    shutil.copytree(ROOT / d, OUT / d, ignore=SKIP)
if has_weights:
    (OUT / "weights").mkdir()
    shutil.copy2(weights, OUT / "weights" / "best.pt")

app_req = ROOT / ("requirements-app.txt" if (ROOT / "requirements-app.txt").is_file() else "requirements.txt")

if args.target == "streamlit":
    # embedded mode: no FastAPI/uvicorn needed
    lines = [l for l in app_req.read_text().splitlines() if l.strip() and not l.startswith("#")
             and not any(k in l.lower() for k in ("fastapi", "uvicorn", "multipart"))]
    if has_weights:   # CPU-only PyTorch is much smaller than the default download
        lines = ["--extra-index-url https://download.pytorch.org/whl/cpu", "torch", "torchvision"] + lines + ["ultralytics>=8.3"]
        (OUT / "packages.txt").write_text("libgl1\nlibglib2.0-0\n")
    (OUT / "requirements.txt").write_text("\n".join(lines) + "\n")
    (OUT / "streamlit_app.py").write_text(
        '"""Entry point for Streamlit Community Cloud: runs the Candle website in embedded mode."""\n'
        "import os, runpy, sys\n"
        'os.environ["CANDLE_EMBEDDED"] = "1"\n'
        'sys.path.insert(0, "ui")\n'
        'runpy.run_path("ui/app.py", run_name="__main__")\n', encoding="utf-8")
    (OUT / "README.md").write_text("# Candle – AI candling for chicken-egg fertility (DEPI graduation project)\n", encoding="utf-8")
else:
    for f in ["Dockerfile", "start.sh", ".dockerignore", "requirements-model.txt"]:
        shutil.copy2(ROOT / f, OUT / f)
    shutil.copy2(app_req, OUT / "requirements.txt")
    (OUT / "README.md").write_text(
        "---\ntitle: Candle Egg Fertility Scanner\nemoji: 🥚\ncolorFrom: yellow\ncolorTo: red\nsdk: docker\n"
        "app_port: 7860\npinned: false\n---\n\nCandle: AI candling for chicken-egg fertility (DEPI graduation project).\n", encoding="utf-8")
    if has_weights:
        (OUT / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n")

print(f"Target: {args.target} | weights: {'included' if has_weights else 'NOT found -> DEMO (mock) mode'}")
print(f"Done -> {OUT}")
