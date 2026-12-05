"""Entry point (placeholder - real logic is added in a later step).

Run from the repo root with:  python -m src.run_train
The bootstrap below also makes `python src/run_train.py` work from any folder.
Always import project code as `from src.<package>.<module> import ...`.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import PROJECT_ROOT  # noqa: E402

if __name__ == "__main__":
    print(f"run_train placeholder - imports OK, PROJECT_ROOT={PROJECT_ROOT}")
