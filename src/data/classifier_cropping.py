import cv2
from pathlib import Path

# Resolve project root dynamically relative to this file
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRE_IMAGES_DIR = PROJECT_ROOT / "data" / "datasets_pre"
MERGED_LABELS_DIR = PROJECT_ROOT / "data" / "datasets_merged"
OUT_BASE = PROJECT_ROOT / "data" / "crops"

CLASS_NAMES = ["fertile", "infertile"]
PAD = 0.05

for split in ["train", "val", "test"]:
    img_dir = PRE_IMAGES_DIR / split / "images"
    lbl_dir = MERGED_LABELS_DIR / split / "labels"
    out_dir = OUT_BASE / split

    if not img_dir.exists() or not lbl_dir.exists():
        continue

    for c in CLASS_NAMES:
        (out_dir / c).mkdir(parents=True, exist_ok=True)

    count = 0
    for lbl in lbl_dir.glob("*.txt"):
        img_path = next(img_dir.glob(lbl.stem + ".*"), None)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]

        for i, line in enumerate(lbl.read_text().strip().splitlines()):
            cls, cx, cy, w, h = line.split()
            cls = int(cls)
            cx, cy, w, h = float(cx)*W, float(cy)*H, float(w)*W, float(h)*H
            w *= 1 + PAD; h *= 1 + PAD
            x1, y1 = max(int(cx - w/2), 0), max(int(cy - h/2), 0)
            x2, y2 = min(int(cx + w/2), W), min(int(cy + h/2), H)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            cv2.imwrite(str(out_dir / CLASS_NAMES[cls] / f"{lbl.stem}_{i}.jpg"), crop)
            count += 1

    print(f"[{split}] Cropped {count} images successfully.")

print(f"Output saved to: {OUT_BASE}")