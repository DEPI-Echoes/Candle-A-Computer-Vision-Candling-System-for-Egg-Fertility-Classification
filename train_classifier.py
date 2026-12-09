"""Train the Fertile / Infertile classifier on egg crops cut from the merged detection dataset.

Input :  data/datasets_merged/{train,val,test}/{images,labels}   (label: class x y w h)
Output:  weights/classifier.pt
Run   :  python train_classifier.py          (add a number to change the epochs)
"""
import shutil
import sys
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "datasets_merged"
CROPS = ROOT / "data" / "classifier_crops"    # rebuilt on every run
CLASSES = ("infertile", "fertile")            # label ids 0 and 1


def make_crops():
    """Cut every labelled egg out of its photo and sort the crops into one folder per class."""
    shutil.rmtree(CROPS, ignore_errors=True)
    for split in ("train", "val", "test"):
        for name in CLASSES:
            (CROPS / split / name).mkdir(parents=True)
        for path in sorted((SOURCE / split / "images").iterdir()):
            image = Image.open(path).convert("RGB")
            width, height = image.size
            label = SOURCE / split / "labels" / (path.stem + ".txt")
            for i, line in enumerate(label.read_text().splitlines()):
                class_id, x, y, w, h = line.split()
                x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
                box = (max(0, x - w / 2), max(0, y - h / 2), min(width, x + w / 2), min(height, y + h / 2))
                crop = image.crop(tuple(round(v) for v in box)).resize((224, 224))
                crop.save(CROPS / split / CLASSES[int(class_id)] / f"{path.stem}_{i}.jpg", quality=95)


def accuracy(model, from_kaggle):
    """Test accuracy for one source, so the easy photos cannot hide the hard ones."""
    right = total = 0
    for name in CLASSES:
        for path in (CROPS / "test" / name).glob("*.jpg"):
            if path.name.startswith("kaggle_") == from_kaggle:
                probs = model.predict(str(path), imgsz=224, verbose=False)[0].probs
                right += model.names[probs.top1] == name
                total += 1
    return f"{right / total:.4f} ({right}/{total})" if total else "no images"


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    make_crops()
    model = YOLO("yolov8n-cls.pt")            # small pretrained classifier (downloads once)
    model.train(data=str(CROPS), epochs=epochs, patience=10, imgsz=224, batch=32, seed=42,
                workers=0, project=str(ROOT / "runs"), name="classifier", exist_ok=True)
    (ROOT / "weights").mkdir(exist_ok=True)
    shutil.copy(model.trainer.best, ROOT / "weights" / "classifier.pt")
    best = YOLO(str(ROOT / "weights" / "classifier.pt"))
    print("TEST accuracy, Kaggle photos  :", accuracy(best, True))
    print("TEST accuracy, Roboflow photos:", accuracy(best, False))
