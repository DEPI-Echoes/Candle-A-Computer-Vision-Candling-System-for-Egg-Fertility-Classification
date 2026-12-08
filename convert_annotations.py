"""Turn DigitalSreeni "YOLO (v5+)" exports into the layout this repo trains from.

Input :  data/sreeni_export/<any name>/          one folder per export (data.yaml, images/, labels/)
         A folder whose name starts with "test" becomes the test set.
         All other folders are shared between train (85%) and val (15%).
Output:  data/kaggle_annotated/{train,val,test}/{images,labels}   (rebuilt on every run)
"""
import shutil
import zlib
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "sreeni_export"
OUTPUT = ROOT / "data" / "kaggle_annotated"
CLASS_ID = {"infertile": 0, "fertile": 1}   # same ids as src/config.py


def to_box(line, names):
    """Polygon line -> 'class x_center y_center width height'."""
    values = line.split()
    class_id = CLASS_ID[names[int(values[0])].strip().lower()]   # by NAME, so Sreeni's order does not matter
    numbers = [float(v) for v in values[1:]]
    if len(numbers) > 4:
        xs, ys = numbers[0::2], numbers[1::2]
        numbers = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
    return class_id, " ".join([str(class_id)] + [f"{n:.6f}" for n in numbers])


exports = sorted(p.parent for p in SOURCE.glob("*/data.yaml"))
if not exports:
    raise SystemExit(f"No exports found. Expected {SOURCE}\\<name>\\data.yaml")
shutil.rmtree(OUTPUT, ignore_errors=True)
for split in ("train", "val", "test"):
    (OUTPUT / split / "images").mkdir(parents=True)
    (OUTPUT / split / "labels").mkdir(parents=True)

counts, seen = Counter(), set()
for export in exports:
    names = yaml.safe_load((export / "data.yaml").read_text(encoding="utf-8"))["names"]
    for image in sorted((export / "images").glob("*/*")):
        if image.name in seen:
            raise SystemExit(f"{image.name} appears in two exports")
        seen.add(image.name)
        if export.name.lower().startswith("test"):
            split = "test"
        else:
            split = "val" if zlib.crc32(image.name.encode()) % 100 < 15 else "train"
        label = export / "labels" / image.parent.name / (image.stem + ".txt")
        boxes = [to_box(line, names) for line in label.read_text().splitlines() if line.strip()]
        shutil.copy2(image, OUTPUT / split / "images" / image.name)
        (OUTPUT / split / "labels" / label.name).write_text("".join(text + "\n" for _, text in boxes))
        counts.update((split, class_id) for class_id, _ in boxes)

for split in ("train", "val", "test"):
    print(f"{split:5}  infertile boxes: {counts[(split, 0)]:4}   fertile boxes: {counts[(split, 1)]:4}")
