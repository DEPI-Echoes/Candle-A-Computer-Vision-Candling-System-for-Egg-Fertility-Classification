"""Generate a visual contact sheet documenting the class-mapping discrepancy.

Reads 12 representative test images (6 raw class 0, 6 raw class 1) from
data/datasets_clean.zip without modifying the dataset and writes
`evaluation/results/model/class_mapping_contact_sheet.png`.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.config import PROJECT_ROOT
from src.serving_config import CLASS_NAMES as SERVING_NAMES, CONF_THRESHOLD, IMG_SIZE, WEIGHTS_PATH

ZIP_PATH = PROJECT_ROOT / "data" / "datasets_clean.zip"
OUT_PATH = PROJECT_ROOT / "evaluation" / "results" / "model" / "class_mapping_contact_sheet.png"


def generate_contact_sheet(per_class: int = 6) -> Path:
    model = YOLO(str(WEIGHTS_PATH))
    ckpt_names = {int(k): str(v) for k, v in (model.names or {}).items()}

    samples: List[Tuple[int, str, bytes]] = []
    with zipfile.ZipFile(ZIP_PATH) as zf:
        all_names = zf.namelist()
        lbls = sorted(n for n in all_names if n.startswith("datasets_clean/test/labels/") and n.endswith(".txt"))
        c0, c1 = 0, 0
        for ln in lbls:
            txt = zf.read(ln).decode("utf-8").strip()
            if not txt:
                continue
            gt_id = int(txt.split()[0])
            if gt_id == 0 and c0 >= per_class:
                continue
            if gt_id == 1 and c1 >= per_class:
                continue
            stem = Path(ln).stem
            img_entry = next((n for n in all_names if n.startswith(f"datasets_clean/test/images/{stem}.")), None)
            if not img_entry:
                continue
            samples.append((gt_id, Path(img_entry).name, zf.read(img_entry)))
            if gt_id == 0:
                c0 += 1
            else:
                c1 += 1
            if c0 >= per_class and c1 >= per_class:
                break

    cols = 4
    rows = (len(samples) + cols - 1) // cols
    cell_w, cell_h = 340, 390
    pad = 16
    header_h = 74
    canvas = Image.new("RGB", (cols * cell_w + (cols + 1) * pad, header_h + rows * cell_h + (rows + 1) * pad), (13, 21, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (pad, 14),
        "Candle Class-Mapping Contact Sheet (data/datasets_clean.zip test split | weights/best.pt)",
        fill=(255, 182, 92),
        font=font,
    )
    draw.text(
        (pad, 38),
        "Note: Dataset data.yaml & checkpoint embed 0=Fertile, 1=Infertile; serving_config.py uses 0=Infertile, 1=Fertile (provisional, expert review pending).",
        fill=(203, 213, 225),
        font=font,
    )

    for idx, (gt_id, fname, raw_bytes) in enumerate(samples):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        resized = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE))
        res = model.predict(resized, imgsz=IMG_SIZE, conf=CONF_THRESHOLD, verbose=False)[0]

        vis = cv2.resize(bgr, (cell_w - 16, 260))
        if res.boxes is not None and len(res.boxes) > 0:
            bi = int(res.boxes.conf.argmax())
            pred_id = int(res.boxes.cls[bi])
            conf = float(res.boxes.conf[bi])
            bx1, by1, bx2, by2 = res.boxes.xyxy[bi].tolist()
            sx, sy = (cell_w - 16) / IMG_SIZE, 260 / IMG_SIZE
            cv2.rectangle(vis, (int(bx1 * sx), int(by1 * sy)), (int(bx2 * sx), int(by2 * sy)), (45, 212, 191), 2)
        else:
            pred_id, conf = -1, 0.0

        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(22, 35, 51), outline=(35, 50, 70))
        rgb_tile = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        canvas.paste(rgb_tile, (x0 + 8, y0 + 8))

        ty = y0 + 276
        ckpt_lbl = ckpt_names.get(pred_id, "None")
        serv_lbl = SERVING_NAMES[pred_id] if 0 <= pred_id < len(SERVING_NAMES) else "None"
        draw.text((x0 + 10, ty), f"File: {fname[:34]}", fill=(148, 163, 184), font=font)
        draw.text((x0 + 10, ty + 18), f"Dataset gt_id: {gt_id} | Pred raw_id: {pred_id} ({conf*100:.1f}%)", fill=(241, 245, 249), font=font)
        draw.text((x0 + 10, ty + 36), f"Checkpoint/YAML name: {ckpt_lbl}", fill=(251, 191, 36), font=font)
        draw.text((x0 + 10, ty + 54), f"Serving_config name:  {serv_lbl}", fill=(45, 212, 191), font=font)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH)
    return OUT_PATH


if __name__ == "__main__":
    p = generate_contact_sheet()
    print(f"Saved contact sheet -> {p}")
