import cv2, os
from pathlib import Path

IMG_DIR = Path("dataset/images/train")
LBL_DIR = Path("dataset/labels/train")
OUT_DIR = Path("crops/train")
CLASS_NAMES = ["fertile", "infertile"]   # عدّلها حسب ترتيب الكلاسات عندك
PAD = 0.05                               # هامش صغير حوالين البيضة

for c in CLASS_NAMES:
    (OUT_DIR / c).mkdir(parents=True, exist_ok=True)

for lbl in LBL_DIR.glob("*.txt"):
    img_path = next(IMG_DIR.glob(lbl.stem + ".*"), None)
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
        cv2.imwrite(str(OUT_DIR / CLASS_NAMES[cls] / f"{lbl.stem}_{i}.jpg"), crop)
        
        
        
        
import torch, torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

device = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = 224

train_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

train_ds = datasets.ImageFolder("crops/train", train_tf)
val_ds   = datasets.ImageFolder("crops/val", val_tf)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
val_dl   = DataLoader(val_ds, batch_size=32, num_workers=4)
print(train_ds.class_to_idx)

model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
model = model.to(device)


counts = torch.bincount(torch.tensor(train_ds.targets))
weights = (counts.sum() / counts).float().to(device)
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

best = 0
for epoch in range(20):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    scheduler.step()

    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    acc = correct / total
    print(f"epoch {epoch+1}  val_acc={acc:.4f}")
    if acc > best:
        best = acc
        torch.save({"model": model.state_dict(), "classes": train_ds.classes}, "effnet_best.pt")
        
        
        
        
        
import cv2, torch
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

yolo = YOLO("best.pt")

ckpt = torch.load("effnet_best.pt", map_location=device)
classes = ckpt["classes"]
clf = models.efficientnet_b0()
clf.classifier[1] = nn.Linear(clf.classifier[1].in_features, len(classes))
clf.load_state_dict(ckpt["model"])
clf.to(device).eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def classify_image(img_path, conf=0.25, pad=0.05):
    img = cv2.imread(img_path)
    H, W = img.shape[:2]
    res = yolo(img_path, conf=conf, verbose=False)[0]

    crops, boxes = [], []
    for b in res.boxes.xyxy.cpu().numpy():            # الـ4 coordinates
        x1, y1, x2, y2 = b
        w, h = x2 - x1, y2 - y1
        x1, y1 = max(int(x1 - w*pad), 0), max(int(y1 - h*pad), 0)
        x2, y2 = min(int(x2 + w*pad), W), min(int(y2 + h*pad), H)
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crops.append(tf(Image.fromarray(rgb)))
        boxes.append((x1, y1, x2, y2))

    results = []
    if crops:
        with torch.no_grad():
            probs = torch.softmax(clf(torch.stack(crops).to(device)), dim=1).cpu()
        for box, p in zip(boxes, probs):
            idx = p.argmax().item()
            results.append({"box": box, "label": classes[idx], "score": p[idx].item()})
    return results

# رسم النتيجة
def draw(img_path, out_path):
    img = cv2.imread(img_path)
    for r in classify_image(img_path):
        x1, y1, x2, y2 = r["box"]
        color = (0,200,0) if r["label"] == classes[0] else (0,0,255)
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        cv2.putText(img, f'{r["label"]} {r["score"]:.2f}', (x1, y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imwrite(out_path, img)