from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Resolve project root dynamically relative to this file
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CROPS_DIR = PROJECT_ROOT / "data" / "crops"
MODEL_SAVE_PATH = PROJECT_ROOT / "effnet_best.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
SIZE = 224

train_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(str(CROPS_DIR / "train"), train_tf)
val_ds = datasets.ImageFolder(str(CROPS_DIR / "val"), val_tf)

# num_workers=0 avoids multiprocessing issues on Windows
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
print(f"Class mapping: {train_ds.class_to_idx}")

model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
model = model.to(device)

# Handle class imbalance
counts = torch.bincount(torch.tensor(train_ds.targets))
weights = (counts.sum() / counts).float().to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

best_acc = 0.0
for epoch in range(20):
    model.train()
    train_loss = 0.0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * y.size(0)
    scheduler.step()
    train_loss /= len(train_ds)

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()

    acc = correct / total
    print(f"Epoch {epoch+1:02d}/20 | train_loss={train_loss:.4f} | val_acc={acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        torch.save({"model": model.state_dict(), "classes": train_ds.classes}, str(MODEL_SAVE_PATH))
        print(f"  -> Saved new best model (val_acc={best_acc:.4f})")

print(f"Training complete. Best validation accuracy: {best_acc:.4f}")