from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Resolve project root dynamically relative to this file
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = PROJECT_ROOT / "data" / "crops" / "test"
MODEL_PATH = PROJECT_ROOT / "effnet_best.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load trained model
ckpt = torch.load(str(MODEL_PATH), map_location=device, weights_only=True)
classes = ckpt["classes"]
model = models.efficientnet_b0()
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
model.load_state_dict(ckpt["model"])
model = model.to(device).eval()

# Prepare test dataset
test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

test_ds = datasets.ImageFolder(str(TEST_DIR), test_tf)
test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

num_classes = len(classes)
conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

with torch.no_grad():
    for x, y in test_dl:
        x, y = x.to(device), y.to(device)
        preds = model(x).argmax(dim=1)
        for t, p in zip(y.view(-1), preds.view(-1)):
            conf_matrix[t.long(), p.long()] += 1

total = conf_matrix.sum().item()
correct = conf_matrix.diag().sum().item()
overall_acc = correct / total if total > 0 else 0.0

print(f"Total Test Images: {total}")
print(f"Overall Test Accuracy: {overall_acc * 100:.2f}% ({correct}/{total})\n")

print("Confusion Matrix (Rows = True, Cols = Predicted):")
header = "True \\ Pred | " + " | ".join(f"{c:>10}" for c in classes)
print(header)
print("-" * len(header))
for i, c in enumerate(classes):
    row_str = " | ".join(f"{conf_matrix[i, j].item():>10}" for j in range(num_classes))
    print(f"{c:<11} | {row_str}")

print("\nPer-Class Metrics:")
for i, c in enumerate(classes):
    tp = conf_matrix[i, i].item()
    fp = conf_matrix[:, i].sum().item() - tp
    fn = conf_matrix[i, :].sum().item() - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"- {c:<10} | Precision: {precision*100:.2f}% | Recall: {recall*100:.2f}% | F1-Score: {f1*100:.2f}%")