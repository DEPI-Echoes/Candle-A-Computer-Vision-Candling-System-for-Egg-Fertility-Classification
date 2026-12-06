from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
DATA_YAML = DATA_DIR / "datasets_clean" / "data.yaml"
CLASS_NAMES = [ "Infertile","Fertile"]  
# CNN classifiers
CLASSIFIER_NAMES = ["mobilenet_v2", "squeezenet", "shufflenet"]

YOLO_REGISTRY = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
}

IMGSZ_DET = 640
IMGSZ_CLS = 256    
EPOCHS = 50
BATCH_SIZE = 16
SEED = 42