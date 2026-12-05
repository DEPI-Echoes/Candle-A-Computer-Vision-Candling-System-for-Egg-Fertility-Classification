from ultralytics import YOLO
from src import config

class Detector:
    def __init__(self, name="yolov8n"):
        self.name = name
        self.model = YOLO(config.YOLO_REGISTRY[name])

    def train(self, data_yaml):
        return self.model.train(
            data=data_yaml,
            epochs=config.EPOCHS,
            imgsz=config.IMGSZ_DET,
            batch=config.BATCH_SIZE,
            seed=config.SEED,
            project=str(config.RUNS_DIR),
            name=self.name,
        )

    def predict(self, image, conf=0.25, iou=0.5):
        return self.model.predict(
            image, conf=conf, iou=iou, imgsz=config.IMGSZ_DET, verbose=False
        )[0]