# Frequently asked questions about Candle
Q: Why are there two confidence scores (Detection Confidence vs Classification Confidence)?
A: Candle runs a two-stage pipeline: **Detection Confidence** (from YOLOv8n) indicates how confident the detector is that an egg is inside the bounding box; **Classification Confidence** (from EfficientNet-B0) indicates the classifier's softmax probability for `Fertile` vs `Infertile` on the cropped egg ROI. They measure different tasks and are never averaged. Neither score is guaranteed biological accuracy.

Q: What happens if the egg is detected but classification fails?
A: Candle reports `classification_unavailable` and does not fabricate a fertility label or fall back to legacy YOLO class names.

Q: What is mock mode vs real mode?
A: When `CANDLE_MOCK=1` or when `weights/best.pt` is missing, Candle runs in DEMO (mock) mode and produces deterministic placeholder predictions for UI testing. Real mode uses `weights/best.pt` (YOLOv8n) and `effnet_best.pt` (EfficientNet-B0). Mock predictions must never be interpreted as real fertility results.

Q: Can Candle detect egg freshness, cracks, or exact infertility causes?
A: No. Candle supports single-egg fertility classification (`Fertile` vs `Infertile`) from standard RGB images or Live Camera video. Egg freshness grading, shell crack detection, hyperspectral/thermal imaging, and exact biological cause diagnosis of infertility are out of scope.

Q: Does Candle observe blood vessels or embryos directly?
A: No. Neither YOLOv8n nor EfficientNet-B0 outputs Grad-CAM heatmaps, vessel segmentation, or biological measurements inside a specific user image. Scientific explanations describe typical candling patterns rather than direct visual proof from your photo.
