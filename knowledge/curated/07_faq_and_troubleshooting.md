# Frequently asked questions about Candle
Q: What does the confidence percentage mean?
A: Confidence (0% to 100%) is the YOLO detector's internal score for its bounding box and class prediction. It is NOT a calibrated scientific probability of correctness. Predictions below 60% are treated as low confidence and should be re-scanned in better lighting or verified by manual candling.

Q: What is mock mode vs real mode?
A: When `CANDLE_MOCK=1` or when `weights/best.pt` is missing, Candle runs in DEMO (mock) mode and produces deterministic placeholder predictions for UI testing. Real mode uses the trained YOLOv8n weights. Mock predictions must never be interpreted as real fertility results.

Q: Can Candle detect egg freshness, cracks, or exact infertility causes?
A: No. Phase 1 supports chicken-egg fertility classification (`Fertile` vs `Infertile`) from standard RGB candling images only. Egg freshness grading (fresh vs spoiled), shell crack detection, hyperspectral/thermal imaging, and veterinary or food-safety diagnosis are out of scope.

Q: Does Candle observe blood vessels or embryos directly?
A: No. The YOLOv8n model outputs only a bounding box, class label, and confidence score. It does not output Grad-CAM heatmaps, vessel segmentation, or biological measurements inside a specific user image. Scientific explanations describe typical candling patterns associated with each class rather than direct visual proof from your photo.
