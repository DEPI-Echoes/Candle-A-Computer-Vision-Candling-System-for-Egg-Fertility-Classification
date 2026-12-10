# What the Candle system does
Candle is a non-destructive computer vision system built as a DEPI graduation project. It analyzes a single chicken egg from an uploaded RGB photo, a webcam snapshot, a 3-frame burst, or continuous browser Live Camera video, and classifies it as Fertile or Infertile using a two-stage pipeline.

# How the two-stage pipeline works
1. **Stage-1 Egg Detection (YOLOv8n):** The input frame is resized to 640x640 RGB and passed to YOLOv8n (`weights/best.pt`) to locate the single primary egg bounding box and report `detection_confidence`. YOLO does NOT decide the final fertility label.
2. **Stage-2 ROI Extraction & Fertility Classification (EfficientNet-B0):** The detected bounding box is expanded by 5% padding, converted from BGR to RGB, resized to 224x224, normalized with ImageNet statistics, and classified by EfficientNet-B0 (`effnet_best.pt`) into `Fertile` (class 0) or `Infertile` (class 1), producing `classification_confidence`.
3. **Separate Confidences:** Detection confidence measures how sure YOLO is that an egg is inside the bounding box; classification confidence measures EfficientNet-B0's softmax probability for Fertile vs Infertile. They are reported separately and never averaged. If detection succeeds but classification fails, Candle reports `classification_unavailable` rather than falling back to YOLO labels.
4. **Live Camera & Hybrid RAG:** Browser Live Camera uses the exact same two-stage `/predict` pipeline on real video frames. The bilingual AI assistant uses Hybrid RAG (`intfloat/multilingual-e5-small` + BM25) plus deterministic structured tools and Gemini.
(الفرق بين YOLO وEfficientNet-B0 في Candle: نظام Candle بيعمل على مرحلتين لبيضة واحدة؛ الأول YOLO بيكتشف مكان البيضة ويطلع ثقة الكشف Detection Confidence، وبعدين EfficientNet-B0 بيصنف قصاصة البيضة لـ مخصبة أو غير مخصبة ويطلع ثقة التصنيف Classification Confidence بشكل منفصل.)

# Scope and limits
Candle uses only a normal RGB camera. It does not use hyperspectral or thermal cameras. It does not detect shell cracks, dirt or shell strength. Egg freshness grading (fresh vs spoiled table eggs) is planned as a future phase and is not supported now.
Image quality, lighting glare, and incubation stage (e.g., before day 5 of incubation) strongly affect interpretability. Classification confidence is the classifier's internal softmax score, not a guaranteed biological probability of correctness, and Candle cannot determine the exact biological cause of infertility on its own.

# How to get a good scan
In Flexible Mode (default), everyday lighting, hands holding the egg, and ordinary backgrounds are supported for single-egg analysis. For best candling clarity, use a darker room with a focused light behind the egg, fill most of the frame with the egg, and avoid glare or motion blur.
(إزاي أصور البيضة صح عشان الموديل يدي نتيجة كويسة؟ الوضع المرن يشتغل في الإضاءة العادية، لكن لأفضل وضوح استخدم غرفة أهدأ في الإضاءة وضوء مركّز خلف البيضة دون لمعان أو اهتزاز.)

# Explaining a result
Neither YOLOv8n nor EfficientNet-B0 provides pixel-level feature attribution, Grad-CAM heatmaps, or blood-vessel segmentation inside a user's photo. Scientific references describe general biological patterns seen in candling, not verified visual observations inside a specific uploaded image. Any low-confidence, poor-quality, or out-of-range result should be treated as provisional and verified manually.
