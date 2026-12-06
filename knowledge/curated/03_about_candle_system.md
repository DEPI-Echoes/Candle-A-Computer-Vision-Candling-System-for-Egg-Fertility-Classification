# What the Candle system does
Candle is a non-destructive computer vision system built as a DEPI graduation project. It takes an RGB photo of a candled chicken egg, either an uploaded image or a webcam snapshot, and classifies it as Fertile or Infertile. It shows the original and the annotated image side by side, with a bounding box, a label and a confidence percentage.

# How the pipeline works
The photo is resized to 640 by 640 pixels (stretched, the same way the training images were prepared). A YOLO model trained on candled egg images then finds the egg and predicts a class, Fertile or Infertile, with a confidence score. The web app is built with Streamlit for the interface and FastAPI for the backend. This chat assistant uses retrieval-augmented generation (RAG): it searches a knowledge base of candling notes and research papers, and answers using the passages it finds plus the latest scan result.

# Scope and limits
Candle uses only a normal RGB camera. It does not use hyperspectral or thermal cameras. It does not detect shell cracks, dirt or shell strength. Egg freshness grading (fresh vs spoiled table eggs) is planned as a possible future phase and is not supported now.
The model was trained on a public Roboflow candling dataset of about 4,400 images with two classes. The dataset does not state the egg species or the incubation day. The dataset's own train, validation and test split appears to contain near-duplicate versions of the same photos (mirrored or shifted copies), so scores measured on that split can look better than real-world performance. Some labels may also be noisy. Therefore the prediction is an AI estimate: confirm important decisions by manual candling. The confidence number is the model's own score, not a guaranteed probability of being correct.

# How to get a good scan
Use a dark room and a bright light directly behind the egg. Fill most of the frame with the egg and keep the camera steady. Pictures that contain no egg, strong glare or very low brightness may give "No egg detected" or low confidence results.

# Explaining a result
If the model says Fertile, it is reacting to patterns that look like an embryo shadow and vessel structure. If it says Infertile, it is reacting to an evenly glowing egg with no such structures. The model gives a prediction and confidence but does not explain which pixels it used, so the explanation of why is based on the typical visual differences described in candling references. A low-confidence result should be re-scanned or checked by hand.
