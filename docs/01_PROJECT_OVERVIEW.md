# 01 – Project overview

## 1. Goal
Build a **non-destructive testing (NDT)** system that tells whether a chicken egg is **fertile** or **infertile** from a photo or live
webcam frame taken while **candling**. Deliverables: trained model, preprocessing/dataset work, a public web app (live camera,
image upload, light/dark theme), and a retrieval-augmented chatbot that explains candling and the latest scan.

## 2. Scope
| In scope | Out of scope (do not claim) |
|---|---|
| Chicken eggs, RGB camera / webcam | Hyperspectral (HSI) or thermal cameras |
| Fertile vs Infertile classification + bounding box | External shell defects (cracks, dirt, hardness) |
| Chatbot about candling, incubation, this system | Freshness grading (fresh vs spoiled table eggs) – possible future Phase 2 |
| English and Arabic chat | Veterinary or food-safety advice |

## 3. Domain knowledge
**Candling** = shining a bright focused light (LED candler/flashlight) behind an egg in a dark room so light passes through the shell.
- **Fertile (developing) egg**, typically checked around day 5–10 of incubation (about 37.5–37.8 °C): a **dark embryo shadow** with
  **branching red/dark blood vessels** radiating outward.
- **Infertile ("clear") egg**: light passes evenly; a smooth glowing yellow/orange/green oval, **no vessels, no dark spot**.
- **Blood ring / early embryonic death**: a thin ring of blood (embryo started then died); dark rot spots mean possible bacteria.
  Keepers remove such eggs so bacteria do not spread.
- Chicken eggs hatch after about 21 days.

**Why the dataset images are mostly dark with a glowing egg:** a candling photo is taken in a dark room. The web app relies on
this (see the brightness check in 02_ARCHITECTURE.md).

## 4. Team tracks (roles, not names)
| Track | Responsibility |
|---|---|
| Preprocessing / dataset | Cleaning, resizing, splits; produced the 640x640 YOLO-format dataset |
| Detection model | Trained `weights/best.pt` (YOLOv8n, 640 px, 50 epochs) |
| Web (UI + API + hosting) | Streamlit UI, FastAPI, model integration, live camera, deployment |
| RAG | Knowledge base, retrieval, prompts, chatbot quality |

## 5. Dataset facts (Roboflow "egg-candling", version 1, licence **CC BY 4.0** – credit it in the report)
- 4,396 images in YOLOv8 format: train 3,077 / valid 879 / test 440. Every image is 640x640, **stretched (not padded)**.
- **Exactly one box per image** in every split, so the task is close to image classification with a localisation box.
  Detection metrics such as mAP must be read with that in mind.
- Two classes, roughly balanced.
- **Probable data leakage:** the same source photo appears in train, valid and test as mirrored/shifted variants (shared base file
  names: 608 train∩valid, 348 train∩test, 156 valid∩test). Test scores on the provided split are therefore **optimistic**.
  The dataset README claims no augmentation, which contradicts this (reason unknown, UNVERIFIED).
- **Possible label noise:** 16 of 1,237 multi-variant groups have conflicting labels (not investigated).
- **Unknown:** egg species and incubation day are not stated anywhere in the dataset.
- Consequence for everything user-facing: never quote the model's test accuracy as real-world accuracy.
  A trustworthy number needs a re-split by **base file name / egg** and retraining.

## 6. Class-label decision (IMPORTANT)
The dataset's `data.yaml` lists `names: ['Fertile', 'Infertile']`, i.e. id 0 = Fertile. The team found this is **wrong**:
**id 0 = Infertile, id 1 = Fertile.**
- Visual evidence collected by the web track: class-0 images are mostly bright, evenly glowing, translucent eggs (what a clear
  egg looks like); class-1 images are darker, redder, with opaque areas (what a developing embryo looks like). This is consistent
  with the team's finding but is not proof - someone with poultry/candling expertise should confirm, ideally against the
  dataset authors' own labelling guide.
- Only the **names** are affected; the trained model and its numeric ids are unchanged.
- Single source of truth: `CLASS_NAMES = ("Infertile", "Fertile")` in `src/config.py` (index = class id). The web app reads it through
  `src/serving_config.py`, which **raises an error at start-up if the order differs**, so a bad merge cannot silently flip labels.
- The dataset's own `data.yaml` (`DATA_YAML` in `src/config.py`) still has the wrong order. **Train from `DATA_YAML_PATH`** (the portable
  YAML generated from `CLASS_NAMES` by `python -m src.data.data_loader`), not from the Roboflow YAML, otherwise the wrong names are baked
  into new weights. (The current `best.pt` was trained from the Roboflow YAML, so its internal names are the old order; the web app ignores them.)

## 7. Model facts (as inspected)
YOLOv8n detector, `imgsz=640`, 50 epochs, classes `{0,1}`, file size about 6.5 MB.
On the (leaky) test split it labels 99%+ of images "correctly" (437/440 before the mapping change) - **do not present as accuracy**.
The model was trained only on images that contain an egg, so it **cannot say "no egg"** by itself (a plain white image produced a
confident "Fertile"). The app adds a brightness check to reject obvious non-candling images (see 06).

## 8. Glossary
- **YOLO**: a fast object-detection neural network; outputs boxes, class, confidence.
- **Confidence**: the model's 0–1 score for a detection (not a calibrated probability). A **threshold** is the cut-off we choose
  (`CANDLE_CONF`, currently 0.25); detections below it are ignored.
- **RAG**: retrieval-augmented generation: search documents first, then let an LLM answer using the found passages.
- **Chunk / passage**: a short piece (about 170 words) of a document stored in the search index.
- **BM25**: a classic keyword-ranking formula used for search.
- **Embedded mode**: the model and chatbot run inside the Streamlit process (no separate FastAPI server).
- **WebRTC**: browser technology for live video (used for the live camera). **STUN/TURN**: helper servers that let the browser
  and the app find each other through routers/firewalls.
