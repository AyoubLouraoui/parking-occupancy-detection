# Smart Parking Space Occupancy Detection (Sujet 20)

> **Cahier des Charges Reference:** *Sujet 20 — Parking Space Occupancy Detection (Image / Vidéo)* (Page 7–8, `Cahiers_de_Charges_Pipelines_Complets.docx`)  
> **Primary Dataset:** PKLot Dataset (Federal University of Paraná / Kaggle)  
> **Core Methodology:** Fixed Coordinate Masks (ROI) → **LBP** + **HOG** Feature Extraction → **Linear SVM** Classifier

---

## 1. Project Introduction

Automated parking management reduces traffic congestion, fuel consumption, and time spent searching for available parking stalls. Rather than deploying expensive per-spot ground sensors, Computer Vision enables a single overhead camera to monitor dozens of parking spaces simultaneously.

This project implements **Sujet 20** using a lightweight, interpretable, CPU-friendly classical Computer Vision and Machine Learning pipeline:
- **Fixed coordinate masks (ROIs)** isolate every parking bay.
- **Local Binary Patterns (LBP)** and **Histogram of Oriented Gradients (HOG)** describe the texture and structural edges of each parking crop.
- A **Linear Support Vector Machine (Linear SVM)** classifies each stall as **FREE** (`0`) or **OCCUPIED** (`1`).

---

## 2. Project Objectives

1. **Follow Sujet 20 faithfully** using OpenCV, Scikit-Image, and Scikit-Learn (`LBP + HOG + Linear SVM`).
2. **Handle real PKLot variations** across camera viewpoints (`PUCPR`, `UFPR04`, `UFPR05`) and weather/lighting conditions (`Sunny`, `Cloudy`, `Rainy`).
3. **Prevent data leakage** during evaluation by splitting on parking sequence/date groups (`GroupShuffleSplit`) so near-identical consecutive frames never appear in both train and test sets.
4. **Provide an end-to-end CLI and interactive Streamlit dashboard** supporting both **image** and **video** inference with green/red space overlays and occupancy analytics.

---

## 3. Explanation of the Four Pipeline Phases

### Phase 1: Preprocessing (`src/parking_space_detection.py`, `src/preprocessing.py`)
1. Load parking lot images (and optional target resolution resizing with proportional ROI coordinate scaling).
2. Extract individual parking-space crops using fixed coordinate masks:
   - **PKLot XML annotations** (`<rotatedRect>` deskewed via `cv2.warpAffine` or `<contour>` polygon bounding boxes).
   - **JSON ROI templates** or **configurable grid ROIs** for custom images and videos.
3. Resize every crop to a canonical `64×64` patch so extracted feature vectors have identical dimensions.
4. Convert to grayscale and apply **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to reduce sensitivity to harsh sunlight, shadows, clouds, and rain.

### Phase 2: Feature Extraction (`src/feature_extraction.py`)
For every preprocessed `64×64` parking-space crop, two complementary descriptors are extracted with `scikit-image` and concatenated into a single feature vector:

#### A. LBP — Local Binary Patterns (How it works for students)
- **Intuition:** Imagine comparing each pixel's brightness to its 8 surrounding neighbors in a `3×3` circle. If a neighbor is brighter or equal, write `1`; otherwise write `0`. Reading those 8 bits around the circle produces an 8-bit binary code (`0..255`) describing the local micro-texture (flat surface vs corner vs edge vs speckle).
- **Why it helps for parking:** Empty asphalt has relatively uniform, repetitive grain texture, whereas a car introduces strong specular reflections, windshield glass, grilles, and metallic surface variations.
- **Implementation:** `local_binary_pattern(..., P=8, R=1, method='uniform')` over a `2×2` spatial grid gives `4 × 10 = 40` normalized histogram features.

#### B. HOG — Histogram of Oriented Gradients (How it works for students)
- **Intuition:** HOG measures *where edges point* inside small image cells (`8×8` pixels). For each pixel, it computes the horizontal and vertical intensity derivatives `(Gx, Gy)` to get gradient magnitude and angle (`0°–180°`), bins them into 9 orientation histograms, and normalizes across overlapping `2×2` blocks (`L2-Hys`) to stay invariant to illumination scaling.
- **Why it helps for parking:** A parked car creates strong, structured geometric edges (roof, hood, windows, bumpers, wheel arches), whereas an empty bay mostly shows faint painted lines or flat pavement.
- **Implementation:** `hog(..., orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')` on a `64×64` patch produces `1,764` features. Combined with `40` LBP features, each patch is represented by a **`1,804`-dimensional** vector.

### Phase 3: Machine Learning — Training (`src/train.py`, `src/evaluate.py`)
- **What is a Linear SVM?** A Support Vector Machine finds the separating hyperplane `w·x + b = 0` in the `1,804`-D feature space that maximizes the margin between **FREE** (`0`) and **OCCUPIED** (`1`) feature vectors. Because HOG + LBP features are high-dimensional and linearly expressive, a Linear SVM (`LinearSVC`) trains quickly on CPU, generalizes well, and runs inference in milliseconds.
- **Pipeline:** `StandardScaler` (zero mean, unit variance) → `LinearSVC` (with optional Platt probability calibration via `CalibratedClassifierCV`).
- **Leakage Prevention:** Images from the same parking lot, weather, and date sequence are grouped together before splitting (`GroupShuffleSplit`).

### Phase 4: Recognition / Inference (`src/predict.py`)
- Loads `models/parking_svm_model.joblib` and its matching `models/model_metadata.json`.
- Extracts every parking bay using its ROI mask, computes `LBP + HOG`, and predicts `FREE` or `OCCUPIED`.
- Draws **Green** rectangles/polygons for **FREE** spaces and **Red** rectangles/polygons for **OCCUPIED** spaces, and reports Total Spaces, Free Spaces, Occupied Spaces, and Occupancy Rate (%).

---

## 4. Technologies and Libraries Used

| Component | Technology |
| :--- | :--- |
| Language | Python 3.10+ |
| Computer Vision & Video I/O | OpenCV (`opencv-python`), Pillow |
| Texture & Gradient Features | Scikit-Image (`local_binary_pattern`, `hog`) |
| Machine Learning & Metrics | Scikit-Learn (`StandardScaler`, `LinearSVC`, `CalibratedClassifierCV`, `GroupShuffleSplit`) |
| Data Handling | NumPy, Pandas, PyYAML, Joblib |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Dashboard | Streamlit |
| Testing | Pytest |

---

## 5. Dataset Download Instructions (PKLot)

1. **Via Kaggle CLI:**
   ```bash
   pip install kaggle
   kaggle datasets download -d platypus/pklot-dataset -p data/raw --unzip
   ```
2. **Via Official UFPR Archive:**
   Download `http://www.inf.ufpr.br/vri/databases/PKLot.tar.gz` (~4.6 GB) and extract into `data/raw/PKLot/`.

*(See [data/README.md](data/README.md) for full details and alternative formats.)*

---

## 6. Dataset Organization

The dataset loader (`src/dataset_loader.py`) automatically adapts to both official PKLot XML layouts and pre-segmented patch layouts:

```text
data/raw/
└── PKLot/
    ├── PUCPR/
    │   ├── Cloudy/2012-09-12/*.jpg + *.xml
    │   ├── Rainy/...
    │   └── Sunny/...
    ├── UFPR04/
    └── UFPR05/
```

Also supported: `data/raw/PKLotSegmented/Empty/` and `data/raw/PKLotSegmented/Occupied/`.

---

## 7. Installation Instructions

```bash
cd parking-occupancy-detection
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 8. Training Instructions

1. Inspect your dataset under `data/raw`:
   ```bash
   python main.py inspect
   ```
2. Train on a fast subset first (e.g., max 2,000 samples per class) to verify end-to-end speed:
   ```bash
   python main.py train --max-samples-per-class 2000
   ```
3. Train on the full PKLot dataset:
   ```bash
   python main.py train
   ```
   Trained artifacts are saved to:
   - `models/parking_svm_model.joblib`
   - `models/model_metadata.json`

---

## 9. Model Evaluation Instructions

Training automatically evaluates on the leakage-free test split, or you can re-run evaluation explicitly:
```bash
python main.py evaluate --recompute
```
Outputs generated in `outputs/evaluation/`:
- `evaluation_metrics.json` (Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, per-weather/per-lot breakdown)
- `confusion_matrix.png`
- `metrics_summary.png`
- `condition_breakdown.png` (when weather/lot metadata is available)

---

## 10. How to Run the Application

```bash
streamlit run app/streamlit_app.py
```
Then open the local URL printed in the terminal (default `http://localhost:8501`).

---

## 11. How to Test an Image

### Via Streamlit UI
1. Select **Image** under **Input Source**.
2. Upload a parking lot image (`.jpg` / `.png`).
3. Choose an ROI coordinate source (auto-matched PKLot `.xml`, uploaded `.xml`/`.json`, preset from `data/roi_configs/`, or quick grid ROIs).
4. Inspect the annotated image (Green = FREE, Red = OCCUPIED) and the live **Parking Summary** cards.

### Via CLI
```bash
python main.py predict-image --image path/to/parking_lot.jpg --roi path/to/parking_lot.xml
```

---

## 12. How to Process a Video

### Via Streamlit UI
1. Select **Video** under **Input Source** and upload an `.mp4`, `.avi`, or `.mov` file.
2. Adjust **Video Frame Skip** (e.g., `5` classifies every 5th frame and reuses predictions on intermediate frames to avoid redundant computation).
3. View the annotated output video, occupancy timeline chart, and download the processed `.mp4`.

### Via CLI
```bash
python main.py predict-video --video path/to/parking.mp4 --roi data/roi_configs/sample_grid_10_1280x720.json --frame-skip 5
```

---

## 13. Explanation of the Results

- **Green Rectangles (`FREE`):** Parking spaces where the Linear SVM predicts low vehicle probability (smooth texture, minimal structured car edges).
- **Red Rectangles (`OCCUPIED`):** Parking spaces where vehicle texture (LBP) and structural gradients (HOG) match the occupied class.
- **Metrics:**
  - **Accuracy:** Overall fraction of correctly classified spaces.
  - **Precision:** Among spaces predicted as OCCUPIED, how many actually contain a vehicle (low false alarms).
  - **Recall:** Among truly OCCUPIED spaces, how many were detected (few missed vehicles).
  - **F1-Score:** Harmonic mean of Precision and Recall.
  - **Confusion Matrix:** Breakdown of True Free, False Occupied, False Free, and True Occupied counts.

---

## 14. Limitations and Possible Improvements

### Current Limitations
- **Fixed Camera Assumption:** Fixed ROI coordinate masks require a stationary camera; camera movement or zoom shifts invalidates the coordinates.
- **Extreme Occlusion & Shadows:** Heavy tree shadows, neighboring SUV overhang, or nighttime glare can degrade hand-crafted LBP + HOG features.
- **Cross-Lot Domain Shift:** A model trained exclusively on one camera angle (`UFPR04`) may drop slightly in accuracy on an unseen camera tilt (`PUCPR`) without multi-lot training.

### Possible Improvements
- **Interactive Polygon ROI Calibrator:** Click-to-define 4-corner polygon masks directly on an uploaded frame and export to `data/roi_configs/`.
- **Temporal Smoothing for Video:** Majority-vote or exponential moving average across consecutive frames to prevent flickering predictions during partial entry/exit.
- **Color & HSV Statistics (Optional Extension):** Appending compact HSV saturation/value histograms alongside LBP + HOG to help distinguish dark asphalt from colored car roofs.

---

## Running Unit & Integration Tests

```bash
pytest -v
```
