# MediScan AI — CNN-Based Medical Image Diagnosis System

> Built per **BRD · FRD · SRS · Design Document · Deployment Document · Status Document · Test Document**

---

## Project Overview

A CNN-based medical imaging system that:
- Analyzes **X-ray and MRI images**
- Classifies into: **Normal**, **Pneumonia**, **Tumor**
- Provides **Grad-CAM heatmap** region highlighting (Design Doc requirement)
- Gives **Clinical Decision Support** with ICD-10 codes (FRD requirement)
- Generates downloadable **diagnostic reports** (FRD requirement)
- Targets **80%+ accuracy** (BRD requirement)
- Inference in **<5 seconds** (SRS requirement)

---

## Architecture (Design Document - 5 Layer System)

```
Presentation Layer  → HTML/CSS/JS Frontend  (frontend/)
Application Layer   → Flask REST API        (backend/app.py)
AI Processing Layer → CNN Model             (model/)
Data Storage Layer  → JSON history log      (results/)
External Integration→ Grad-CAM, OpenCV      (backend/gradcam.py)
```

---

## Quick Start

### 1. Prerequisites (One-click)
```bat
setup.bat
```
Or manually:
```bash
pip install tensorflow flask flask-cors pillow numpy opencv-python matplotlib scikit-learn
```

### 2. Train the Model
```bash
# Custom CNN (recommended for first run, uses synthetic data)
python model/train_model.py --model custom

# MobileNetV2 Transfer Learning (better accuracy)
python model/train_model.py --model mobilenet
```

### 3. Start the Server
```bash
python backend/app.py
```

### 4. Open the App
Open your browser at: **http://localhost:5000**

---

## File Structure

```
ml-project/
├── model/
│   ├── model_architecture.py  # CNN + MobileNetV2 architectures
│   ├── train_model.py         # Full training pipeline
│   └── requirements.txt       # Python dependencies
│
├── backend/
│   ├── app.py                 # Flask API (predict, status, history)
│   ├── preprocess.py          # Image preprocessing pipeline
│   └── gradcam.py             # Grad-CAM heatmap generation
│
├── frontend/
│   ├── index.html             # Main UI
│   ├── style.css              # Premium medical design
│   └── app.js                 # Frontend logic
│
├── saved_model/               # Trained model files (auto-created)
├── results/                   # Training curves + prediction history
├── data/                      # Dataset directory (see below)
│   ├── train/
│   │   ├── Normal/
│   │   ├── Pneumonia/
│   │   └── Tumor/
│   └── val/
│       ├── Normal/
│       ├── Pneumonia/
│       └── Tumor/
│
├── setup.bat                  # One-click setup script
└── README.md                  # This file
```

---

## Using a Real Dataset

Place images in the `data/` directory following the folder structure above.

**Recommended free datasets:**
- [NIH Chest X-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) (112,000+ images)
- [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/navoneel/brain-mri-images-for-brain-tumor-detection)

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Upload image, get diagnosis |
| GET  | `/api/status`  | Server health check |
| GET  | `/api/model-info` | Model metadata |
| GET  | `/api/history` | Prediction history |
| DELETE | `/api/history` | Clear history |

---

## Model Details

| Component | Value |
|-----------|-------|
| Architecture | Custom CNN (3 Conv blocks) or MobileNetV2 |
| Input Size | 224 × 224 × 3 |
| Output | 3-class softmax (Normal, Pneumonia, Tumor) |
| Loss | Categorical Cross-entropy |
| Optimizer | Adam |
| Augmentation | Rotation, flip, zoom, brightness |
| Explainability | Grad-CAM heatmaps |

---

## Compliance (per BRD/SRS)

- ✅ No permanent image storage (privacy/HIPAA)
- ✅ Disclaimer displayed on all predictions
- ✅ ICD-10 coded diagnostic suggestions
- ✅ Urgency classification (routine/urgent/high)
- ✅ <5s inference time target
- ✅ Secure REST API with CORS control
