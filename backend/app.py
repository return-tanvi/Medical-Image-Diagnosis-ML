"""
Flask API Backend for Medical Image Diagnosis
As per SRS: "Fast inference (<5s), secure API communication"
As per FRD: Image upload, CDS suggestions, report generation
As per Deployment Document: Python backend, REST API

Supports: TensorFlow CNN model OR Scikit-learn MLP model
"""

import os
import sys
import json
import uuid
import time
import traceback
from datetime import datetime

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np

# Add model + backend dirs to path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "model"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import preprocess_image, validate_image
from io import BytesIO
import base64
from PIL import Image
import cv2

# ─────────────────────────────────────────────
# Flask App Setup
# ─────────────────────────────────────────────
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "frontend"))
CORS(app)

# ─────────────────────────────────────────────
# Model State
# ─────────────────────────────────────────────
MODEL        = None
MODEL_BACKEND = None   # "tensorflow" | "sklearn" | None
MODEL_INFO   = {}
CLASS_NAMES  = ["Normal", "Pneumonia", "Tumor"]
HISTORY_FILE = os.path.join(BASE_DIR, "results", "prediction_history.json")
os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)


def load_model():
    """
    Load trained model at startup.
    Priority: TF keras .h5 → sklearn .pkl → demo mode
    """
    global MODEL, MODEL_BACKEND, MODEL_INFO

    model_dir = os.path.join(BASE_DIR, "saved_model")
    info_path = os.path.join(model_dir, "model_info.json")

    # ── Try TensorFlow models first ──
    for tf_name in ["medical_cnn_custom.h5", "medical_cnn_mobilenet.h5"]:
        tf_path = os.path.join(model_dir, tf_name)
        if os.path.exists(tf_path):
            try:
                import tensorflow as tf
                MODEL = tf.keras.models.load_model(tf_path)
                MODEL_BACKEND = "tensorflow"
                print(f"[INFO] Loaded TensorFlow model: {tf_path}")
                if os.path.exists(info_path):
                    with open(info_path) as f:
                        MODEL_INFO = json.load(f)
                else:
                    MODEL_INFO = {"model_type": tf_name, "classes": CLASS_NAMES}
                return True
            except Exception as e:
                print(f"[WARN] Could not load TF model {tf_name}: {e}")

    # ── Try Sklearn model ──
    sklearn_path = os.path.join(model_dir, "medical_cnn_sklearn.pkl")
    if os.path.exists(sklearn_path):
        try:
            import pickle
            with open(sklearn_path, "rb") as f:
                MODEL = pickle.load(f)
            MODEL_BACKEND = "sklearn"
            print(f"[INFO] Loaded Scikit-learn model: {sklearn_path}")
            if os.path.exists(info_path):
                with open(info_path) as f:
                    MODEL_INFO = json.load(f)
            else:
                MODEL_INFO = {
                    "model_type": "sklearn_mlp",
                    "classes": CLASS_NAMES,
                    "architecture": "HOG + Color + Texture → MLP(256,128,64)"
                }
            return True
        except Exception as e:
            print(f"[WARN] Could not load sklearn model: {e}")

    # ── Demo mode ──
    print("[WARN] No trained model found. Starting in DEMO mode.")
    print("[WARN] Run: python model/train_model.py --model sklearn")
    MODEL_INFO = {
        "model_type": "DEMO MODE",
        "classes": CLASS_NAMES,
        "note": "Run python model/train_model.py to train the model"
    }
    return False


# ─────────────────────────────────────────────
# Prediction Logic
# ─────────────────────────────────────────────
def predict_tensorflow(img_array, image_bytes):
    """Predict using TF model + Grad-CAM."""
    from gradcam import generate_gradcam, overlay_heatmap_on_image

    predictions = MODEL.predict(img_array, verbose=0)[0]
    predicted_idx   = int(np.argmax(predictions))
    predicted_label = CLASS_NAMES[predicted_idx]
    confidence      = float(predictions[predicted_idx])
    all_probs = {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}

    # Grad-CAM
    heatmap_b64 = None
    try:
        cam = generate_gradcam(MODEL, img_array, class_idx=predicted_idx)
        if cam is not None:
            heatmap_b64 = overlay_heatmap_on_image(image_bytes, cam)
    except Exception as e:
        print(f"[WARN] Grad-CAM failed: {e}")

    return predicted_label, confidence, all_probs, heatmap_b64


def predict_sklearn(img_array, image_bytes):
    """Predict using sklearn MLP pipeline (HOG + color + texture features)."""
    from model_architecture import extract_all_features

    # img_array is (1, 224, 224, 3) float32 0-1
    img_2d = img_array[0]  # (224, 224, 3)
    features = extract_all_features(img_2d).reshape(1, -1)

    # Get class probabilities
    proba = MODEL.predict_proba(features)[0]
    predicted_idx   = int(np.argmax(proba))
    predicted_label = CLASS_NAMES[predicted_idx]
    confidence      = float(proba[predicted_idx])
    all_probs = {CLASS_NAMES[i]: float(proba[i]) for i in range(len(CLASS_NAMES))}

    return predicted_label, confidence, all_probs, None


def predict_demo(img_array):
    """Simulated predictions for demo mode only."""
    import hashlib
    h = hashlib.md5(img_array.tobytes()).hexdigest()
    idx = int(h[:2], 16) % len(CLASS_NAMES)
    np.random.seed(int(h[:4], 16) % 1000)
    probs = np.random.dirichlet(np.ones(len(CLASS_NAMES)) * 0.4)
    # Give the selected class a high probability
    probs[idx] = 0.55 + np.random.random() * 0.3
    probs = probs / probs.sum()
    all_probs = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    return CLASS_NAMES[idx], float(probs[idx]), all_probs, None


# ─────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────
@app.route("/")
def serve_frontend():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/<path:filename>")
def serve_static(filename):
    return send_from_directory(app.static_folder, filename)


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({
        "status": "online",
        "model_loaded": MODEL is not None,
        "backend": MODEL_BACKEND,
        "mode": "production" if MODEL is not None else "demo",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    })


@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "classes": CLASS_NAMES,
        "architecture": MODEL_INFO.get("model_type", "Unknown"),
        "backend": MODEL_BACKEND,
        "detail": MODEL_INFO.get("architecture", "N/A"),
        "input_shape": MODEL_INFO.get("input_shape", [224, 224, 3]),
        "validation_accuracy": MODEL_INFO.get("validation_accuracy", "N/A"),
        "trained_at": MODEL_INFO.get("trained_at", "N/A"),
        "target_accuracy": "80%+ (per BRD)",
        "mode": "production" if MODEL is not None else "demo"
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """Main prediction endpoint (FRD: Image upload → AI diagnosis)."""
    start_time = time.time()

    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    image_bytes = file.read()

    # Validate
    is_valid, error_msg = validate_image(image_bytes)
    if not is_valid:
        return jsonify({"error": error_msg}), 400

    try:
        # Preprocess
        img_array, thumbnail_b64 = preprocess_image(image_bytes)

        # Predict based on backend
        if MODEL is not None and MODEL_BACKEND == "tensorflow":
            predicted_label, confidence, all_probs, heatmap_b64 = predict_tensorflow(img_array, image_bytes)
        elif MODEL is not None and MODEL_BACKEND == "sklearn":
            predicted_label, confidence, all_probs, heatmap_b64 = predict_sklearn(img_array, image_bytes)
        else:
            predicted_label, confidence, all_probs, heatmap_b64 = predict_demo(img_array)

        # CDS (FRD requirement)
        suggestion = get_clinical_suggestion(predicted_label, confidence)

        inference_time = round(time.time() - start_time, 3)
        record_id = str(uuid.uuid4())[:8].upper()

        result = {
            "id": record_id,
            "timestamp": datetime.now().isoformat(),
            "filename": file.filename,
            "prediction": {
                "label": predicted_label,
                "confidence": round(confidence * 100, 2),
                "all_probabilities": {k: round(v * 100, 2) for k, v in all_probs.items()}
            },
            "clinical_decision_support": suggestion,
            "heatmap": heatmap_b64,
            "thumbnail": thumbnail_b64,
            "inference_time_seconds": inference_time,
            "mode": "production" if MODEL is not None else "demo",
            "backend": MODEL_BACKEND or "demo"
        }

        save_to_history(record_id, file.filename, predicted_label, confidence, inference_time)
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            history = json.load(f)
        return jsonify({"history": history[-100:], "total": len(history)})
    return jsonify({"history": [], "total": 0})


@app.route("/api/history", methods=["DELETE"])
def clear_history():
    if os.path.exists(HISTORY_FILE):
        os.remove(HISTORY_FILE)
    return jsonify({"message": "History cleared"})


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def get_clinical_suggestion(label, confidence):
    """CDS per FRD Section 3.2."""
    cds_db = {
        "Normal": {
            "finding": "No pathological findings detected",
            "recommendation": "Routine follow-up as scheduled. Continue standard preventive care protocols.",
            "urgency": "Routine",
            "follow_up": "Standard annual screening",
            "icd_code": "Z00.00"
        },
        "Pneumonia": {
            "finding": "Pulmonary opacity consistent with pneumonia",
            "recommendation": "Immediate clinical correlation recommended. Consider CBC, CRP, sputum culture. Antibiotic therapy may be indicated pending microbiological results.",
            "urgency": "Urgent",
            "follow_up": "Repeat imaging 6–8 weeks post-treatment",
            "icd_code": "J18.9"
        },
        "Tumor": {
            "finding": "Focal density/nodule detected — further evaluation required",
            "recommendation": "High-resolution CT scan recommended. Multidisciplinary oncology team review advised. Tissue biopsy may be required for definitive diagnosis.",
            "urgency": "High Priority",
            "follow_up": "CT scan within 2–4 weeks; Oncology referral if confirmed",
            "icd_code": "D49.1"
        }
    }
    cds = cds_db.get(label, cds_db["Normal"]).copy()
    if confidence > 0.85:
        cds["confidence_level"] = "High"
    elif confidence > 0.65:
        cds["confidence_level"] = "Moderate"
    else:
        cds["confidence_level"] = "Low — consider repeat imaging"

    cds["disclaimer"] = (
        "AI-assisted diagnostic tool. All findings must be reviewed and confirmed "
        "by a qualified radiologist or clinician before clinical action."
    )
    return cds



def save_to_history(record_id, filename, label, confidence, inference_time):
    history = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE) as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append({
        "id": record_id,
        "timestamp": datetime.now().isoformat(),
        "filename": filename,
        "diagnosis": label,
        "confidence": round(confidence * 100, 2),
        "inference_time": inference_time
    })
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  MediScan AI — Medical Image Diagnosis API")
    print("  Based on CNN Design per BRD/FRD/SRS/Design Doc")
    print("=" * 60)

    loaded = load_model()

    if loaded:
        print(f"[INFO] Mode: PRODUCTION ({MODEL_BACKEND})")
    else:
        print("[INFO] Mode: DEMO (train model first for real predictions)")
        print("[INFO] To train: python model/train_model.py --model sklearn")

    print("[INFO] Server starting at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
