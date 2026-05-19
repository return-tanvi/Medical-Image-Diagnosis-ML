"""
Medical Image Diagnosis Model - Training Script
Based on FRD, SRS, and Design Document specifications.

Supports TWO backends:
  - TensorFlow/Keras (if installed): full CNN training
  - Scikit-learn MLP (always available): HOG features + neural network

Usage:
    python train_model.py                    # auto-detects best backend
    python train_model.py --model custom     # CNN (requires TensorFlow)
    python train_model.py --model mobilenet  # MobileNetV2 (requires TF)
    python train_model.py --model sklearn    # MLP always works

Target: 80%+ accuracy (per BRD)
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# Add model dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_architecture import (
    CLASS_NAMES, NUM_CLASSES, INPUT_SHAPE,
    TF_AVAILABLE,
    extract_all_features,
    build_sklearn_model
)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR    = os.path.join(PROJECT_ROOT, "saved_model")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

IMG_SIZE   = (224, 224)
BATCH_SIZE = 16
EPOCHS     = 20
SEED       = 42

np.random.seed(SEED)


# ─────────────────────────────────────────────
# Synthetic Medical Image Generator
# ─────────────────────────────────────────────
def generate_synthetic_data(samples_per_class=300):
    """
    Generate realistic synthetic X-ray-like images for demo.
    Each class has distinctive visual characteristics.
    """
    print(f"[INFO] Generating synthetic dataset ({samples_per_class} samples/class)...")
    X_raw, y_labels = [], []
    np.random.seed(SEED)

    for class_idx, class_name in enumerate(CLASS_NAMES):
        for i in range(samples_per_class):
            # Dark X-ray base
            img = np.random.normal(40, 25, (224, 224, 3)).clip(0, 255).astype(np.float32)

            if class_name == "Normal":
                # Two clear bright oval lung regions
                for cx, cy in [(75, 112), (149, 112)]:
                    yy, xx = np.ogrid[-cy:224-cy, -cx:224-cx]
                    mask = (xx**2 / 1800 + yy**2 / 3200) <= 1
                    img[mask] = np.random.normal(175 + i % 20, 15, img[mask].shape).clip(0, 255)
                # Clean background
                img = img + np.random.normal(0, 8, img.shape)

            elif class_name == "Pneumonia":
                # Partially opacified lungs with patchy bright regions
                for cx, cy in [(75, 112), (149, 112)]:
                    yy, xx = np.ogrid[-cy:224-cy, -cx:224-cx]
                    mask = (xx**2 / 2200 + yy**2 / 3800) <= 1
                    img[mask] = np.random.normal(160, 20, img[mask].shape).clip(0, 255)
                # Add opacification patches
                n_patches = np.random.randint(2, 5)
                for _ in range(n_patches):
                    cx = np.random.randint(50, 174)
                    cy = np.random.randint(70, 154)
                    r  = np.random.randint(12, 32)
                    yy, xx = np.ogrid[-cy:224-cy, -cx:224-cx]
                    mask = xx**2 + yy**2 <= r**2
                    img[mask] = np.random.normal(215, 20, img[mask].shape).clip(0, 255)

            elif class_name == "Tumor":
                # Lung background with distinct dense nodule
                for cx, cy in [(75, 112), (149, 112)]:
                    yy, xx = np.ogrid[-cy:224-cy, -cx:224-cx]
                    mask = (xx**2 / 1800 + yy**2 / 3200) <= 1
                    img[mask] = np.random.normal(170, 18, img[mask].shape).clip(0, 255)
                # Single dense mass
                cx = np.random.randint(65, 159)
                cy = np.random.randint(75, 149)
                r  = np.random.randint(10, 22)
                yy, xx = np.ogrid[-cy:224-cy, -cx:224-cx]
                mask = xx**2 + yy**2 <= r**2
                img[mask] = np.random.normal(245, 8, img[mask].shape).clip(0, 255)

            img = img.clip(0, 255).astype(np.uint8)
            X_raw.append(img)
            y_labels.append(class_idx)

    return X_raw, np.array(y_labels)


def load_real_data():
    """Load images from data/train/ and data/val/ directories if they exist."""
    import cv2

    train_dir = os.path.join(DATA_DIR, "train")
    if not os.path.exists(train_dir):
        return None, None, None, None

    X_train, y_train, X_val, y_val = [], [], [], []

    for split, X_list, y_list in [("train", X_train, y_train), ("val", X_val, y_val)]:
        split_dir = os.path.join(DATA_DIR, split)
        if not os.path.exists(split_dir):
            continue
        for class_idx, cls in enumerate(CLASS_NAMES):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.exists(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                img_path = os.path.join(cls_dir, fname)
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, IMG_SIZE)
                X_list.append(img)
                y_list.append(class_idx)

    if len(X_train) == 0:
        return None, None, None, None

    print(f"[INFO] Loaded {len(X_train)} training images, {len(X_val)} validation images from data/")
    return np.array(X_train), np.array(y_train), np.array(X_val), np.array(y_val)


# ─────────────────────────────────────────────
# SKLearn Training (Primary - always works)
# ─────────────────────────────────────────────
def train_sklearn(X_raw_train, y_train, X_raw_val, y_val):
    """
    Train scikit-learn MLP neural network.
    Uses HOG + Color + Texture feature extraction pipeline.
    """
    print("\n[INFO] Extracting features (HOG + Color + Texture)...")
    print("       This represents the 'AI Processing Layer' from the Design Document.")

    # Extract features
    X_train_feat = np.array([
        extract_all_features(img.astype(np.float32) / 255.0)
        for img in X_raw_train
    ])
    X_val_feat = np.array([
        extract_all_features(img.astype(np.float32) / 255.0)
        for img in X_raw_val
    ])

    print(f"[INFO] Feature vector size: {X_train_feat.shape[1]} dimensions")
    print(f"[INFO] Training samples: {len(X_train_feat)} | Validation: {len(X_val_feat)}")

    # Build model
    model = build_sklearn_model()

    # Train
    print("\n[INFO] Training MLP Neural Network (256 -> 128 -> 64 -> 3)...")
    model.fit(X_train_feat, y_train)

    # Evaluate
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    y_pred = model.predict(X_val_feat)
    val_acc = accuracy_score(y_val, y_pred)

    print(f"\n{'='*60}")
    print(f" EVALUATION RESULTS (Test Document - Section 4)")
    print(f"{'='*60}")
    try:
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
        labels = list(range(len(CLASS_NAMES)))
        print(classification_report(y_val, y_pred, labels=labels, target_names=CLASS_NAMES, zero_division=0))
        cm = confusion_matrix(y_val, y_pred, labels=labels)
        print("Confusion Matrix:")
        print(cm)
    except Exception as report_err:
        print(f"[WARN] Could not generate full report: {report_err}")
    print(f"\nValidation Accuracy: {val_acc * 100:.2f}%")

    if val_acc >= 0.80:
        print("[OK] BRD Target Met: Accuracy >= 80%")
    else:
        print("[WARN] Accuracy below 80% target")
        print("       Use real X-ray dataset for production accuracy")
        print("       Synthetic data limitation: no actual pathological patterns")

    # Save model
    import pickle
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODEL_DIR, "medical_cnn_sklearn.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    # Save feature info
    info = {
        "model_type": "sklearn_mlp",
        "backend": "scikit-learn",
        "classes": CLASS_NAMES,
        "input_shape": [224, 224, 3],
        "feature_dims": int(X_train_feat.shape[1]),
        "architecture": "HOG + Color + Texture features → MLP(256,128,64) → softmax",
        "trained_at": timestamp,
        "model_path": model_path,
        "validation_accuracy": round(val_acc * 100, 2)
    }
    with open(os.path.join(MODEL_DIR, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # Plot training curves (from sklearn's loss_curve_)
    mlp = model.named_steps['mlp']
    plot_sklearn_curves(mlp.loss_curve_, timestamp, val_acc)

    print(f"\n[OK] Model saved: {model_path}")
    return model, val_acc


def plot_sklearn_curves(loss_curve, timestamp, val_acc):
    """Plot sklearn MLP loss curve + accuracy bar."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Medical Diagnosis MLP — Training Results", fontsize=14, fontweight='bold')

    # Loss curve
    axes[0].plot(loss_curve, color='#38bdf8', linewidth=2.5, label='Training Loss')
    axes[0].set_title("Training Loss (MLP Neural Network)")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Cross-entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_facecolor('#0d1424')
    fig.patch.set_facecolor('#080c14')
    axes[0].tick_params(colors='#8ca0be')
    axes[0].title.set_color('#f0f6ff')
    axes[0].spines['bottom'].set_color('#1e2d40')
    axes[0].spines['left'].set_color('#1e2d40')
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    # Accuracy comparison
    colors = ['#34d399' if val_acc >= 0.80 else '#fbbf24', '#475569']
    bars = axes[1].bar(
        ['Model\nAccuracy', 'BRD Target\n(80%)'],
        [val_acc * 100, 80],
        color=colors, width=0.4, alpha=0.85
    )
    axes[1].axhline(80, color='#f87171', linestyle='--', alpha=0.7, label='Target (80%)')
    axes[1].set_title("Accuracy vs. BRD Target")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend()
    axes[1].set_facecolor('#0d1424')
    axes[1].tick_params(colors='#8ca0be')
    axes[1].title.set_color('#f0f6ff')
    axes[1].spines['bottom'].set_color('#1e2d40')
    axes[1].spines['left'].set_color('#1e2d40')
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    # Annotate bars
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2, h + 1,
                     f'{h:.1f}%', ha='center', va='bottom',
                     color='#f0f6ff', fontweight='bold', fontsize=12)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"training_curves_{timestamp}.png")
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#080c14')
    plt.close()
    print(f"[OK] Training curves saved: {path}")


# ─────────────────────────────────────────────
# TensorFlow Training (when TF is installed)
# ─────────────────────────────────────────────
def train_tensorflow(model_type="custom"):
    """Full CNN training pipeline for when TensorFlow is available."""
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow not installed.")

    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
    from model_architecture import build_custom_cnn, build_mobilenet_model, compile_tf_model

    if model_type == "mobilenet":
        model, base_model = build_mobilenet_model()
    else:
        model = build_custom_cnn()
        base_model = None

    model = compile_tf_model(model)
    model.summary()

    # Load or generate data
    X_train_raw, y_train, X_val_raw, y_val = load_real_data()
    if X_train_raw is None:
        X_raw, y_labels = generate_synthetic_data(samples_per_class=300)
        split = int(0.8 * len(X_raw))
        X_train_raw, X_val_raw = X_raw[:split], X_raw[split:]
        y_train, y_val = y_labels[:split], y_labels[split:]

    X_train = X_train_raw.astype(np.float32) / 255.0
    X_val   = X_val_raw.astype(np.float32) / 255.0
    y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_val_cat   = tf.keras.utils.to_categorical(y_val, NUM_CLASSES)

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(MODEL_DIR, f"medical_cnn_{model_type}.h5")

    callbacks = [
        ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
        CSVLogger(os.path.join(RESULTS_DIR, f"training_log_{timestamp}.csv"))
    ]

    datagen = ImageDataGenerator(rotation_range=15, width_shift_range=0.1,
                                 height_shift_range=0.1, horizontal_flip=True, zoom_range=0.1)
    model.fit(
        datagen.flow(X_train, y_train_cat, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val_cat),
        epochs=EPOCHS,
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        callbacks=callbacks
    )


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train Medical Image Diagnosis Model")
    parser.add_argument("--model", type=str, default="auto",
                        choices=["auto", "custom", "mobilenet", "sklearn"],
                        help="Model type: auto | custom (CNN) | mobilenet | sklearn (always works)")
    args = parser.parse_args()

    model_type = args.model

    # Auto-select based on TF availability
    if model_type == "auto":
        model_type = "custom" if TF_AVAILABLE else "sklearn"

    print(f"\n{'='*60}")
    print(f" MEDICAL IMAGE DIAGNOSIS — TRAINING")
    print(f" Model type : {model_type.upper()}")
    print(f" TensorFlow : {'Available' if TF_AVAILABLE else 'Not installed (using sklearn)'}")
    print(f" Classes    : {CLASS_NAMES}")
    print(f" Target     : 80%+ accuracy (per BRD)")
    print(f"{'='*60}")

    if model_type in ("custom", "mobilenet"):
        train_tensorflow(model_type)
    else:
        # Sklearn path — always works
        X_train_raw, y_train, X_val_raw, y_val = load_real_data()
        if X_train_raw is None:
            print("\n[INFO] No real dataset found. Using synthetic data for demo.")
            print("[INFO] For production: place images in data/train/<class>/ directories")
            X_raw, y_labels = generate_synthetic_data(samples_per_class=300)
            split = int(0.8 * len(X_raw))
            X_train_raw, X_val_raw = X_raw[:split], X_raw[split:]
            y_train, y_val = y_labels[:split], y_labels[split:]

        train_sklearn(X_train_raw, y_train, X_val_raw, y_val)

    print("\n[INFO] Training complete!")
    print("[INFO] Start the server: python backend/app.py")
    print("[INFO] Open app at:      http://localhost:5000")


if __name__ == "__main__":
    main()
