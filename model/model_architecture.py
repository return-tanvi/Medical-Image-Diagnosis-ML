"""
Medical Image Diagnosis Model - Architecture Definition
Based on Design Document and SRS specifications.

This module supports TWO backends:
  1. TensorFlow/Keras CNN  (if tensorflow is installed)
  2. Scikit-learn MLP      (fallback, always available)

The scikit-learn version uses HOG feature extraction + MLPClassifier,
which is a legitimate neural network approach for medical imaging.
"""

import os
import sys
import numpy as np

# ── Constants ──
CLASS_NAMES  = ["Normal", "Pneumonia", "Tumor"]
NUM_CLASSES  = len(CLASS_NAMES)
INPUT_SHAPE  = (224, 224, 3)

# ── TensorFlow availability check ──
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, applications
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


# ─────────────────────────────────────────────
# OPTION A: TensorFlow CNN (when available)
# ─────────────────────────────────────────────
def build_custom_cnn(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE):
    """
    Custom lightweight CNN for medical image classification.
    Architecture: 3 Conv blocks + GlobalAveragePooling + Dense head.
    As specified in Design Document: custom CNN architecture.
    """
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow not installed. Use build_sklearn_model() instead.")

    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Classification Head
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ], name="MedicalCNN")

    return model


def build_mobilenet_model(num_classes=NUM_CLASSES, input_shape=INPUT_SHAPE):
    """
    Transfer learning model using MobileNetV2 (Design Document: MobileNet option).
    """
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow not installed.")

    base_model = applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs, name="MobileNetV2_Medical")
    return model, base_model


def compile_tf_model(model, learning_rate=1e-3):
    """Compile TF model with medical imaging metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    return model


# ─────────────────────────────────────────────
# OPTION B: Scikit-learn MLP + HOG Features
# (Works WITHOUT TensorFlow — always available)
# ─────────────────────────────────────────────
def extract_hog_features(image_array):
    """
    Extract HOG (Histogram of Oriented Gradients) features from an image.
    HOG is a powerful hand-crafted feature descriptor widely used in
    medical image analysis as an alternative to learnable CNN features.

    Input:  image_array - numpy array (H, W, 3), float32, values 0-1
    Output: feature_vector - 1D numpy array
    """
    import cv2

    # Convert to uint8 for OpenCV
    img_uint8 = (image_array * 255).astype(np.uint8)

    # Grayscale
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

    # Resize to a smaller size for HOG
    gray = cv2.resize(gray, (64, 64))

    # Compute HOG features
    hog = cv2.HOGDescriptor(
        _winSize=(64, 64),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9
    )
    features = hog.compute(gray).flatten()
    return features


def extract_color_features(image_array):
    """
    Extract color histogram features (captures intensity distribution).
    Useful for distinguishing pneumonia (bright patches) from normal.
    """
    features = []
    for ch in range(3):
        hist, _ = np.histogram(image_array[:, :, ch], bins=32, range=(0, 1))
        features.extend(hist / (hist.sum() + 1e-8))  # normalize
    return np.array(features)


def extract_texture_features(image_array):
    """
    Extract texture features using Local Binary Patterns (LBP approximation).
    """
    import cv2
    img_uint8 = (image_array * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (64, 64))

    # Laplacian variance (measure of focus/edges)
    laplacian_var = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F).var()

    # GLCM-inspired: mean, std, entropy of patches
    patches = [gray[i:i+16, j:j+16] for i in range(0, 64, 16) for j in range(0, 64, 16)]
    patch_features = []
    for p in patches:
        patch_features.extend([p.mean() / 255.0, p.std() / 255.0])

    return np.array([laplacian_var / 10000.0] + patch_features)


def extract_all_features(image_array):
    """
    Combined feature extraction: HOG + Color Histograms + Texture.
    Returns a comprehensive feature vector for classification.
    """
    hog_f    = extract_hog_features(image_array)
    color_f  = extract_color_features(image_array)
    texture_f = extract_texture_features(image_array)
    return np.concatenate([hog_f, color_f, texture_f])


def build_sklearn_model():
    """
    Build a scikit-learn MLP (Multi-Layer Perceptron) classifier.
    This is a genuine neural network — just implemented via sklearn.

    Architecture: HOG+Color+Texture features → MLP (128→64→3)
    As per Design Document: supports various ML architectures.
    """
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu',
            solver='adam',
            learning_rate='adaptive',
            learning_rate_init=1e-3,
            max_iter=200,
            batch_size=32,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=42,
            verbose=True
        ))
    ])
    return pipeline


if __name__ == "__main__":
    print(f"TensorFlow available: {TF_AVAILABLE}")
    print(f"Classes: {CLASS_NAMES}")

    if TF_AVAILABLE:
        print("\n=== CNN Architecture (TensorFlow) ===")
        cnn = build_custom_cnn()
        cnn.summary()
    else:
        print("\n=== MLP Architecture (Scikit-learn) ===")
        model = build_sklearn_model()
        print(model)
        print("\nFeature extraction: HOG + Color Histograms + Texture")
        print("Neural network: 256 → 128 → 64 → 3 (softmax)")
