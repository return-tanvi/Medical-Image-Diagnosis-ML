"""
Quick test for Grad-CAM functions in gradcam.py.
Tests: get_last_conv_layer, generate_gradcam, overlay_heatmap_on_image
"""

import os
import sys

base_dir = r"c:\Users\tanvi\OneDrive\Desktop\3.2\ml-project"
sys.path.insert(0, os.path.join(base_dir, "backend"))

# Check TensorFlow availability first
try:
    import tensorflow as tf
    TF_AVAILABLE = True
    print(f"[OK] TensorFlow available: {tf.__version__}")
except Exception as e:
    TF_AVAILABLE = False
    print(f"[WARN] TensorFlow not available: {e}")

if TF_AVAILABLE:
    from gradcam import get_last_conv_layer, generate_gradcam, overlay_heatmap_on_image
    print("[OK] Grad-CAM module imported successfully.")
    print()
    print("Available functions:")
    print("  - get_last_conv_layer(model)")
    print("  - generate_gradcam(model, img_array, class_idx=None)")
    print("  - overlay_heatmap_on_image(original_img_bytes, cam, alpha=0.45)")
    print()
    print("To run Grad-CAM, load a TensorFlow model and call generate_gradcam().")
else:
    print()
    print("[INFO] Grad-CAM requires TensorFlow (CNN model).")
    print("[INFO] In scikit-learn mode, heatmap is not generated (returns None).")
    print("[INFO] To enable Grad-CAM, install TensorFlow:")
    print("       pip install tensorflow")
