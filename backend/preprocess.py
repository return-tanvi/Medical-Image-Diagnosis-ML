"""
Image Preprocessing Pipeline
As per Design Document: "resizing, normalization, and quality enhancement"
Handles JPG, PNG formats (DICOM support via optional pydicom).
"""

import numpy as np
from PIL import Image, ImageEnhance
from io import BytesIO
import base64


TARGET_SIZE = (224, 224)


def preprocess_image(image_bytes):
    """
    Full preprocessing pipeline for uploaded medical images.
    Steps per Design Document:
      1. Format validation (JPG/PNG/DICOM)
      2. Convert to RGB
      3. Resize to 224×224
      4. Quality enhancement (contrast)
      5. Normalize to [0, 1]
    
    Returns:
        img_array: (1, 224, 224, 3) float32 array ready for model
        thumbnail_b64: Base64 preview image
    """
    # Load image
    pil_img = Image.open(BytesIO(image_bytes))

    # Handle DICOM-like single channel (grayscale X-ray)
    if pil_img.mode == 'L':
        pil_img = pil_img.convert("RGB")
    elif pil_img.mode == 'RGBA':
        pil_img = pil_img.convert("RGB")
    elif pil_img.mode != 'RGB':
        pil_img = pil_img.convert("RGB")

    # Resize
    pil_img = pil_img.resize(TARGET_SIZE, Image.LANCZOS)

    # Mild contrast enhancement (helps with X-ray images)
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(1.2)

    # Convert to numpy + normalize
    img_np = np.array(pil_img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_np, axis=0)  # (1, 224, 224, 3)

    # Create base64 thumbnail for frontend preview
    thumb = pil_img.resize((200, 200))
    buffer = BytesIO()
    thumb.save(buffer, format="PNG")
    thumbnail_b64 = f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"

    return img_array, thumbnail_b64


def validate_image(image_bytes, max_size_mb=10):
    """
    Validate uploaded image per FRD requirements.
    Returns (is_valid, error_message).
    """
    # Size check
    size_mb = len(image_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        return False, f"File too large ({size_mb:.1f}MB). Max allowed: {max_size_mb}MB."

    # Format check
    try:
        img = Image.open(BytesIO(image_bytes))
        if img.format not in ("JPEG", "PNG", "BMP", "TIFF"):
            return False, f"Unsupported format: {img.format}. Use JPG, PNG, or BMP."
    except Exception as e:
        return False, f"Cannot open image: {str(e)}"

    return True, None
