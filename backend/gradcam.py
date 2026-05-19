"""
Grad-CAM Heatmap Generation
As per Design Document: "highlight regions of interest in images" (CDS feature from FRD).
Grad-CAM (Gradient-weighted Class Activation Mapping) shows which regions the CNN
focused on when making a prediction.
"""

import numpy as np
import cv2
import tensorflow as tf
import base64
from io import BytesIO
from PIL import Image


def get_last_conv_layer(model):
    """Automatically find the last convolutional layer for Grad-CAM."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def generate_gradcam(model, img_array, class_idx=None):
    """
    Generate Grad-CAM heatmap for the given image.
    
    Args:
        model: Keras model
        img_array: Preprocessed image array (1, H, W, 3), float32, 0-1
        class_idx: Target class index (None = use predicted class)
    
    Returns:
        heatmap_b64: Base64-encoded heatmap overlay PNG
        cam_array: Raw heatmap array (0-1)
    """
    # Find the last conv layer
    last_conv_name = get_last_conv_layer(model)
    if last_conv_name is None:
        return None, None

    # Build a model that maps to last conv output + model output
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:
        inputs = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(inputs)

        if class_idx is None:
            class_idx = tf.argmax(predictions[0])

        # Get class score
        class_score = predictions[:, class_idx]

    # Compute gradients of class score w.r.t. conv layer output
    grads = tape.gradient(class_score, conv_outputs)

    # Pool gradients across spatial dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight feature maps by pooled gradients
    conv_out = conv_outputs[0]
    cam = np.zeros(conv_out.shape[:2], dtype=np.float32)
    for i, w in enumerate(pooled_grads):
        cam += float(w) * conv_out[:, :, i].numpy()

    # ReLU + normalize
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    # Resize to input image size
    cam_resized = cv2.resize(cam, (img_array.shape[2], img_array.shape[1]))

    return cam_resized


def overlay_heatmap_on_image(original_img_bytes, cam, alpha=0.45):
    """
    Overlay the Grad-CAM heatmap on the original image.
    
    Args:
        original_img_bytes: Original image as bytes
        cam: Heatmap array (H, W), values in [0, 1]
        alpha: Blending factor
    
    Returns:
        base64-encoded PNG string of the overlay
    """
    # Load original image
    pil_img = Image.open(BytesIO(original_img_bytes)).convert("RGB")
    pil_img = pil_img.resize((224, 224))
    img_np = np.array(pil_img)

    # Apply colormap to heatmap
    cam_uint8 = (cam * 255).astype(np.uint8)
    colormap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = cv2.addWeighted(img_np, 1 - alpha, colormap_rgb, alpha, 0)

    # Convert to base64
    overlay_pil = Image.fromarray(overlay.astype(np.uint8))
    buffer = BytesIO()
    overlay_pil.save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/png;base64,{b64}"


