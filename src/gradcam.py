"""Grad-CAM++ Visual Interpretability for Chest X-Ray Classifiers (Problem Statement #8)."""

from __future__ import annotations

import base64
import io
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def find_last_conv_layer(model) -> str:
    """Locate the final 4D convolutional/feature-map layer in a Keras model."""
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
            if len(shape) == 4:
                return layer.name
        except Exception:
            continue
    raise ValueError("No 4D convolutional layer found in model for Grad-CAM++.")


def compute_gradcam_plus_plus(
    model,
    img_array: np.ndarray,
    class_idx: Optional[int] = None,
    layer_name: Optional[str] = None,
) -> np.ndarray:
    """
    Compute a normalized [0, 1] Grad-CAM++ heatmap for a single (1, H, W, 3) input.
    """
    import tensorflow as tf  # type: ignore

    target_layer = layer_name or find_last_conv_layer(model)
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer).output, model.output],
    )

    img_tensor = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape1:
        with tf.GradientTape() as tape2:
            with tf.GradientTape() as tape3:
                conv_out, preds = grad_model(img_tensor, training=False)
                if class_idx is None:
                    class_idx = int(tf.argmax(preds[0]))
                score = preds[:, class_idx]
            grads = tape3.gradient(score, conv_out)
        grads2 = tape2.gradient(grads, conv_out)
    grads3 = tape1.gradient(grads2, conv_out)

    conv_out = conv_out[0]
    grads = grads[0]
    grads2 = grads2[0]
    grads3 = grads3[0]

    global_sum = tf.reduce_sum(conv_out, axis=(0, 1))
    alpha_num = grads2
    alpha_denom = 2.0 * grads2 + global_sum * grads3 + 1e-7
    alphas = alpha_num / alpha_denom
    weights = tf.reduce_sum(alphas * tf.nn.relu(grads), axis=(0, 1))

    cam = tf.reduce_sum(weights * conv_out, axis=-1)
    cam = tf.nn.relu(cam).numpy()
    max_val = float(np.max(cam))
    if max_val > 0:
        cam = cam / max_val
    return cam.astype(np.float32)


def overlay_heatmap_on_image(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] heatmap onto an RGB uint8 X-ray image."""
    h, w = original_rgb.shape[:2]
    hm_resized = cv2.resize(np.clip(heatmap, 0.0, 1.0), (w, h))
    hm_uint8 = np.uint8(255 * hm_resized)
    hm_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(original_rgb.astype(np.uint8), 1.0 - alpha, hm_rgb, alpha, 0)
    return blended


def array_to_base64_png(rgb_array: np.ndarray) -> str:
    """Encode an RGB uint8 array as a base64 PNG string for safe JSON/UI rendering."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
