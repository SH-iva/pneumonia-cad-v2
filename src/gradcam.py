"""Grad-CAM++ Visual Interpretability for Chest X-Ray Classifiers (Problem Statement #8)."""

from __future__ import annotations

import base64
import io
from typing import Optional, Tuple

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


def _jet_colormap_rgb(norm_01: np.ndarray) -> np.ndarray:
    v = np.clip(norm_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def overlay_heatmap_on_image(
    original_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    h, w = original_rgb.shape[:2]
    hm_pil = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    hm_resized = np.asarray(hm_pil, dtype=np.float32) / 255.0
    hm_rgb = _jet_colormap_rgb(hm_resized).astype(np.float32)
    return np.clip(original_rgb.astype(np.float32) * (1.0 - alpha) + hm_rgb * alpha, 0.0, 255.0).astype(np.uint8)


def array_to_base64_png(rgb_array: np.ndarray) -> str:
    """Encode an RGB uint8 array as a base64 PNG string for safe JSON/UI rendering."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
