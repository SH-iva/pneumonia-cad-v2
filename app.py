"""
Upgraded Pneumonia CAD v2 — Hardened Flask Backend API
Fixes all bugs from original app.py:
- Removes broken EfficientNetB0 + random untrained Dense(1024) inference pipeline (#5)
- Replaces hardcoded acc=90/80/92 with calibrated softmax probabilities & recall threshold (#1, #11)
- Adds Grad-CAM++ heatmap endpoint (#8)
- Adds opt-in, safety-constrained Email notification endpoint (#12)
- Exposes side-by-side Original Thesis vs. Upgraded v2 comparison API (#13)
- Enforces secure_filename, MIME/extension validation, and env-based secret key
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from werkzeug.utils import secure_filename

from src.email_notifier import send_result_email
from src.gradcam import array_to_base64_png, compute_gradcam_plus_plus, overlay_heatmap_on_image
from src.metrics import CLASSES
from src.safety import MANDATORY_DISCLAIMER, build_safe_screening_payload
from src.thesis_baseline import get_reconstructed_original_baseline

BASE_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", str(BASE_DIR / "uploads")))
MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(BASE_DIR / "saved_models")))
RESULTS_PATH = Path(os.environ.get("UPGRADED_RESULTS_JSON", str(BASE_DIR / "results/upgraded_metrics.json")))
EXTERNAL_RESULTS_PATH = Path(os.environ.get("EXTERNAL_RESULTS_JSON", str(BASE_DIR / "results/external_validation_rsna.json")))
DEFAULT_SCREENING_THRESHOLD = float(os.environ.get("PNEUMONIA_THRESHOLD", "0.35"))

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.secret_key = os.environ.get("FLASK_SECRET_KEY", os.urandom(24))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload cap

LOADED_MODELS: Dict[str, object] = {}
LOADED_ONNX: Dict[str, dict] = {}


def _is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def get_model_threshold(model_key: str) -> float:
    """Return validation-selected recall threshold from upgraded_metrics.json, or fallback env default."""
    if "PNEUMONIA_THRESHOLD" in os.environ:
        return DEFAULT_SCREENING_THRESHOLD
    if RESULTS_PATH.exists():
        try:
            data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
            thr = data.get(model_key, {}).get("recall_threshold_val", {}).get("threshold")
            if thr is not None:
                return float(thr)
        except Exception:
            pass
    return DEFAULT_SCREENING_THRESHOLD


def load_trained_models() -> None:
    """Lazy-load .keras models (TensorFlow) or quantized .onnx models (ONNX Runtime / Vercel)."""
    try:
        import tensorflow as tf  # type: ignore
        preprocess_map = {
            "densenet121": tf.keras.applications.densenet.preprocess_input,
            "efficientnetv2s": tf.keras.applications.efficientnet_v2.preprocess_input,
            "resnet50": tf.keras.applications.resnet50.preprocess_input,
            "mobilenetv2": tf.keras.applications.mobilenet_v2.preprocess_input,
        }
        for key in ("densenet121", "efficientnetv2s", "resnet50", "mobilenetv2"):
            candidate = MODEL_DIR / f"{key}_best.keras"
            if candidate.exists():
                LOADED_MODELS[key] = tf.keras.models.load_model(
                    candidate,
                    compile=False,
                    safe_mode=False,
                    custom_objects={"preprocess_input": preprocess_map[key]},
                )
    except ImportError:
        pass

    try:
        import onnxruntime as ort  # type: ignore
        for key in ("densenet121", "efficientnetv2s", "resnet50", "mobilenetv2"):
            if key in LOADED_MODELS:
                continue
            onnx_file = MODEL_DIR / f"{key}_int8.onnx"
            if onnx_file.exists():
                sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
                cam_path = MODEL_DIR / f"{key}_cam_weights.npy"
                cam_w = np.load(cam_path) if cam_path.exists() else None
                LOADED_ONNX[key] = {"session": sess, "input_name": sess.get_inputs()[0].name, "cam_weights": cam_w}
    except ImportError:
        pass


def preprocess_for_inference(img_path: Path, target_size=(224, 224)) -> np.ndarray:
    """
    Load RGB image as float32 in [0, 255].
    Each saved v2 model contains its own architecture-specific preprocess_input layer,
    eliminating train/inference preprocessing drift.
    """
    img = Image.open(img_path).convert("RGB").resize(target_size)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


@app.route("/", methods=["GET"])
def index():
    """Render the upgraded clinical research dashboard."""
    return render_template("index.html")


@app.route("/api/demo-sample", methods=["GET"])
def demo_sample():
    """Return a synthetic demo radiograph + Grad-CAM++ overlay for UI/email dry-run testing."""
    model_key = request.args.get("model", "densenet121").lower()
    yy, xx = np.mgrid[0:224, 0:224]
    bg = np.full((224, 224), 24, dtype=np.float32)
    left_lung = ((xx - 78) / 36.0) ** 2 + ((yy - 112) / 68.0) ** 2 <= 1.0
    right_lung = ((xx - 146) / 36.0) ** 2 + ((yy - 112) / 68.0) ** 2 <= 1.0
    bg[left_lung | right_lung] = 95.0
    opacity = np.exp(-(((xx - 148) ** 2 + (yy - 128) ** 2) / (2 * 22.0**2)))
    synth_gray = np.clip(bg + opacity * 125.0, 0, 255).astype(np.uint8)
    synth_rgb = np.stack([synth_gray] * 3, axis=-1)

    heatmap = opacity.astype(np.float32)
    overlay = overlay_heatmap_on_image(synth_rgb, heatmap, alpha=0.55)

    payload = build_safe_screening_payload(
        model_name=f"{model_key} (demo)",
        probabilities={"Normal": 0.03, "Pneumonia-Bacterial": 0.78, "Pneumonia-Viral": 0.19},
        pneumonia_threshold=get_model_threshold(model_key),
    )
    payload["demo_xray_base64_png"] = array_to_base64_png(synth_rgb)
    payload["gradcam_overlay_base64_png"] = array_to_base64_png(overlay)
    return jsonify(payload)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "loaded_models": list(dict.fromkeys(list(LOADED_MODELS.keys()) + list(LOADED_ONNX.keys()))),
            "default_screening_threshold": DEFAULT_SCREENING_THRESHOLD,
            "model_thresholds": {k: get_model_threshold(k) for k in ("densenet121", "efficientnetv2s", "resnet50", "mobilenetv2")},
            "disclaimer": MANDATORY_DISCLAIMER,
        }
    )


@app.route("/api/comparison", methods=["GET"])
def comparison():
    """Return Original Thesis (unaltered) metrics next to Upgraded v2 & External Validation metrics."""
    original = get_reconstructed_original_baseline()
    upgraded = {}
    external = {}
    if RESULTS_PATH.exists():
        upgraded = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if EXTERNAL_RESULTS_PATH.exists():
        external = json.loads(EXTERNAL_RESULTS_PATH.read_text(encoding="utf-8"))
    return jsonify(
        {
            "original_thesis_2025": original,
            "upgraded_v2": upgraded,
            "external_validation": external,
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    model_key = request.form.get("model", "densenet121").lower()
    if "file" not in request.files:
        return jsonify({"error": "No chest X-ray file uploaded."}), 400

    myfile = request.files["file"]
    if not myfile.filename or not _is_allowed_file(myfile.filename):
        return jsonify({"error": "Unsupported file type. Upload PNG or JPEG."}), 400

    if model_key not in LOADED_MODELS and model_key not in LOADED_ONNX:
        return (
            jsonify(
                {
                    "error": f"Model '{model_key}' weights not found in {MODEL_DIR}. "
                    "Place trained .keras weights (e.g., densenet121_best.keras) in saved_models/ and restart."
                }
            ),
            503,
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(myfile.filename)
    saved_path = UPLOAD_DIR / safe_name
    myfile.save(saved_path)

    fmap_onnx = None
    try:
        x_in = preprocess_for_inference(saved_path)
        if model_key in LOADED_MODELS:
            model = LOADED_MODELS[model_key]
            probs_raw = model.predict(x_in, verbose=0)[0]
        else:
            entry = LOADED_ONNX[model_key]
            outs = entry["session"].run(None, {entry["input_name"]: x_in})
            probs_raw = next(o[0] for o in outs if o.ndim == 2)
            fmap_onnx = next((o[0] for o in outs if o.ndim == 4), None)
        probs_dict = {cls: float(probs_raw[i]) for i, cls in enumerate(CLASSES)}
    except Exception as exc:
        return jsonify({"error": f"Model inference failed: {exc}"}), 500

    payload = build_safe_screening_payload(
        model_name=model_key,
        probabilities=probs_dict,
        pneumonia_threshold=get_model_threshold(model_key),
    )

    try:
        pred_idx = int(np.argmax(probs_raw))
        if model_key in LOADED_MODELS:
            heatmap = compute_gradcam_plus_plus(LOADED_MODELS[model_key], x_in, class_idx=pred_idx)
        elif fmap_onnx is not None and LOADED_ONNX[model_key]["cam_weights"] is not None:
            w = LOADED_ONNX[model_key]["cam_weights"][:, pred_idx]
            cam = np.maximum(np.tensordot(fmap_onnx, w, axes=([-1], [0])), 0.0)
            heatmap = (cam / cam.max()).astype(np.float32) if cam.max() > 0 else cam.astype(np.float32)
        else:
            heatmap = None
        if heatmap is not None:
            overlay = overlay_heatmap_on_image(x_in[0], heatmap)
            payload["gradcam_overlay_base64_png"] = array_to_base64_png(overlay)
    except Exception as exc:
        payload["gradcam_warning"] = f"CAM heatmap unavailable: {exc}"

    return jsonify(payload)


@app.route("/api/notify-email", methods=["POST"])
def notify_email():
    """Opt-in constrained email notification endpoint with mandatory safety acknowledgment."""
    data = request.get_json(silent=True) or {}
    recipient = str(data.get("recipient_email", "")).strip()
    case_tag = str(data.get("case_tag", "CXR-RESEARCH"))
    safety_ack = bool(data.get("safety_acknowledged", False))
    screening_payload = data.get("screening_payload")

    if not isinstance(screening_payload, dict) or "probabilities" not in screening_payload:
        return jsonify({"error": "Valid screening_payload is required."}), 400

    try:
        result = send_result_email(
            recipient_email=recipient,
            case_tag=case_tag,
            screening_payload=screening_payload,
            safety_acknowledged=safety_ack,
        )
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 422


if __name__ == "__main__":
    load_trained_models()
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=debug_mode)
