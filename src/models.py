"""Unified Transfer Learning Model Factory & Two-Stage Fine-Tuning (Problems #5, #6)."""

from __future__ import annotations

from typing import Callable, Tuple

# Supported architectures:
# - resnet50: Required baseline to test the thesis abstract's ResNet50 claim (#6)
# - mobilenetv2: Upgraded lightweight baseline
# - efficientnetv2s / efficientnetv2b3: Fixed [0, 255] preprocessing + top-layer fine-tuning (#5)
# - densenet121: Standard CheXNet architecture for chest radiographs
SUPPORTED_MODELS = ("resnet50", "mobilenetv2", "efficientnetv2s", "efficientnetv2b3", "densenet121")


def get_preprocess_fn(model_name: str) -> Callable:
    """
    Return the exact preprocessing function expected by each Keras backbone.
    CRITICAL FIX (#5): EfficientNetV2 models include an internal Rescaling layer
    and MUST receive float32 pixel values in [0, 255], NOT [0, 1].
    """
    import tensorflow as tf  # type: ignore

    name = model_name.lower()
    if name == "resnet50":
        return tf.keras.applications.resnet50.preprocess_input
    if name == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input
    if name in ("efficientnetv2s", "efficientnetv2b3"):
        # Identity/float32 cast preserving [0, 255] range expected by EfficientNetV2
        return tf.keras.applications.efficientnet_v2.preprocess_input
    if name == "densenet121":
        return tf.keras.applications.densenet.preprocess_input
    raise ValueError(f"Unsupported model_name '{model_name}'. Choose from {SUPPORTED_MODELS}")


def build_classifier(
    model_name: str,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 3,
    dropout_rate: float = 0.3,
    weights: str | None = "imagenet",
):
    """
    Build a transfer-learning classifier with proper preprocessing inside the graph
    so training and inference ALWAYS use identical scaling (fixes app.py bug #5).
    """
    import tensorflow as tf  # type: ignore
    from tensorflow.keras import layers, models  # type: ignore

    name = model_name.lower()
    inputs = layers.Input(shape=input_shape, name="cxr_rgb_uint8_or_255")

    # Apply architecture-specific preprocessing inside the saved model graph
    preprocess = get_preprocess_fn(name)
    x = layers.Lambda(preprocess, name=f"{name}_preprocess")(inputs)

    if name == "resnet50":
        base = tf.keras.applications.ResNet50(include_top=False, weights=weights, input_tensor=x)
    elif name == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(include_top=False, weights=weights, input_tensor=x)
    elif name == "efficientnetv2s":
        base = tf.keras.applications.EfficientNetV2S(include_top=False, weights=weights, input_tensor=x)
    elif name == "efficientnetv2b3":
        base = tf.keras.applications.EfficientNetV2B3(include_top=False, weights=weights, input_tensor=x)
    elif name == "densenet121":
        base = tf.keras.applications.DenseNet121(include_top=False, weights=weights, input_tensor=x)
    else:
        raise ValueError(f"Unsupported model_name '{model_name}'")

    # Stage 1 default: freeze pretrained backbone completely
    base.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"pneumonia_{name}")
    return model, base


def unfreeze_top_layers(
    base_model,
    unfreeze_fraction: float = 0.30,
    freeze_batchnorm: bool = True,
) -> int:
    """
    Stage 2 fine-tuning helper: unfreeze ONLY the top `unfreeze_fraction` layers
    while keeping BatchNormalization layers frozen to prevent feature collapse.
    (Fixes original thesis bug where layers[:200] — the BOTTOM layers — were unfrozen.)
    """
    import tensorflow as tf  # type: ignore

    base_model.trainable = True
    n_layers = len(base_model.layers)
    cutoff = int(n_layers * (1.0 - unfreeze_fraction))
    unfrozen = 0
    for idx, layer in enumerate(base_model.layers):
        if idx < cutoff:
            layer.trainable = False
        elif freeze_batchnorm and isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            unfrozen += 1
    return unfrozen
