"""Grad-CAM visualization module for NEUROVISION AI (Phase 5).

Generates Gradient-weighted Class Activation Mapping (Grad-CAM) overlays for
the flattened EfficientNetB0 functional model saved at
``models/efficientnet_b0_baseline_best.keras``.

IMPORTANT:
    Grad-CAM highlights regions that influenced the neural network's output
    score. It is an AI attention visualization ONLY — NOT a tumour segmentation,
    NOT a confirmed tumour location, and NOT a clinical diagnosis.
"""

from __future__ import annotations

import weakref
from typing import Any

import cv2
import numpy as np

# Per-model cache of Grad-CAM probe sub-models keyed by (model instance, layer_name)
# using WeakKeyDictionary so garbage-collected models are released automatically.
_GRAD_MODEL_CACHE: weakref.WeakKeyDictionary[Any, dict[str, Any]] = (
    weakref.WeakKeyDictionary()
)

GRADCAM_DISCLAIMER = (
    "AI Attention Visualization Notice: Grad-CAM highlights image regions that "
    "influenced the model's prediction score. It is NOT a tumour segmentation, "
    "NOT a confirmed tumour location, and must NOT be interpreted as a clinical "
    "finding without review by a qualified radiologist."
)


def find_last_conv_layer(model: Any) -> str:
    """Locate the name of the last ``Conv2D`` layer in a Keras model.

    For ``neurovision_efficientnet_b0``, this resolves to ``top_conv``.

    Args:
        model: Loaded TensorFlow/Keras model instance.

    Returns:
        Layer name string of the last convolutional layer.

    Raises:
        ValueError: If ``model`` is None or contains no 4D convolutional layer.
    """
    if model is None:
        raise ValueError("A loaded model instance is required.")

    for layer in reversed(model.layers):
        cls_name = layer.__class__.__name__.lower()
        if "conv2d" in cls_name and "depthwise" not in cls_name:
            return str(layer.name)

    raise ValueError(
        "No standard Conv2D layer was found in the provided Keras model."
    )


def get_gradcam_model(
    model: Any,
    layer_name: str | None = None,
) -> tuple[Any, str]:
    """Return a cached ``tf.keras.Model`` outputting ``[target_conv, predictions]``.

    Reuses the probe wrapper for the same loaded model instance and layer name
    instead of rebuilding the Keras functional graph on every scan.
    """
    if model is None:
        raise ValueError("A loaded model instance is required for Grad-CAM.")

    used_layer_name = layer_name if layer_name else find_last_conv_layer(model)

    per_model = _GRAD_MODEL_CACHE.get(model)
    if per_model is not None and used_layer_name in per_model:
        return per_model[used_layer_name], used_layer_name

    import tensorflow as tf

    try:
        target_layer = model.get_layer(used_layer_name)
    except ValueError as exc:
        raise ValueError(
            f"Layer '{used_layer_name}' not found in model '{model.name}'."
        ) from exc

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
        name="neurovision_gradcam_probe",
    )
    if per_model is None:
        per_model = {}
        try:
            _GRAD_MODEL_CACHE[model] = per_model
        except TypeError:
            # Non-weak-referenceable stub/proxy objects simply skip caching safely.
            return grad_model, used_layer_name
    per_model[used_layer_name] = grad_model
    return grad_model, used_layer_name


def _finalize_gradcam_heatmap(
    conv_outputs: Any,
    grads: Any,
    tf_module: Any,
) -> np.ndarray:
    """Pool gradients over spatial dims, apply ReLU, and normalize to [0, 1]."""
    pooled_grads = tf_module.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]  # (H_f, W_f, C)
    weighted = conv_map @ pooled_grads[..., tf_module.newaxis]
    heatmap = tf_module.squeeze(weighted)

    heatmap = tf_module.maximum(heatmap, 0.0)
    max_val = float(tf_module.reduce_max(heatmap).numpy())
    if max_val > 1e-8:
        return (heatmap / max_val).numpy().astype(np.float32)
    return np.zeros(heatmap.shape, dtype=np.float32)


def compute_gradcam_heatmap(
    model: Any,
    image_tensor: np.ndarray,
    layer_name: str | None = None,
    class_index: int | None = None,
) -> tuple[np.ndarray, int, str]:
    """Compute a normalized Grad-CAM heatmap for a preprocessed MRI tensor.

    Uses ``tf.GradientTape`` against the target convolutional layer inside
    the cached top-level functional model probe (``training=False``).

    Args:
        model: Loaded TensorFlow/Keras model instance.
        image_tensor: Batched preprocessed RGB tensor of shape ``(1, H, W, 3)``
            with ``float32`` values in ``[0.0, 255.0]``.
        layer_name: Optional target conv layer name; defaults to
            :func:`find_last_conv_layer`.
        class_index: Optional target class index; defaults to the model's top
            predicted class.

    Returns:
        Tuple ``(heatmap, target_class_index, used_layer_name)`` where
        ``heatmap`` is a 2D ``float32`` array normalized to ``[0.0, 1.0]``.

    Raises:
        ValueError: If inputs are invalid or the target layer does not exist.
    """
    if model is None:
        raise ValueError("A loaded model instance is required for Grad-CAM.")
    if (
        image_tensor is None
        or not isinstance(image_tensor, np.ndarray)
        or image_tensor.size == 0
    ):
        raise ValueError("A non-empty NumPy image tensor is required for Grad-CAM.")
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise ValueError(
            f"Expected batched image tensor of shape (1, H, W, 3); got {image_tensor.shape}."
        )

    import tensorflow as tf

    grad_model, used_layer_name = get_gradcam_model(model, layer_name=layer_name)
    input_tf = tf.convert_to_tensor(image_tensor, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tf, training=False)
        if class_index is None:
            target_idx = int(tf.argmax(predictions[0]).numpy())
        else:
            num_classes = int(predictions.shape[-1])
            if not 0 <= int(class_index) < num_classes:
                raise ValueError(
                    f"class_index {class_index} out of range for {num_classes} classes."
                )
            target_idx = int(class_index)
        class_score = predictions[:, target_idx]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError(
            f"Gradients could not be computed for layer '{used_layer_name}'."
        )

    heatmap_np = _finalize_gradcam_heatmap(conv_outputs, grads, tf)
    return heatmap_np, target_idx, used_layer_name


def compute_prediction_and_gradcam(
    model: Any,
    image_tensor: np.ndarray,
    class_names: list[str] | tuple[str, ...],
    layer_name: str | None = None,
) -> tuple[dict[str, Any], np.ndarray, int, str]:
    """Compute 4-class prediction and Grad-CAM heatmap in a single forward pass.

    Shares the cached ``grad_model`` execution inside ``tf.GradientTape`` so
    softmax scores match ``model.predict()`` within float32 rounding (~1e-6)
    and Grad-CAM heatmaps are identical to :func:`compute_gradcam_heatmap`.
    """
    if model is None:
        raise ValueError("A loaded model instance is required for inference.")
    if (
        image_tensor is None
        or not isinstance(image_tensor, np.ndarray)
        or image_tensor.size == 0
    ):
        raise ValueError("A non-empty NumPy image tensor is required.")
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise ValueError(
            f"Expected batched image tensor of shape (1, H, W, 3); got {image_tensor.shape}."
        )

    import tensorflow as tf

    grad_model, used_layer_name = get_gradcam_model(model, layer_name=layer_name)
    input_tf = tf.convert_to_tensor(image_tensor, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tf, training=False)
        probs = np.asarray(predictions[0].numpy(), dtype=np.float32)
        labels = tuple(class_names)
        if len(labels) != len(probs):
            raise ValueError(
                f"Length of class_names ({len(labels)}) does not match model outputs ({len(probs)})."
            )
        target_idx = int(np.argmax(probs))
        class_score = predictions[:, target_idx]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError(
            f"Gradients could not be computed for layer '{used_layer_name}'."
        )

    heatmap_np = _finalize_gradcam_heatmap(conv_outputs, grads, tf)
    prediction = {
        "predicted_class": labels[target_idx],
        "predicted_index": target_idx,
        "confidence": float(probs[target_idx]),
        "probabilities": {label: float(prob) for label, prob in zip(labels, probs)},
    }
    return prediction, heatmap_np, target_idx, used_layer_name


def overlay_heatmap(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a normalized Grad-CAM heatmap onto an RGB MRI image.

    Args:
        original_image: Original RGB image array of shape ``(H, W, 3)`` (``uint8``).
        heatmap: 2D normalized Grad-CAM array with values in ``[0.0, 1.0]``.
        alpha: Overlay opacity in ``[0.0, 1.0]`` (default ``0.4``).
        colormap: OpenCV colormap code (default ``cv2.COLORMAP_JET``).

    Returns:
        Blended ``uint8`` RGB image array matching ``original_image`` shape.

    Raises:
        ValueError: If inputs have invalid shape or ``alpha`` is out of bounds.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0.")
    if (
        original_image is None
        or not isinstance(original_image, np.ndarray)
        or original_image.ndim != 3
        or original_image.shape[2] != 3
    ):
        raise ValueError("original_image must be an RGB array of shape (H, W, 3).")
    if heatmap is None or not isinstance(heatmap, np.ndarray) or heatmap.ndim != 2:
        raise ValueError("heatmap must be a 2D NumPy array.")

    orig_u8 = np.clip(original_image, 0, 255).astype(np.uint8)
    target_h, target_w = orig_u8.shape[:2]

    clipped = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    resized_map = cv2.resize(
        clipped,
        (target_w, target_h),
        interpolation=cv2.INTER_CUBIC,
    )
    resized_map = np.clip(resized_map, 0.0, 1.0)

    heatmap_u8 = np.uint8(np.round(resized_map * 255.0))
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(orig_u8, 1.0 - alpha, heatmap_rgb, alpha, 0.0)
    return blended.astype(np.uint8)
