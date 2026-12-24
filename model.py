"""AI model building, loading, and prediction module for NEUROVISION AI.

Encapsulates TensorFlow/Keras EfficientNetB0 architecture construction,
reproducible seeding, version/preprocessing checks, model discovery, loading,
and inference cleanly separated from the Streamlit UI in ``app.py``.

Phase 3 Step 2 Status:
    Implements the EfficientNetB0 architecture builder and helpers only.
    No model training is executed and no predictions are fabricated.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SUPPORTED_MODEL_EXTENSIONS = (".keras", ".h5")

CLASS_NAMES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
DEFAULT_INPUT_SHAPE: tuple[int, int, int] = (224, 224, 3)
DEFAULT_SEED = 42


def set_reproducible_seed(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Set deterministic seeds for Python, NumPy, and (if installed) TensorFlow.

    Args:
        seed: Integer random seed (default ``42``).

    Returns:
        Dictionary summarizing which RNG backends were seeded.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    status: dict[str, Any] = {
        "seed": seed,
        "python_random": True,
        "numpy": True,
        "tensorflow": False,
        "keras": False,
    }

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        tf.keras.utils.set_random_seed(seed)
        status["tensorflow"] = True
        status["keras"] = True
    except ImportError:
        status["note"] = "TensorFlow/Keras not installed; only Python and NumPy seeded."

    return status


def get_tf_keras_versions() -> dict[str, Any]:
    """Inspect installed TensorFlow/Keras versions and EfficientNet preprocessing info.

    Does not install packages or download model weights.
    """
    info: dict[str, Any] = {
        "tensorflow_installed": False,
        "tensorflow_version": None,
        "keras_installed": False,
        "keras_version": None,
        "efficientnet_has_internal_rescaling": None,
        "recommended_input_range": None,
    }

    try:
        import tensorflow as tf

        info["tensorflow_installed"] = True
        info["tensorflow_version"] = getattr(tf, "__version__", "unknown")
        info["keras_installed"] = True
        info["keras_version"] = getattr(tf.keras, "__version__", "unknown")

        # Inspect architecture without downloading ImageNet weights.
        probe = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=None,
            input_shape=DEFAULT_INPUT_SHAPE,
        )
        layer_classes = {layer.__class__.__name__.lower() for layer in probe.layers}
        has_rescaling = "rescaling" in layer_classes or "normalization" in layer_classes
        info["efficientnet_has_internal_rescaling"] = has_rescaling
        info["recommended_input_range"] = (
            "[0.0, 255.0] float32 (do NOT divide by 255 externally)"
            if has_rescaling
            else "Apply tf.keras.applications.efficientnet.preprocess_input"
        )
    except ImportError as exc:
        info["error"] = f"TensorFlow/Keras not available: {exc}"

    return info


def build_efficientnet_b0(
    input_shape: tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    num_classes: int = len(CLASS_NAMES),
    weights: str | None = "imagenet",
    trainable_base: bool = False,
    dropout_rate: float = 0.3,
    dense_units: int = 256,
    learning_rate: float = 1e-4,
    seed: int = DEFAULT_SEED,
) -> Any:
    """Build and compile an EfficientNetB0 classifier for 4-class brain MRI review.

    Architecture:
        Input(224, 224, 3)  [float32 RGB in [0, 255]]
        -> EfficientNetB0(include_top=False, weights="imagenet")
        -> GlobalAveragePooling2D
        -> BatchNormalization
        -> Dropout(dropout_rate)
        -> Dense(dense_units, activation="relu")
        -> Dropout(max(0.1, dropout_rate - 0.1))
        -> Dense(num_classes, activation="softmax")

    Notes:
        - Does NOT train the model.
        - Avoids double normalization by relying on EfficientNetB0's internal
          ``Rescaling`` / ``Normalization`` layers (verified at runtime).
        - Outputs are research/decision-support probabilities only, NOT a
          clinical diagnosis.

    Args:
        input_shape: Input tensor shape ``(height, width, channels)``.
        num_classes: Number of target classes (default ``4``).
        weights: Pretrained weights argument (``"imagenet"`` or ``None``).
        trainable_base: Freeze ImageNet backbone by default for baseline transfer learning.
        dropout_rate: Primary dropout rate after pooling.
        dense_units: Hidden dense layer width in the classification head.
        learning_rate: Adam optimizer learning rate.
        seed: Reproducible seed set before building the model.

    Returns:
        Compiled ``tf.keras.Model`` instance ready for later training approval.
    """
    if len(input_shape) != 3 or input_shape[2] != 3:
        raise ValueError(
            f"EfficientNetB0 expects a 3-channel RGB input shape (H, W, 3); got {input_shape}."
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2; got {num_classes}.")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in [0.0, 1.0); got {dropout_rate}.")

    set_reproducible_seed(seed)

    import tensorflow as tf
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=input_shape, name="mri_rgb_input")

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
    )
    base_model.trainable = trainable_base

    # Guard against accidental external scaling assumptions by checking layers.
    base_layer_types = {layer.__class__.__name__.lower() for layer in base_model.layers}
    if "rescaling" not in base_layer_types:
        x = tf.keras.applications.efficientnet.preprocess_input(inputs)
        base_model = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=weights,
            input_tensor=x,
        )
        base_model.trainable = trainable_base

    head = layers.GlobalAveragePooling2D(name="gap")(base_model.output)
    head = layers.BatchNormalization(name="head_bn")(head)
    head = layers.Dropout(dropout_rate, name="head_dropout_1")(head)
    head = layers.Dense(dense_units, activation="relu", name="head_dense")(head)
    head = layers.Dropout(max(0.1, dropout_rate - 0.1), name="head_dropout_2")(head)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(head)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="neurovision_efficientnet_b0",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def list_available_models(models_dir: Path = MODELS_DIR) -> list[Path]:
    """Return sorted paths to saved Keras model files in ``models_dir``."""
    if not models_dir.exists():
        return []
    return sorted(
        path
        for path in models_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS
    )


def load_trained_model(model_path: Path | str | None = None) -> Any:
    """Load a trained TensorFlow/Keras model from disk.

    Args:
        model_path: Explicit path to a ``.keras`` or ``.h5`` model file. When
            omitted, loads the first saved model in ``models/``.

    Raises:
        FileNotFoundError: If no trained model file exists at the target path.
        ImportError: If TensorFlow is not installed in the active environment.
    """
    if model_path is None:
        available = list_available_models()
        if not available:
            raise FileNotFoundError(
                f"No trained model files ({', '.join(SUPPORTED_MODEL_EXTENSIONS)}) "
                f"were found in {MODELS_DIR}."
            )
        target_path = available[0]
    else:
        target_path = Path(model_path)
        if not target_path.is_file():
            raise FileNotFoundError(f"Model file not found: {target_path}")

    import tensorflow as tf

    return tf.keras.models.load_model(target_path)


def predict_image(
    model: Any,
    preprocessed_image: np.ndarray,
    class_names: list[str] | tuple[str, ...] | None = CLASS_NAMES,
) -> dict[str, Any]:
    """Run real inference on one preprocessed MRI image batch.

    Never fabricates predictions; requires a real loaded Keras model.

    Args:
        model: Loaded/trained TensorFlow/Keras model instance.
        preprocessed_image: Array of shape ``(1, 224, 224, 3)`` (float32).
        class_names: Ordered class names matching the model output dimension.

    Returns:
        Dictionary containing predicted class, confidence, and probability map.
    """
    if model is None:
        raise ValueError("A loaded model instance is required for inference.")
    if preprocessed_image is None or preprocessed_image.size == 0:
        raise ValueError("A non-empty preprocessed image array is required.")
    if preprocessed_image.ndim != 4 or preprocessed_image.shape[0] != 1:
        raise ValueError(
            f"Expected batched image tensor of shape (1, H, W, 3); got {preprocessed_image.shape}."
        )

    probs = np.asarray(model.predict(preprocessed_image, verbose=0)[0], dtype=np.float32)
    labels = tuple(class_names) if class_names is not None else tuple(
        f"class_{i}" for i in range(len(probs))
    )
    if len(labels) != len(probs):
        raise ValueError(
            f"Length of class_names ({len(labels)}) does not match model outputs ({len(probs)})."
        )

    top_idx = int(np.argmax(probs))
    return {
        "predicted_class": labels[top_idx],
        "predicted_index": top_idx,
        "confidence": float(probs[top_idx]),
        "probabilities": {label: float(prob) for label, prob in zip(labels, probs)},
    }
