"""MRI image preprocessing module for NEUROVISION AI (Phase 3 Step 2).

Provides reproducible image loading, RGB conversion, resizing, manifest split
loading, and TensorFlow ``tf.data.Dataset`` construction for the four-class
brain MRI classification pipeline:
    - glioma
    - meningioma
    - notumor
    - pituitary

Important EfficientNetB0 normalization note:
    Modern TensorFlow/Keras (Keras 2.x/3.x with TF >= 2.10) ``EfficientNetB0``
    includes internal ``Rescaling`` and ``Normalization`` layers inside the
    application graph and expects raw ``float32`` RGB pixel intensities in
    ``[0.0, 255.0]``. Therefore this module deliberately does NOT divide pixels
    by ``255.0`` by default, preventing double normalization.

Safeguards:
    - Never modifies, moves, or deletes original dataset images.
    - Never modifies ``dataset_manifest.csv``.
    - Keeps ``train``, ``val``, and ``test`` splits strictly separate.
    - Does not assume patient-level separation or clinical diagnosis capability.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = Path(
   r"C:\Users\uppud\Downloads\Mars-Shot-X-Dataset--main\Mars-Shot-X-Dataset--main\Training"
)
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "dataset_manifest.csv"
DEFAULT_IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_SEED = 42
SUPPORTED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# Canonical sorted class order matching dataset_manifest.csv and preprocessing_config.json.
CLASS_NAMES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}
VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")
REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_path",
    "class_name",
    "image_width",
    "image_height",
    "color_mode",
    "duplicate_group",
    "split",
)


def load_mri_image(image_source: Path | str | Any) -> np.ndarray:
    """Load an MRI image safely and convert any color mode to 3-channel RGB.

    Handles grayscale (``L``), palette (``P``), ``RGBA``, ``RGB``, and other
    Pillow-supported modes consistently by converting to ``RGB``.

    Args:
        image_source: File path or file-like upload object (e.g. Streamlit upload).

    Returns:
        ``uint8`` NumPy array of shape ``(height, width, 3)`` in RGB order.

    Raises:
        FileNotFoundError: If ``image_source`` is a path that does not exist.
        ValueError: If the image is corrupted, unreadable, or empty.
    """
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.is_file():
            raise FileNotFoundError(f"MRI image file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension '{path.suffix}' for file: {path}"
            )
        source_to_open: Any = path
    else:
        if image_source is None:
            raise ValueError("image_source must not be None.")
        if hasattr(image_source, "seek"):
            image_source.seek(0)
        source_to_open = image_source

    try:
        with Image.open(source_to_open) as img:
            img.load()
            rgb_img = img.convert("RGB")
            array = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Failed to read MRI image '{image_source}': {exc}") from exc

    if array.size == 0 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(
            f"Unexpected decoded RGB image shape {array.shape} for '{image_source}'."
        )
    return array


def resize_and_normalize(
    image: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    apply_efficientnet_preprocess: bool = False,
) -> np.ndarray:
    """Resize an RGB image to ``target_size`` as ``float32`` without double-scaling.

    Args:
        image: Input NumPy array of shape ``(H, W, 3)`` or ``(H, W)``.
        target_size: Target ``(height, width)`` expected by EfficientNetB0.
        apply_efficientnet_preprocess: When ``True``, applies
            ``keras.applications.efficientnet.preprocess_input``. Keep ``False``
            when the loaded ``EfficientNetB0`` graph already includes its
            built-in ``Rescaling``/``Normalization`` layers (standard in modern
            TensorFlow/Keras).

    Returns:
        ``float32`` NumPy array of shape ``(target_h, target_w, 3)``.

    Raises:
        ValueError: If ``image`` is empty, malformed, or ``target_size`` is invalid.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image array must be a non-empty NumPy array.")
    if (
        len(target_size) != 2
        or target_size[0] <= 0
        or target_size[1] <= 0
    ):
        raise ValueError(f"target_size must be positive (height, width); got {target_size}.")

    target_h, target_w = int(target_size[0]), int(target_size[1])

    # Safely promote grayscale 2D arrays or drop extra alpha channels if called directly.
    if image.ndim == 2:
        pil_img = Image.fromarray(image).convert("RGB")
    elif image.ndim == 3:
        pil_img = Image.fromarray(image).convert("RGB")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

    # Pillow expects (width, height).
    resized = pil_img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if apply_efficientnet_preprocess:
        from tensorflow.keras.applications.efficientnet import preprocess_input

        arr = preprocess_input(arr)

    return arr


def preprocess_for_model(
    image_source: Path | str | Any,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    apply_efficientnet_preprocess: bool = False,
) -> np.ndarray:
    """Load, convert to RGB, resize, and batch one MRI image for inference.

    Returns:
        ``float32`` array of shape ``(1, target_h, target_w, 3)`` in ``[0, 255]``
        (unless ``apply_efficientnet_preprocess=True``).
    """
    rgb_image = load_mri_image(image_source)
    resized = resize_and_normalize(
        rgb_image,
        target_size=target_size,
        apply_efficientnet_preprocess=apply_efficientnet_preprocess,
    )
    return np.expand_dims(resized, axis=0)


def load_manifest_split(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    split: str = "train",
    verify_files_exist: bool = True,
) -> tuple[list[Path], list[int], list[str]]:
    """Read one validated split strictly from ``dataset_manifest.csv``.

    Args:
        manifest_path: Path to ``dataset_manifest.csv`` (read-only).
        dataset_dir: Root directory containing the original MRI class folders.
        split: One of ``"train"``, ``"val"``, or ``"test"``.
        verify_files_exist: Verify every selected image resolves on disk.

    Returns:
        Tuple ``(image_paths, label_indices, class_names)`` for the requested split.

    Raises:
        FileNotFoundError: If the manifest CSV, dataset directory, or any image is missing.
        ValueError: If ``split`` is invalid, columns are missing, or labels are invalid.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'. Expected one of {VALID_SPLITS}.")

    manifest_file = Path(manifest_path).resolve()
    root_dir = Path(dataset_dir).resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_file}")
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root_dir}")

    image_paths: list[Path] = []
    label_indices: list[int] = []
    labels: list[str] = []
    missing_files: list[str] = []

    with manifest_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in fieldnames]
        if missing_cols:
            raise ValueError(f"Manifest CSV is missing required columns: {missing_cols}")

        for row_num, row in enumerate(reader, start=2):
            row_split = (row.get("split") or "").strip()
            if row_split not in VALID_SPLITS:
                raise ValueError(
                    f"Invalid split value '{row_split}' at manifest row {row_num}."
                )
            if row_split != split:
                continue

            class_name = (row.get("class_name") or "").strip()
            if class_name not in CLASS_TO_INDEX:
                raise ValueError(
                    f"Invalid class_name '{class_name}' at manifest row {row_num}. "
                    f"Expected one of {CLASS_NAMES}."
                )

            rel_path = (row.get("image_path") or "").strip()
            if not rel_path:
                raise ValueError(f"Empty image_path at manifest row {row_num}.")

            full_path = (root_dir / Path(*rel_path.split("/"))).resolve()
            try:
                full_path.relative_to(root_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Path escapes dataset root at manifest row {row_num}: {rel_path}"
                ) from exc

            if verify_files_exist and not full_path.is_file():
                missing_files.append(rel_path)
                continue

            image_paths.append(full_path)
            label_indices.append(CLASS_TO_INDEX[class_name])
            labels.append(class_name)

    if missing_files:
        preview = ", ".join(missing_files[:5])
        raise FileNotFoundError(
            f"{len(missing_files)} image(s) missing for split '{split}'. Sample: {preview}"
        )

    if not image_paths:
        raise ValueError(f"No rows found for split '{split}' in {manifest_file}.")

    return image_paths, label_indices, labels


def build_tf_dataset(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    split: str = "train",
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    shuffle: bool | None = None,
    seed: int = DEFAULT_SEED,
    augment: bool = False,
    apply_efficientnet_preprocess: bool = False,
) -> Any:
    """Build a TensorFlow ``tf.data.Dataset`` for a single manifest split.

    Enforces separation of splits:
        - ``shuffle`` defaults to ``True`` for ``"train"`` only, and ``False``
          for ``"val"`` and ``"test"``.
        - ``augment=True`` is rejected for ``"val"`` and ``"test"`` splits.
        - Uses ``tf.numpy_function`` around Pillow-based RGB decoding so all
          dataset modes (``L``, ``P``, ``RGB``, ``RGBA``) are converted safely
          and identically to inference.

    Args:
        manifest_path: Path to ``dataset_manifest.csv``.
        dataset_dir: Root path to the extracted original ``Training`` directory.
        split: One of ``"train"``, ``"val"``, or ``"test"``.
        image_size: Target ``(height, width)``, default ``(224, 224)``.
        batch_size: Mini-batch size.
        shuffle: Optional override for shuffling (default ``split == "train"``).
        seed: Reproducible shuffle/augmentation seed.
        augment: Apply conservative training-only augmentation when ``True``.
        apply_efficientnet_preprocess: Keep ``False`` if ``EfficientNetB0`` has
            internal preprocessing layers (avoids double normalization).

    Returns:
        Batched ``tf.data.Dataset`` yielding ``(images, labels)`` where
        ``images`` has shape ``(batch, H, W, 3)`` (``float32``) and ``labels``
        are integer class indices in ``0..3``.
    """
    if split != "train" and augment:
        raise ValueError(
            f"Data augmentation is forbidden on the '{split}' split. "
            "Enable augmentation only for 'train'."
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive; got {batch_size}.")

    import tensorflow as tf

    image_paths, label_indices, _ = load_manifest_split(
        manifest_path=manifest_path,
        dataset_dir=dataset_dir,
        split=split,
        verify_files_exist=True,
    )

    path_strings = [str(p) for p in image_paths]
    target_h, target_w = int(image_size[0]), int(image_size[1])

    def _load_and_resize_py(path_bytes: bytes) -> np.ndarray:
        path_str = path_bytes.decode("utf-8")
        rgb = load_mri_image(path_str)
        return resize_and_normalize(
            rgb,
            target_size=(target_h, target_w),
            apply_efficientnet_preprocess=apply_efficientnet_preprocess,
        )

    def _map_fn(path_tensor: Any, label_tensor: Any) -> tuple[Any, Any]:
        image_tensor = tf.numpy_function(
            func=_load_and_resize_py,
            inp=[path_tensor],
            Tout=tf.float32,
        )
        image_tensor.set_shape((target_h, target_w, 3))
        label_tensor = tf.cast(label_tensor, tf.int32)
        return image_tensor, label_tensor

    ds = tf.data.Dataset.from_tensor_slices((path_strings, label_indices))
    should_shuffle = (split == "train") if shuffle is None else shuffle
    if should_shuffle:
        ds = ds.shuffle(
            buffer_size=len(path_strings),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)

    if augment and split == "train":
        # Conservative brain-MRI augmentation matching preprocessing_config.json.
        aug_pipeline = tf.keras.Sequential(
            [
                tf.keras.layers.RandomRotation(factor=10.0 / 360.0, seed=seed),
                tf.keras.layers.RandomZoom(height_factor=0.08, width_factor=0.08, seed=seed),
                tf.keras.layers.RandomTranslation(
                    height_factor=0.05, width_factor=0.05, seed=seed
                ),
            ],
            name="train_mri_augmentation",
        )
        ds = ds.batch(batch_size).map(
            lambda x, y: (aug_pipeline(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.batch(batch_size)

    return ds.prefetch(tf.data.AUTOTUNE)
