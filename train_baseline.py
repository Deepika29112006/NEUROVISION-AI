"""Reproducible baseline training script for NEUROVISION AI (Phase 3).

Trains a frozen-backbone EfficientNetB0 classifier on the ``train`` split from
``dataset_manifest.csv``, monitors the ``val`` split for early stopping and
best-checkpoint saving, and keeps the ``test`` split completely untouched.

Outputs:
    - ``models/efficientnet_b0_baseline_best.keras``
    - ``models/baseline_training_history.json``
    - ``models/baseline_training_history.csv``
    - ``screenshots/baseline_training_curves.png``

Safeguards:
    - Never modifies the original dataset or ``dataset_manifest.csv``.
    - Never loads, monitors, or evaluates the ``test`` split.
    - Never unfreezes the EfficientNetB0 backbone (baseline only).
    - Makes no claim of clinical diagnostic accuracy or patient-level separation.

Usage (Windows PowerShell, inside .venv):
    .\.venv\Scripts\python.exe -B train_baseline.py
"""

from __future__ import annotations

import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Reduce verbose INFO logging while preserving WARNING/ERROR messages.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import model as model_module
import preprocessing

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

CHECKPOINT_PATH = MODELS_DIR / "efficientnet_b0_baseline_best.keras"
HISTORY_JSON_PATH = MODELS_DIR / "baseline_training_history.json"
HISTORY_CSV_PATH = MODELS_DIR / "baseline_training_history.csv"
CURVES_PLOT_PATH = SCREENSHOTS_DIR / "baseline_training_curves.png"

IMAGE_SIZE: tuple[int, int] = (224, 224)
BATCH_SIZE = 16
MAX_EPOCHS = 15
LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 3
SEED = 42
USE_TRAIN_AUGMENTATION = True


def save_training_curves(
    history_dict: dict[str, list[float]],
    best_epoch_1based: int,
    output_path: Path,
) -> None:
    """Plot and save training vs. validation loss and accuracy curves."""
    epochs = list(range(1, len(history_dict["loss"]) + 1))

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Loss subplot
    ax_loss.plot(epochs, history_dict["loss"], marker="o", label="Train Loss")
    ax_loss.plot(epochs, history_dict["val_loss"], marker="s", label="Validation Loss")
    ax_loss.axvline(
        best_epoch_1based,
        color="#B85450",
        linestyle="--",
        linewidth=1.2,
        label=f"Best val_loss (epoch {best_epoch_1based})",
    )
    ax_loss.set_title("Loss per Epoch")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Sparse Categorical Crossentropy")
    ax_loss.set_xticks(epochs)
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend()

    # Accuracy subplot
    ax_acc.plot(epochs, history_dict["accuracy"], marker="o", label="Train Accuracy")
    ax_acc.plot(epochs, history_dict["val_accuracy"], marker="s", label="Validation Accuracy")
    ax_acc.axvline(
        best_epoch_1based,
        color="#B85450",
        linestyle="--",
        linewidth=1.2,
        label=f"Best val_loss (epoch {best_epoch_1based})",
    )
    ax_acc.set_title("Accuracy per Epoch")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Sparse Categorical Accuracy")
    ax_acc.set_xticks(epochs)
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.grid(True, linestyle="--", alpha=0.4)
    ax_acc.legend()

    fig.suptitle(
        "NEUROVISION AI - EfficientNetB0 Baseline (Frozen Backbone, Train vs Validation)",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_history_csv(history_dict: dict[str, list[float]], output_path: Path) -> None:
    """Save epoch-by-epoch training and validation metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_epochs = len(history_dict["loss"])
    fieldnames = ["epoch", "loss", "accuracy", "val_loss", "val_accuracy"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(num_epochs):
            writer.writerow(
                {
                    "epoch": idx + 1,
                    "loss": round(float(history_dict["loss"][idx]), 6),
                    "accuracy": round(float(history_dict["accuracy"][idx]), 6),
                    "val_loss": round(float(history_dict["val_loss"][idx]), 6),
                    "val_accuracy": round(float(history_dict["val_accuracy"][idx]), 6),
                }
            )


def main() -> int:
    """Run frozen-backbone EfficientNetB0 baseline training."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    seed_status = model_module.set_reproducible_seed(SEED)
    gpu_devices = [d.name for d in tf.config.list_physical_devices("GPU")]

    print("TRAINING CONFIGURATION")
    print("=" * 64)
    print(f"TensorFlow version : {tf.__version__}")
    print(f"Keras version      : {tf.keras.__version__}")
    print(f"GPU devices        : {gpu_devices if gpu_devices else 'None (CPU only)'}")
    print(f"Seed status        : {seed_status}")
    print(f"Backbone           : EfficientNetB0 (weights='imagenet', trainable_base=False)")
    print(f"Input size         : {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}x3 RGB float32 [0, 255]")
    print(f"Batch size         : {BATCH_SIZE}")
    print(f"Max epochs         : {MAX_EPOCHS}")
    print(f"Learning rate      : {LEARNING_RATE}")
    print(f"Train augmentation : {USE_TRAIN_AUGMENTATION} (conservative, train split only)")
    print(f"Early stopping     : monitor='val_loss', patience={EARLY_STOPPING_PATIENCE}, restore_best_weights=True")
    print(f"Checkpoint path    : {CHECKPOINT_PATH}")
    print("Test split status  : UNTOUCHED (never loaded or evaluated)")
    print("=" * 64, flush=True)

    # Strictly load ONLY train and val splits. Test split is never accessed.
    train_paths, _, _ = preprocessing.load_manifest_split(split="train", verify_files_exist=True)
    val_paths, _, _ = preprocessing.load_manifest_split(split="val", verify_files_exist=True)
    print(f"Loaded manifest splits: train={len(train_paths)}, val={len(val_paths)}", flush=True)

    train_ds = preprocessing.build_tf_dataset(
        split="train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
        augment=USE_TRAIN_AUGMENTATION,
        apply_efficientnet_preprocess=False,
    )
    val_ds = preprocessing.build_tf_dataset(
        split="val",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
        augment=False,
        apply_efficientnet_preprocess=False,
    )

    net = model_module.build_efficientnet_b0(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        num_classes=len(model_module.CLASS_NAMES),
        weights="imagenet",
        trainable_base=False,
        learning_rate=LEARNING_RATE,
        seed=SEED,
    )

    trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in net.trainable_weights)
    )
    non_trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in net.non_trainable_weights)
    )
    print(
        f"Model built: total={trainable_params + non_trainable_params:,}, "
        f"trainable={trainable_params:,}, non_trainable={non_trainable_params:,}",
        flush=True,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(CHECKPOINT_PATH),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
    ]

    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    fit_history = net.fit(
        train_ds,
        validation_data=val_ds,
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    finished_at = datetime.now().isoformat(timespec="seconds")

    history_dict: dict[str, list[float]] = {
        key: [float(v) for v in values]
        for key, values in fit_history.history.items()
    }

    val_losses = history_dict["val_loss"]
    best_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
    best_epoch = best_idx + 1
    epochs_ran = len(val_losses)

    # Confirm the best checkpoint saved on disk matches our best validation metrics.
    best_model = tf.keras.models.load_model(CHECKPOINT_PATH)
    val_eval_loss, val_eval_acc = best_model.evaluate(val_ds, verbose=0)

    save_history_csv(history_dict, HISTORY_CSV_PATH)
    save_training_curves(history_dict, best_epoch, CURVES_PLOT_PATH)

    summary_payload: dict[str, Any] = {
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": elapsed_sec,
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "gpu_devices": gpu_devices,
        "config": {
            "model": "EfficientNetB0",
            "backbone_trainable": False,
            "weights": "imagenet",
            "image_size": list(IMAGE_SIZE),
            "color_mode": "RGB",
            "input_range": "[0.0, 255.0] float32 (internal Rescaling/Normalization)",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "epochs_ran": epochs_ran,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "loss": "SparseCategoricalCrossentropy",
            "train_augmentation": USE_TRAIN_AUGMENTATION,
            "early_stopping": {
                "monitor": "val_loss",
                "patience": EARLY_STOPPING_PATIENCE,
                "restore_best_weights": True,
            },
            "random_seed": SEED,
            "class_names": list(model_module.CLASS_NAMES),
            "train_count": len(train_paths),
            "val_count": len(val_paths),
            "test_split_touched": False,
        },
        "best_epoch": best_epoch,
        "best_epoch_metrics": {
            "train_loss": history_dict["loss"][best_idx],
            "train_accuracy": history_dict["accuracy"][best_idx],
            "val_loss": history_dict["val_loss"][best_idx],
            "val_accuracy": history_dict["val_accuracy"][best_idx],
        },
        "final_epoch_metrics": {
            "epoch": epochs_ran,
            "train_loss": history_dict["loss"][-1],
            "train_accuracy": history_dict["accuracy"][-1],
            "val_loss": history_dict["val_loss"][-1],
            "val_accuracy": history_dict["val_accuracy"][-1],
        },
        "reloaded_best_checkpoint_val_metrics": {
            "val_loss": float(val_eval_loss),
            "val_accuracy": float(val_eval_acc),
        },
        "artifacts": {
            "best_checkpoint": str(CHECKPOINT_PATH),
            "history_json": str(HISTORY_JSON_PATH),
            "history_csv": str(HISTORY_CSV_PATH),
            "training_curves_png": str(CURVES_PLOT_PATH),
        },
        "history": history_dict,
    }
    HISTORY_JSON_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\nEPOCH-BY-EPOCH HISTORY")
    print("=" * 64)
    print(f"{'Epoch':>5} {'Train Loss':>12} {'Train Acc':>11} {'Val Loss':>11} {'Val Acc':>10}")
    print("-" * 55)
    for i in range(epochs_ran):
        marker = " *" if (i + 1) == best_epoch else ""
        print(
            f"{i + 1:>5} "
            f"{history_dict['loss'][i]:>12.5f} "
            f"{history_dict['accuracy'][i]:>11.5f} "
            f"{history_dict['val_loss'][i]:>11.5f} "
            f"{history_dict['val_accuracy'][i]:>10.5f}"
            f"{marker}"
        )

    print("\nSUMMARY")
    print("=" * 64)
    print(f"Elapsed time (seconds)      : {elapsed_sec:.2f}")
    print(f"Epochs completed            : {epochs_ran} / {MAX_EPOCHS}")
    print(f"Best epoch (min val_loss)   : {best_epoch}")
    print(f"Best val_loss               : {history_dict['val_loss'][best_idx]:.5f}")
    print(f"Best val_accuracy           : {history_dict['val_accuracy'][best_idx]:.5f}")
    print(f"Reloaded checkpoint val_loss: {val_eval_loss:.5f}")
    print(f"Reloaded checkpoint val_acc : {val_eval_acc:.5f}")
    print(f"Saved checkpoint            : {CHECKPOINT_PATH}")
    print(f"Saved history JSON          : {HISTORY_JSON_PATH}")
    print(f"Saved history CSV           : {HISTORY_CSV_PATH}")
    print(f"Saved curves plot           : {CURVES_PLOT_PATH}")
    print("Test split status           : UNTOUCHED (no test evaluation performed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
