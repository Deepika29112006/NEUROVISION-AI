"""Model evaluation module for NEUROVISION AI (Phase 4).

Computes classification metrics, confusion matrices, Plotly interactive charts,
and Matplotlib confusion matrix PNGs strictly from real held-out evaluation
outputs.

Running this module directly executes the approved single-pass evaluation of
``models/efficientnet_b0_baseline_best.keras`` on the held-out ``test`` split
from ``dataset_manifest.csv`` without retraining, modifying the dataset, or
tuning any hyperparameters.

Outputs (when executed on the held-out test split):
    - ``reports/test_evaluation_metrics.json``
    - ``reports/test_evaluation_metrics.csv``
    - ``screenshots/test_confusion_matrix.png``
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import model as model_module
import preprocessing

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "efficientnet_b0_baseline_best.keras"
METRICS_JSON_PATH = REPORTS_DIR / "test_evaluation_metrics.json"
METRICS_CSV_PATH = REPORTS_DIR / "test_evaluation_metrics.csv"
CONFUSION_MATRIX_PNG_PATH = SCREENSHOTS_DIR / "test_confusion_matrix.png"

IMAGE_SIZE: tuple[int, int] = (224, 224)
BATCH_SIZE = 16


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file strictly read-only."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = model_module.CLASS_NAMES,
) -> dict[str, Any]:
    """Compute standard classification metrics from aligned labels.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        class_names: Ordered class names matching index order.

    Returns:
        Dictionary containing accuracy, confusion matrix, per-class metrics,
        macro averages, and weighted averages.
    """
    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("y_true and y_pred must be non-empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    labels_idx = list(range(len(class_names)))
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    overall_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_idx)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels_idx,
        zero_division=0,
    )
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for i, name in enumerate(class_names):
        per_class[str(name)] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1_score": float(f1[i]),
            "support": int(sup[i]),
        }

    return {
        "total_samples": int(len(y_true_arr)),
        "overall_accuracy": overall_acc,
        "correct_predictions": int(np.sum(y_true_arr == y_pred_arr)),
        "incorrect_predictions": int(np.sum(y_true_arr != y_pred_arr)),
        "class_names": list(class_names),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "macro_avg": {
            "precision": float(macro_prec),
            "recall": float(macro_rec),
            "f1_score": float(macro_f1),
            "support": int(len(y_true_arr)),
        },
        "weighted_avg": {
            "precision": float(weighted_prec),
            "recall": float(weighted_rec),
            "f1_score": float(weighted_f1),
            "support": int(len(y_true_arr)),
        },
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)),
    }


def build_confusion_matrix_figure(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = model_module.CLASS_NAMES,
) -> Any:
    """Create an interactive Plotly confusion matrix figure from real predictions."""
    import plotly.graph_objects as go

    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=list(class_names),
            y=list(class_names),
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix (Held-Out Evaluation)",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def save_confusion_matrix_png(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    output_path: Path,
    total_samples: int,
    test_accuracy: float,
) -> None:
    """Save a clearly labelled Matplotlib confusion matrix PNG (counts + row %)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm_arr.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_arr, dtype=np.float64),
        where=row_sums != 0,
    ) * 100.0

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=10)

    n_classes = len(class_names)
    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_names, fontsize=10.5)
    ax.set_yticklabels(class_names, fontsize=10.5)
    ax.set_xlabel("Predicted Class", fontsize=11.5, labelpad=8)
    ax.set_ylabel("True Class", fontsize=11.5, labelpad=8)
    ax.set_title(
        "NEUROVISION AI - Held-Out Test Confusion Matrix\n"
        f"EfficientNetB0 Baseline (Epoch 7) | n={total_samples} | Accuracy={test_accuracy * 100:.2f}%",
        fontsize=12,
        pad=14,
    )

    for i in range(n_classes):
        for j in range(n_classes):
            pct = cm_pct[i, j]
            text_color = "white" if pct >= 55.0 else "#1A1A1A"
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_metrics_csv(
    metrics: dict[str, Any],
    test_loss: float,
    output_path: Path,
) -> None:
    """Save per-class, macro, weighted, and overall evaluation metrics to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["label", "precision", "recall", "f1_score", "support", "accuracy", "loss"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for cls_name, vals in metrics["per_class"].items():
            writer.writerow(
                {
                    "label": cls_name,
                    "precision": round(float(vals["precision"]), 6),
                    "recall": round(float(vals["recall"]), 6),
                    "f1_score": round(float(vals["f1_score"]), 6),
                    "support": int(vals["support"]),
                    "accuracy": "",
                    "loss": "",
                }
            )
        writer.writerow(
            {
                "label": "macro_avg",
                "precision": round(float(metrics["macro_avg"]["precision"]), 6),
                "recall": round(float(metrics["macro_avg"]["recall"]), 6),
                "f1_score": round(float(metrics["macro_avg"]["f1_score"]), 6),
                "support": int(metrics["macro_avg"]["support"]),
                "accuracy": "",
                "loss": "",
            }
        )
        writer.writerow(
            {
                "label": "weighted_avg",
                "precision": round(float(metrics["weighted_avg"]["precision"]), 6),
                "recall": round(float(metrics["weighted_avg"]["recall"]), 6),
                "f1_score": round(float(metrics["weighted_avg"]["f1_score"]), 6),
                "support": int(metrics["weighted_avg"]["support"]),
                "accuracy": "",
                "loss": "",
            }
        )
        writer.writerow(
            {
                "label": "overall",
                "precision": "",
                "recall": "",
                "f1_score": "",
                "support": int(metrics["total_samples"]),
                "accuracy": round(float(metrics["overall_accuracy"]), 6),
                "loss": round(float(test_loss), 6),
            }
        )


def run_held_out_test_evaluation(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    manifest_path: Path = preprocessing.DEFAULT_MANIFEST_PATH,
    dataset_dir: Path = preprocessing.DEFAULT_DATASET_DIR,
    batch_size: int = BATCH_SIZE,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> dict[str, Any]:
    """Run a single-pass evaluation strictly on the held-out test split."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
    import tensorflow as tf

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Saved model checkpoint not found: {checkpoint_path}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load and strictly validate ONLY the test split.
    test_paths, test_labels, test_class_names = preprocessing.load_manifest_split(
        manifest_path=manifest_path,
        dataset_dir=dataset_dir,
        split="test",
        verify_files_exist=True,
    )
    unique_test_paths = {str(p) for p in test_paths}
    if len(unique_test_paths) != len(test_paths):
        raise ValueError("Duplicate paths detected within the test split!")

    checkpoint_sha256 = compute_file_sha256(checkpoint_path)
    checkpoint_size = checkpoint_path.stat().st_size

    loaded_model = model_module.load_trained_model(checkpoint_path)

    # Deterministic, unshuffled, unaugmented dataset over the 826 test images.
    test_ds = preprocessing.build_tf_dataset(
        manifest_path=manifest_path,
        dataset_dir=dataset_dir,
        split="test",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        apply_efficientnet_preprocess=False,
    )

    started_at = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    # Single forward pass across the entire held-out test split (exactly once).
    y_probs_list: list[np.ndarray] = []
    y_true_batches: list[np.ndarray] = []
    for batch_x, batch_y in test_ds:
        batch_probs = loaded_model(batch_x, training=False).numpy()
        y_probs_list.append(batch_probs)
        y_true_batches.append(batch_y.numpy())

    elapsed_sec = round(time.perf_counter() - t0, 2)
    finished_at = datetime.now().isoformat(timespec="seconds")

    y_probs = np.concatenate(y_probs_list, axis=0)
    y_true_arr = np.concatenate(y_true_batches, axis=0)
    y_pred_arr = np.argmax(y_probs, axis=1)

    if len(y_true_arr) != len(test_paths) or len(y_pred_arr) != len(test_paths):
        raise RuntimeError(
            f"Evaluation count mismatch: expected {len(test_paths)}, "
            f"got y_true={len(y_true_arr)}, y_pred={len(y_pred_arr)}"
        )
    if not np.array_equal(y_true_arr, np.asarray(test_labels, dtype=np.int32)):
        raise RuntimeError("Decoded batch labels do not match manifest test label order!")

    # Compute exact SparseCategoricalCrossentropy loss from the single-pass probabilities.
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    test_loss = float(loss_fn(y_true_arr, y_probs).numpy())

    metrics = evaluate_predictions(
        y_true=y_true_arr.tolist(),
        y_pred=y_pred_arr.tolist(),
        class_names=model_module.CLASS_NAMES,
    )

    save_confusion_matrix_png(
        cm=metrics["confusion_matrix"],
        class_names=model_module.CLASS_NAMES,
        output_path=CONFUSION_MATRIX_PNG_PATH,
        total_samples=metrics["total_samples"],
        test_accuracy=metrics["overall_accuracy"],
    )
    save_metrics_csv(metrics, test_loss, METRICS_CSV_PATH)

    payload: dict[str, Any] = {
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": elapsed_sec,
        "evaluation_passes": 1,
        "model_checkpoint": str(checkpoint_path),
        "checkpoint_epoch": 7,
        "checkpoint_selection_criterion": "lowest val_loss (0.419084)",
        "checkpoint_size_bytes": checkpoint_size,
        "checkpoint_sha256": checkpoint_sha256,
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")],
        "evaluation_config": {
            "split": "test",
            "manifest_path": str(manifest_path),
            "dataset_dir": str(dataset_dir),
            "image_size": list(image_size),
            "color_mode": "RGB",
            "input_range": "[0.0, 255.0] float32 (internal Rescaling/Normalization)",
            "batch_size": batch_size,
            "shuffle": False,
            "augment": False,
            "loss_function": "SparseCategoricalCrossentropy(from_logits=False)",
            "retrained_or_finetuned": False,
            "used_for_tuning_or_selection": False,
        },
        "verification": {
            "manifest_test_count": len(test_paths),
            "unique_test_paths": len(unique_test_paths),
            "samples_evaluated": int(len(y_true_arr)),
            "label_order_matches_manifest": True,
            "evaluated_exactly_once": True,
            "missing_images": 0,
            "class_counts_in_test": {
                cls: int(test_class_names.count(cls)) for cls in model_module.CLASS_NAMES
            },
        },
        "test_loss": test_loss,
        "metrics": metrics,
        "artifacts": {
            "metrics_json": str(METRICS_JSON_PATH),
            "metrics_csv": str(METRICS_CSV_PATH),
            "confusion_matrix_png": str(CONFUSION_MATRIX_PNG_PATH),
        },
        "disclaimer": (
            "Held-out image-level benchmark evaluation only. Does NOT represent "
            "clinical diagnostic accuracy or patient-level generalization."
        ),
    }
    METRICS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    """CLI entry point for single-pass Phase 4 held-out test evaluation."""
    payload = run_held_out_test_evaluation()
    m = payload["metrics"]

    print("PHASE 4 - HELD-OUT TEST EVALUATION REPORT")
    print("=" * 64)
    print(f"Checkpoint      : {payload['model_checkpoint']} (Epoch {payload['checkpoint_epoch']})")
    print(f"Checkpoint SHA  : {payload['checkpoint_sha256']}")
    print(f"Test images     : {payload['verification']['samples_evaluated']} (unique={payload['verification']['unique_test_paths']})")
    print(f"Eval passes     : {payload['evaluation_passes']} (exact single pass)")
    print(f"Elapsed time    : {payload['elapsed_seconds']:.2f} s")
    print(f"Test loss       : {payload['test_loss']:.5f}")
    print(f"Test accuracy   : {m['overall_accuracy']:.5f} ({m['overall_accuracy'] * 100:.2f}%)")
    print(f"Correct / Total : {m['correct_predictions']} / {m['total_samples']}")
    print(f"Macro F1        : {m['macro_f1']:.5f}")
    print(f"Weighted F1     : {m['weighted_f1']:.5f}")

    print("\nPER-CLASS METRICS")
    print("-" * 58)
    print(f"{'Class':<14} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>9}")
    print("-" * 58)
    for cls, vals in m["per_class"].items():
        print(
            f"{cls:<14} {vals['precision']:>10.5f} {vals['recall']:>10.5f} "
            f"{vals['f1_score']:>10.5f} {vals['support']:>9d}"
        )
    print("-" * 58)
    print(
        f"{'Macro Avg':<14} {m['macro_avg']['precision']:>10.5f} {m['macro_avg']['recall']:>10.5f} "
        f"{m['macro_avg']['f1_score']:>10.5f} {m['macro_avg']['support']:>9d}"
    )
    print(
        f"{'Weighted Avg':<14} {m['weighted_avg']['precision']:>10.5f} {m['weighted_avg']['recall']:>10.5f} "
        f"{m['weighted_avg']['f1_score']:>10.5f} {m['weighted_avg']['support']:>9d}"
    )

    print("\nCONFUSION MATRIX (rows=True, cols=Predicted)")
    print("-" * 58)
    header = " " * 14 + "".join(f"{c:>11}" for c in m["class_names"])
    print(header)
    for row_label, row_vals in zip(m["class_names"], m["confusion_matrix"]):
        print(f"{row_label:<14}" + "".join(f"{v:>11d}" for v in row_vals))

    print("\nSAVED ARTIFACTS")
    print("-" * 58)
    for k, v in payload["artifacts"].items():
        print(f"{k:<22}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
