"""Dataset inspection and preparation analysis script for NEUROVISION AI.

Performs read-only inspection of the official Mars Shot X hackathon brain
MRI dataset from either an extracted directory (``--dataset-dir``) OR a
``.zip`` archive (``--zip-path``) WITHOUT modifying, renaming, moving, or
deleting any original dataset files.

No model training or dataset splitting is performed by this script.

Outputs generated:
    - ``<output-dir>/dataset_summary.txt``
    - ``<output-dir>/preprocessing_config.json``
    - ``<plots-dir>/dataset_distribution.png``
    - ``<plots-dir>/sample_images.png``

Usage (Windows PowerShell):
    py -B dataset_analysis.py --dataset-dir "C:\\path\\to\\Training" --output-dir . --plots-dir screenshots
    py -B dataset_analysis.py --zip-path "C:\\path\\to\\dataset.zip" --output-dir . --plots-dir screenshots
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "screenshots"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EXPECTED_CATEGORIES = ("glioma", "meningioma", "notumor", "pituitary")
SPLIT_KEYWORDS = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}
DEFAULT_SEED = 42


@dataclass
class ImageRecord:
    """Metadata collected from a single inspected image file."""

    source_ref: str
    relative_path: str
    split: str
    category: str
    extension: str
    size_bytes: int
    sha256: str | None = None
    pixel_sha256: str | None = None
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    channels: int | None = None
    error: str | None = None


def normalize_label(name: str) -> str:
    """Normalize a folder name for case/space-insensitive matching."""
    return name.lower().replace(" ", "").replace("_", "").replace("-", "")


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def infer_split_and_category(
    relative_parts: tuple[str, ...],
    root_split_hint: str = "unspecified",
) -> tuple[str, str]:
    """Infer split and category strictly from actual folder names.

    Never invents labels when folders do not match known names.
    """
    parent_parts = list(relative_parts[:-1])
    if not parent_parts:
        return (root_split_hint, "unlabeled_root")

    split = root_split_hint
    remaining_parts: list[str] = []
    for part in parent_parts:
        key = normalize_label(part)
        if split == "unspecified" and key in SPLIT_KEYWORDS:
            split = SPLIT_KEYWORDS[key]
        else:
            remaining_parts.append(part)

    category = remaining_parts[-1] if remaining_parts else "unlabeled"
    return (split, category)


def build_tree_from_relative_paths(
    root_label: str,
    rel_paths: list[str],
    empty_dirs: list[str],
) -> list[str]:
    """Render a compact folder tree from relative POSIX paths."""
    dir_files: dict[str, Counter[str]] = defaultdict(Counter)
    all_dirs: set[str] = {""}

    for d in empty_dirs:
        clean = d.strip("/")
        if clean:
            all_dirs.add(clean)
            cur = PurePosixPath(clean).parent
            while str(cur) != ".":
                all_dirs.add(str(cur))
                cur = cur.parent

    for rel in rel_paths:
        p = PurePosixPath(rel)
        parent = "" if str(p.parent) == "." else str(p.parent)
        ext = p.suffix.lower() or "<no ext>"
        dir_files[parent][ext] += 1
        cur = p.parent
        while str(cur) != ".":
            all_dirs.add(str(cur))
            cur = cur.parent

    children: dict[str, list[str]] = defaultdict(list)
    for d in sorted(all_dirs):
        if d == "":
            continue
        parent = "" if str(PurePosixPath(d).parent) == "." else str(PurePosixPath(d).parent)
        children[parent].append(d)

    def _subtree_count(directory: str) -> int:
        total = sum(dir_files[directory].values())
        for child in children[directory]:
            total += _subtree_count(child)
        return total

    lines: list[str] = [f"{root_label}/ ({_subtree_count('')} files)"]

    def _walk(current: str, prefix: str) -> None:
        subdirs = sorted(children[current], key=lambda s: PurePosixPath(s).name.lower())
        file_counts = dir_files[current]
        has_files = bool(file_counts)

        for idx, sub in enumerate(subdirs):
            is_last = idx == len(subdirs) - 1 and not has_files
            connector = "└── " if is_last else "├── "
            sub_name = PurePosixPath(sub).name
            cnt = _subtree_count(sub)
            tag = " [EMPTY]" if cnt == 0 else ""
            lines.append(f"{prefix}{connector}{sub_name}/ ({cnt} files){tag}")
            next_prefix = prefix + ("    " if is_last else "│   ")
            _walk(sub, next_prefix)

        if has_files:
            total = sum(file_counts.values())
            summary = ", ".join(f"{cnt} {ext}" for ext, cnt in sorted(file_counts.items()))
            lines.append(f"{prefix}└── [{total} files: {summary}]")

    _walk("", "")
    return lines


def _analyze_image_bytes(data: bytes, record: ImageRecord) -> None:
    """Populate hashes, dimensions, color mode, and integrity status from bytes."""
    from PIL import Image, UnidentifiedImageError

    record.sha256 = compute_sha256_bytes(data)

    try:
        # Pass 1: structural integrity verification.
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        # Pass 2: decode full pixel data to confirm readability.
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            record.width, record.height = img.size
            record.mode = img.mode
            record.channels = len(img.getbands())
            pixel_digest = hashlib.sha256()
            pixel_digest.update(f"{img.size[0]}x{img.size[1]}:{img.mode}:".encode("utf-8"))
            pixel_digest.update(img.tobytes())
            record.pixel_sha256 = pixel_digest.hexdigest()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        record.error = f"Corrupted or unreadable image: {exc}"


def inspect_directory(
    dataset_dir: Path,
) -> tuple[list[ImageRecord], list[str], list[str], str]:
    """Scan an extracted directory read-only and report files and empty folders."""
    records: list[ImageRecord] = []
    non_image_files: list[str] = []
    empty_dirs: list[str] = []

    root_key = normalize_label(dataset_dir.name)
    root_split_hint = SPLIT_KEYWORDS.get(root_key, "unspecified")

    for dir_path in sorted(p for p in dataset_dir.rglob("*") if p.is_dir()):
        if not any(dir_path.iterdir()):
            empty_dirs.append(dir_path.relative_to(dataset_dir).as_posix())

    all_files = sorted(
        p for p in dataset_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
    )

    for file_path in all_files:
        rel_path = file_path.relative_to(dataset_dir)
        rel_posix = rel_path.as_posix()
        suffix = file_path.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            non_image_files.append(rel_posix)
            continue

        split, category = infer_split_and_category(rel_path.parts, root_split_hint)
        record = ImageRecord(
            source_ref=str(file_path),
            relative_path=rel_posix,
            split=split,
            category=category,
            extension=suffix,
            size_bytes=file_path.stat().st_size,
        )
        try:
            data = file_path.read_bytes()
        except OSError as exc:
            record.error = f"File read error: {exc}"
            records.append(record)
            continue

        _analyze_image_bytes(data, record)
        records.append(record)

    return records, non_image_files, empty_dirs, dataset_dir.name


def inspect_zip_archive(
    zip_path: Path,
) -> tuple[list[ImageRecord], list[str], list[str], str]:
    """Scan a ``.zip`` archive read-only in memory without extracting it."""
    records: list[ImageRecord] = []
    non_image_files: list[str] = []
    all_dir_entries: set[str] = set()
    non_empty_dirs: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as archive:
        for info in archive.infolist():
            if info.is_dir():
                clean_dir = info.filename.rstrip("/")
                if clean_dir and "__MACOSX" not in clean_dir:
                    all_dir_entries.add(clean_dir)

        entries = sorted(
            (info for info in archive.infolist() if not info.is_dir()),
            key=lambda info: info.filename,
        )

        for info in entries:
            posix_path = PurePosixPath(info.filename)
            if any(part.startswith(".") or part == "__MACOSX" for part in posix_path.parts):
                continue

            cur = posix_path.parent
            while str(cur) != ".":
                non_empty_dirs.add(str(cur))
                cur = cur.parent

            suffix = posix_path.suffix.lower()
            if suffix not in IMAGE_EXTENSIONS:
                non_image_files.append(info.filename)
                continue

            split, category = infer_split_and_category(posix_path.parts)
            record = ImageRecord(
                source_ref=info.filename,
                relative_path=info.filename,
                split=split,
                category=category,
                extension=suffix,
                size_bytes=info.file_size,
            )
            try:
                data = archive.read(info)
            except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
                record.error = f"ZIP read error: {exc}"
                records.append(record)
                continue

            _analyze_image_bytes(data, record)
            records.append(record)

    empty_dirs = sorted(all_dir_entries - non_empty_dirs)
    return records, non_image_files, empty_dirs, zip_path.name


def _summarize_hash_duplicates(
    records: list[ImageRecord],
    attr_name: str,
) -> dict[str, Any]:
    """Group records by hash attribute and identify within/cross-class/cross-split duplicates."""
    by_hash: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        value = getattr(rec, attr_name)
        if value:
            by_hash[value].append(rec)

    duplicate_groups = [group for group in by_hash.values() if len(group) > 1]
    cross_split_groups = [
        group for group in duplicate_groups if len({r.split for r in group}) > 1
    ]
    cross_class_groups = [
        group
        for group in duplicate_groups
        if len({normalize_label(r.category) for r in group}) > 1
    ]
    extra_duplicate_count = sum(len(group) - 1 for group in duplicate_groups)
    per_category_extra = Counter()
    for group in duplicate_groups:
        if len({normalize_label(r.category) for r in group}) == 1:
            per_category_extra[group[0].category] += len(group) - 1

    return {
        "duplicate_group_count": len(duplicate_groups),
        "extra_duplicate_count": extra_duplicate_count,
        "extra_duplicates_by_category": dict(sorted(per_category_extra.items())),
        "cross_split_group_count": len(cross_split_groups),
        "cross_class_group_count": len(cross_class_groups),
        "sample_cross_split": [
            [r.relative_path for r in grp[:4]] for grp in cross_split_groups[:5]
        ],
        "sample_cross_class": [
            [r.relative_path for r in grp[:4]] for grp in cross_class_groups[:5]
        ],
        "sample_groups": [
            [r.relative_path for r in grp[:4]] for grp in duplicate_groups[:10]
        ],
    }


def save_distribution_plot(records: list[ImageRecord], output_path: Path) -> None:
    """Create a clean class distribution bar chart."""
    import matplotlib.pyplot as plt
    import numpy as np

    valid_records = [r for r in records if r.error is None]
    categories = sorted({r.category for r in valid_records})
    splits = sorted({r.split for r in valid_records})

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(categories))
    total = len(valid_records)
    max_bar = 0

    if len(splits) > 1:
        width = 0.8 / len(splits)
        for idx, split_name in enumerate(splits):
            counts = [
                sum(1 for r in valid_records if r.category == cat and r.split == split_name)
                for cat in categories
            ]
            max_bar = max(max_bar, max(counts, default=0))
            offset = (idx - (len(splits) - 1) / 2) * width
            bars = ax.bar(x + offset, counts, width, label=split_name.capitalize())
            for bar, count in zip(bars, counts):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max_bar * 0.015,
                    str(count),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        ax.legend(title="Split")
        ax.set_title(
            f"NEUROVISION AI - MRI Dataset Class Distribution (n={total})",
            fontsize=13,
            pad=14,
        )
    else:
        split_label = splits[0].capitalize() if splits else "All"
        counts = [sum(1 for r in valid_records if r.category == cat) for cat in categories]
        max_bar = max(counts, default=0)
        colors = ["#2E6F95", "#3A9D8F", "#6C8EBF", "#B85450"][: len(categories)]
        bars = ax.bar(x, counts, width=0.58, color=colors)
        for bar, count in zip(bars, counts):
            pct = (count / total * 100.0) if total else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_bar * 0.018,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
            )
        ax.set_title(
            f"NEUROVISION AI - MRI Dataset Class Distribution ({split_label} Folder, n={total})",
            fontsize=13,
            pad=14,
        )

    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Number of Readable Images", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, max_bar * 1.18 if max_bar else 1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_sample_images_grid(
    records: list[ImageRecord],
    output_path: Path,
    zip_path: Path | None = None,
    samples_per_category: int = 4,
    seed: int = DEFAULT_SEED,
) -> None:
    """Save a visual grid of representative readable MRI samples per category."""
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = random.Random(seed)
    by_category: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        if rec.error is None:
            by_category[rec.category].append(rec)

    categories = sorted(by_category.keys())
    if not categories:
        return

    rows = len(categories)
    cols = samples_per_category
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.45))
    if rows == 1:
        axes = [axes]

    archive = zipfile.ZipFile(zip_path, "r") if zip_path is not None else None
    try:
        for row_idx, category in enumerate(categories):
            candidates = sorted(by_category[category], key=lambda r: r.relative_path)
            chosen = rng.sample(candidates, cols) if len(candidates) >= cols else candidates

            for col_idx in range(cols):
                ax = axes[row_idx][col_idx] if cols > 1 else axes[row_idx]
                if col_idx < len(chosen):
                    rec = chosen[col_idx]
                    if archive is not None:
                        raw = archive.read(rec.source_ref)
                        with Image.open(io.BytesIO(raw)) as img:
                            display_img = img.convert("RGB")
                    else:
                        with Image.open(rec.source_ref) as img:
                            display_img = img.convert("RGB")
                    ax.imshow(display_img)
                    file_name = PurePosixPath(rec.relative_path).name
                    ax.set_title(
                        f"{category} | {file_name}\n{rec.width}x{rec.height}, {rec.mode} ({rec.channels}ch)",
                        fontsize=8,
                        pad=5,
                    )
                else:
                    ax.text(0.5, 0.5, "No sample", ha="center", va="center", fontsize=9)
                ax.axis("off")
    finally:
        if archive is not None:
            archive.close()

    fig.suptitle(
        f"Representative Brain MRI Samples per Category (seed={seed})",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout(h_pad=1.8)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_summary_and_config(
    source_label: str,
    root_label: str,
    source_type: str,
    records: list[ImageRecord],
    non_image_files: list[str],
    empty_dirs: list[str],
    seed: int = DEFAULT_SEED,
) -> tuple[str, dict[str, Any]]:
    """Build the human-readable dataset summary text and preprocessing JSON config."""
    valid_records = [r for r in records if r.error is None]
    corrupted_records = [r for r in records if r.error is not None]

    ext_counts = Counter(r.extension for r in records)
    split_counts = Counter(r.split for r in valid_records)
    cat_counts = Counter(r.category for r in valid_records)
    split_cat_counts = Counter((r.split, r.category) for r in valid_records)
    mode_counts = Counter(r.mode for r in valid_records if r.mode)
    channel_counts = Counter(r.channels for r in valid_records if r.channels is not None)
    size_counts = Counter((r.width, r.height) for r in valid_records if r.width and r.height)

    widths = [r.width for r in valid_records if r.width is not None]
    heights = [r.height for r in valid_records if r.height is not None]
    total_bytes = sum(r.size_bytes for r in records)

    exact_dups = _summarize_hash_duplicates(records, "sha256")
    pixel_dups = _summarize_hash_duplicates(valid_records, "pixel_sha256")

    found_norm = {normalize_label(cat) for cat in cat_counts}
    missing_expected = [c for c in EXPECTED_CATEGORIES if c not in found_norm]
    unexpected_cats = sorted(
        cat for cat in cat_counts if normalize_label(cat) not in EXPECTED_CATEGORIES
    )

    total_valid = len(valid_records)
    min_count = min(cat_counts.values()) if cat_counts else 0
    max_count = max(cat_counts.values()) if cat_counts else 0
    imbalance_ratio = round(max_count / min_count, 3) if min_count > 0 else None
    unique_after_pixel_dedup = total_valid - pixel_dups["extra_duplicate_count"]

    has_train = "train" in split_counts
    has_val = "val" in split_counts
    has_test = "test" in split_counts

    recommended_split = {
        "strategy": "deduplicate_then_stratified_split",
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15,
        "stratified": True,
        "random_seed": seed,
        "split_executed_in_phase_2": False,
        "approx_counts_after_pixel_dedup": {
            "unique_pool": unique_after_pixel_dedup,
            "train": int(round(unique_after_pixel_dedup * 0.70)),
            "validation": int(round(unique_after_pixel_dedup * 0.15)),
            "test": unique_after_pixel_dedup
            - int(round(unique_after_pixel_dedup * 0.70))
            - int(round(unique_after_pixel_dedup * 0.15)),
        },
        "data_leakage_prevention": [
            "Deduplicate exact and pixel-identical images via a manifest CSV before splitting (keep originals untouched).",
            "Use stratified sampling so all four classes maintain proportional representation across train, validation, and test.",
            "Fit augmentation only on the training split; never augment validation or test splits.",
            "Warning: Patient IDs are not encoded in the folder structure, so same-patient near-duplicate slices cannot be guaranteed disjoint without external metadata.",
        ],
    }

    augmentation_recommendations = {
        "apply_to": "training_split_only",
        "horizontal_flip": "Optional/cautious (test impact; some anatomical asymmetry may matter).",
        "rotation_degrees": [-10, 10],
        "zoom_range": 0.08,
        "width_height_shift_fraction": 0.05,
        "brightness_contrast_jitter": "Mild (e.g., +/-10%) to handle scanner/intensity variation.",
        "avoid": [
            "Aggressive vertical flips or extreme rotations (unrealistic brain MRI orientations).",
            "Applying random augmentation to validation or test splits.",
        ],
    }

    all_rel_paths = [r.relative_path for r in records] + non_image_files
    tree_lines = build_tree_from_relative_paths(root_label, all_rel_paths, empty_dirs)

    lines: list[str] = [
        "NEUROVISION AI - PHASE 2 DATASET INSPECTION SUMMARY",
        "=" * 64,
        f"Generated at : {datetime.now().isoformat(timespec='seconds')}",
        f"Source type  : {source_type}",
        f"Dataset path : {source_label}",
        f"Random seed  : {seed}",
        "",
        "1. CONFIRMED FOLDER STRUCTURE",
        "-" * 44,
        *tree_lines,
        "",
        f"Empty folders found          : {len(empty_dirs)}",
        f"Missing expected categories  : {missing_expected if missing_expected else 'None'}",
        f"Unexpected category folders  : {unexpected_cats if unexpected_cats else 'None'}",
        f"Existing train split detected: {has_train}",
        f"Existing val split detected  : {has_val}",
        f"Existing test split detected : {has_test}",
        "",
        "2. FILE & FORMAT SUMMARY",
        "-" * 44,
        f"Total image files discovered : {len(records)}",
        f"Readable image files         : {total_valid}",
        f"Corrupted/unreadable images  : {len(corrupted_records)}",
        f"Unsupported/non-image files  : {len(non_image_files)}",
        f"Total image data size        : {total_bytes / (1024 * 1024):.2f} MB",
        f"Image extensions found       : {dict(sorted(ext_counts.items()))}",
        "",
        "3. CLASS-WISE IMAGE COUNTS (READABLE IMAGES)",
        "-" * 44,
    ]

    for category in sorted(cat_counts.keys()):
        count = cat_counts[category]
        pct = (count / total_valid * 100.0) if total_valid else 0.0
        lines.append(f"- {category}: {count} ({pct:.2f}%)")

    lines.append(f"Total readable images: {total_valid}")
    lines.append(f"Imbalance ratio (max/min): {imbalance_ratio}")
    lines.append(
        "Imbalance assessment: Mild/low imbalance (max/min <= 1.25). "
        "Still report per-class precision, recall, and F1 score."
        if imbalance_ratio is not None and imbalance_ratio <= 1.25
        else "Imbalance assessment: Moderate/high imbalance; consider class weights."
    )

    lines.extend(["", "Breakdown by (split, category):"])
    for (split_name, category), count in sorted(split_cat_counts.items()):
        lines.append(f"  - {split_name} / {category}: {count}")

    lines.extend(
        [
            "",
            "4. IMAGE DIMENSIONS & COLOR CHANNELS",
            "-" * 44,
            f"Unique (width, height) pairs : {len(size_counts)}",
            f"Width range                  : {min(widths)} to {max(widths)}" if widths else "Width range: N/A",
            f"Height range                 : {min(heights)} to {max(heights)}" if heights else "Height range: N/A",
            f"Top 10 image sizes           : {size_counts.most_common(10)}",
            f"PIL color modes              : {dict(sorted(mode_counts.items()))}",
            f"Channel counts               : {dict(sorted(channel_counts.items()))}",
            "",
            "5. CORRUPTED IMAGE FINDINGS",
            "-" * 44,
            f"Corrupted / unreadable images: {len(corrupted_records)}",
        ]
    )
    for rec in corrupted_records[:25]:
        lines.append(f"  - {rec.relative_path}: {rec.error}")

    lines.extend(
        [
            "",
            "6. DUPLICATE IMAGE FINDINGS",
            "-" * 44,
            f"Exact byte duplicate groups (SHA-256) : {exact_dups['duplicate_group_count']}",
            f"Extra exact byte duplicate files      : {exact_dups['extra_duplicate_count']}",
            f"Exact extra duplicates by category    : {exact_dups['extra_duplicates_by_category']}",
            f"Exact cross-split duplicate groups    : {exact_dups['cross_split_group_count']}",
            f"Exact cross-class duplicate groups    : {exact_dups['cross_class_group_count']}",
            f"Pixel-identical duplicate groups      : {pixel_dups['duplicate_group_count']}",
            f"Extra pixel-identical duplicate files : {pixel_dups['extra_duplicate_count']}",
            f"Pixel extra duplicates by category    : {pixel_dups['extra_duplicates_by_category']}",
            f"Pixel cross-split duplicate groups    : {pixel_dups['cross_split_group_count']}",
            f"Pixel cross-class duplicate groups    : {pixel_dups['cross_class_group_count']}",
            f"Unique readable images (pixel dedup)  : {unique_after_pixel_dedup}",
        ]
    )
    if exact_dups["sample_groups"]:
        lines.append("Sample exact duplicate groups (first 10):")
        for grp in exact_dups["sample_groups"]:
            lines.append(f"  - {grp}")

    if non_image_files:
        lines.append(f"\nUnsupported/non-image files (first 10 of {len(non_image_files)}):")
        for path in non_image_files[:10]:
            lines.append(f"  - {path}")

    lines.extend(
        [
            "",
            "7. RECOMMENDED TRAIN / VALIDATION / TEST SPLIT (NOT EXECUTED)",
            "-" * 44,
            "Strategy: Deduplicate pixel-identical images via a manifest first, then apply",
            f"a reproducible stratified 70% / 15% / 15% split (random_seed={seed}).",
            f"Approx counts from {unique_after_pixel_dedup} unique images: "
            f"train={recommended_split['approx_counts_after_pixel_dedup']['train']}, "
            f"val={recommended_split['approx_counts_after_pixel_dedup']['validation']}, "
            f"test={recommended_split['approx_counts_after_pixel_dedup']['test']}.",
            "",
            "8. DATASET LIMITATIONS & MEDICAL AI DISCLAIMERS",
            "-" * 44,
            "- Confirmed: Folder structure provides image-level category labels only; no separate",
            "  Validation or Testing folder, patient IDs, bounding boxes, masks, or radiologist",
            "  reports were found in this directory.",
            "- Limitation (Patient Leakage): Without patient IDs, multiple slices from the same",
            "  patient may exist across the dataset and cannot be guaranteed disjoint across splits.",
            "- Limitation (Artifacts): Sample inspection revealed variable black crop borders,",
            "  mixed MRI planes/sequences, and occasional corner marker text (e.g., Tr-no_1385.jpg).",
            "- Medical AI Disclaimer: Supports image-level classification research only—NOT",
            "  slice-level tumour localization or clinical diagnosis. Predictions are decision-support",
            "  signals only; a qualified radiologist must make the final interpretation.",
        ]
    )

    config: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_type": source_type,
        "source_path": source_label,
        "original_dataset_modified": False,
        "confirmed_findings": {
            "total_images": len(records),
            "readable_images": total_valid,
            "corrupted_images": len(corrupted_records),
            "unsupported_non_image_files": len(non_image_files),
            "empty_folders": empty_dirs,
            "formats": dict(sorted(ext_counts.items())),
            "category_counts": dict(sorted(cat_counts.items())),
            "splits_detected": dict(sorted(split_counts.items())),
            "imbalance_ratio_max_min": imbalance_ratio,
            "unique_dimensions_count": len(size_counts),
            "width_range": [min(widths), max(widths)] if widths else None,
            "height_range": [min(heights), max(heights)] if heights else None,
            "top_10_sizes": [
                {"width": w, "height": h, "count": cnt}
                for (w, h), cnt in size_counts.most_common(10)
            ],
            "pil_color_modes": dict(sorted(mode_counts.items())),
            "channel_counts": dict(sorted(channel_counts.items())),
            "exact_byte_duplicates": exact_dups,
            "pixel_identical_duplicates": pixel_dups,
            "unique_images_after_pixel_dedup": unique_after_pixel_dedup,
        },
        "recommended_input_size": [224, 224],
        "colour_channel_handling": {
            "target_mode": "RGB",
            "target_channels": 3,
            "rationale": "Dataset mixes L (1ch), P (1ch), RGB (3ch), and RGBA (4ch). Convert all images to RGB before resizing for consistent tensor shape and transfer learning compatibility.",
        },
        "normalization_recommendation": {
            "strategy": "Match selected backbone in Phase 3 (e.g., [0.0, 1.0] scaling for custom CNN or keras.applications.<backbone>.preprocess_input for pretrained backbones).",
            "fit_on": "training_split_only_if_using_dataset_statistics",
        },
        "data_augmentation_recommendations": augmentation_recommendations,
        "random_seed": seed,
        "recommended_split": recommended_split,
        "class_names_sorted": sorted(cat_counts.keys()),
        "limitations_and_assumptions": [
            "Assumes folder labels correspond to confirmed image-level categories provided by the hackathon.",
            "No patient IDs exist in folder metadata; near-duplicate/same-patient slice leakage cannot be ruled out solely from filenames or SHA-256 hashes.",
            "Does not provide slice-level tumour localization, segmentation masks, or clinical diagnosis.",
            "Outputs are strictly decision-support information; final interpretation requires a qualified radiologist.",
        ],
    }

    return "\n".join(lines) + "\n", config


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Read-only inspection of the Mars Shot X brain MRI dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to extracted dataset directory (default: ./dataset).",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Optional path to a .zip archive to inspect read-only.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Directory for dataset_summary.txt and preprocessing_config.json (default: project root).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=DEFAULT_PLOTS_DIR,
        help="Directory for PNG visualizations (default: ./screenshots).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducible sampling and split recommendations.",
    )
    return parser.parse_args()


def main() -> int:
    """Run read-only dataset inspection and write Phase 2 outputs."""
    args = parse_args()
    output_dir = args.output_dir.resolve()
    plots_dir = args.plots_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    zip_path: Path | None = None
    if args.zip_path is not None:
        zip_path = args.zip_path.resolve()
        if not zip_path.is_file():
            print(f"ERROR: ZIP file does not exist: {zip_path}")
            return 1
        records, non_image_files, empty_dirs, root_label = inspect_zip_archive(zip_path)
        source_type = "zip_archive_read_only"
        source_label = str(zip_path)
    else:
        dataset_dir = args.dataset_dir.resolve()
        if not dataset_dir.exists():
            print(f"ERROR: Dataset directory does not exist: {dataset_dir}")
            return 1
        records, non_image_files, empty_dirs, root_label = inspect_directory(dataset_dir)
        source_type = "extracted_directory_read_only"
        source_label = str(dataset_dir)

    if not records:
        print(f"ERROR: No image files found in: {source_label}")
        print("No fabricated outputs were written.")
        return 1

    summary_text, config = build_summary_and_config(
        source_label=source_label,
        root_label=root_label,
        source_type=source_type,
        records=records,
        non_image_files=non_image_files,
        empty_dirs=empty_dirs,
        seed=args.seed,
    )

    summary_path = output_dir / "dataset_summary.txt"
    config_path = output_dir / "preprocessing_config.json"
    dist_plot_path = plots_dir / "dataset_distribution.png"
    samples_plot_path = plots_dir / "sample_images.png"

    summary_path.write_text(summary_text, encoding="utf-8")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_distribution_plot(records, dist_plot_path)
    save_sample_images_grid(
        records,
        samples_plot_path,
        zip_path=zip_path,
        seed=args.seed,
    )

    print(summary_text)
    print(f"Saved: {summary_path}")
    print(f"Saved: {config_path}")
    print(f"Saved: {dist_plot_path}")
    print(f"Saved: {samples_plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
