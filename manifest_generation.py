"""Reproducible dataset manifest generator for NEUROVISION AI (Phase 3 Step 1).

Scans the official Mars Shot X brain MRI dataset strictly read-only, groups
pixel-identical duplicates, retains one deterministic representative per group,
and assigns a reproducible stratified 70% / 15% / 15% train / val / test split
with random seed 42.

Outputs (inside the project directory):
    - ``dataset_manifest.csv`` with columns:
        image_path, class_name, image_width, image_height, color_mode,
        duplicate_group, split

Important safeguards:
    - Never modifies, moves, renames, or deletes original dataset images.
    - Never modifies the original ZIP archive.
    - Never downloads external datasets or trains a model.
    - Never invents patient IDs or claims patient-level separation.

Usage (Windows PowerShell):
    py -B manifest_generation.py
    py -B manifest_generation.py --dataset-dir "C:\\path\\to\\Training"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = Path(
    r"C:\Users\uppud\Downloads\Mars-Shot-X-Dataset--main\Mars-Shot-X-Dataset--main\Training"
)
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "dataset_manifest.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_SEED = 42
MANIFEST_COLUMNS = [
    "image_path",
    "class_name",
    "image_width",
    "image_height",
    "color_mode",
    "duplicate_group",
    "split",
]


@dataclass(frozen=True)
class ScannedImage:
    """Read-only metadata extracted from one original MRI image."""

    relative_path: str
    class_name: str
    width: int
    height: int
    color_mode: str
    pixel_sha256: str


def compute_pixel_sha256(image: Image.Image) -> str:
    """Compute SHA-256 over image dimensions, PIL mode, and decoded pixel bytes."""
    digest = hashlib.sha256()
    header = f"{image.size[0]}x{image.size[1]}:{image.mode}:".encode("utf-8")
    digest.update(header)
    digest.update(image.tobytes())
    return digest.hexdigest()


def scan_original_images(dataset_dir: Path) -> tuple[list[ScannedImage], list[str]]:
    """Scan all images under ``dataset_dir`` strictly read-only."""
    image_files = sorted(
        (
            p
            for p in dataset_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.relative_to(dataset_dir).as_posix(),
    )

    scanned: list[ScannedImage] = []
    errors: list[str] = []
    total = len(image_files)

    for idx, file_path in enumerate(image_files, start=1):
        rel_path = file_path.relative_to(dataset_dir)
        class_name = rel_path.parts[0] if len(rel_path.parts) > 1 else "unlabeled"
        rel_posix = rel_path.as_posix()

        try:
            with Image.open(file_path) as img:
                img.verify()
            with Image.open(file_path) as img:
                img.load()
                width, height = img.size
                color_mode = img.mode
                pixel_hash = compute_pixel_sha256(img)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            errors.append(f"{rel_posix}: {exc}")
            continue

        scanned.append(
            ScannedImage(
                relative_path=rel_posix,
                class_name=class_name,
                width=width,
                height=height,
                color_mode=color_mode,
                pixel_sha256=pixel_hash,
            )
        )

        if idx % 1000 == 0 or idx == total:
            print(f"Scanned {idx}/{total} images...", flush=True)

    return scanned, errors


def deduplicate_by_pixels(
    scanned_images: list[ScannedImage],
) -> tuple[list[tuple[ScannedImage, str]], dict[str, object]]:
    """Group pixel-identical images and retain the first sorted representative."""
    by_pixel_hash: dict[str, list[ScannedImage]] = defaultdict(list)
    for record in scanned_images:
        by_pixel_hash[record.pixel_sha256].append(record)

    # Order groups deterministically by the lexicographically first relative path.
    ordered_groups = sorted(
        (sorted(grp, key=lambda r: r.relative_path) for grp in by_pixel_hash.values()),
        key=lambda grp: grp[0].relative_path,
    )

    cross_class_conflicts: list[list[str]] = []
    retained: list[tuple[ScannedImage, str]] = []
    dup_group_index = 0
    extra_by_class: Counter[str] = Counter()
    sample_groups: list[tuple[str, list[str]]] = []

    for group in ordered_groups:
        classes_in_group = {r.class_name for r in group}
        if len(classes_in_group) > 1:
            cross_class_conflicts.append([r.relative_path for r in group])

        if len(group) > 1:
            dup_group_index += 1
            group_label = f"dup_{dup_group_index:04d}"
            extra_by_class[group[0].class_name] += len(group) - 1
            if len(sample_groups) < 10:
                sample_groups.append((group_label, [r.relative_path for r in group]))
        else:
            group_label = "unique"

        retained.append((group[0], group_label))

    dup_stats: dict[str, object] = {
        "total_scanned": len(scanned_images),
        "unique_retained": len(retained),
        "duplicate_group_count": dup_group_index,
        "extra_duplicates_excluded": len(scanned_images) - len(retained),
        "extra_duplicates_by_class": dict(sorted(extra_by_class.items())),
        "cross_class_conflict_count": len(cross_class_conflicts),
        "cross_class_conflicts": cross_class_conflicts[:10],
        "sample_duplicate_groups": sample_groups,
    }
    return retained, dup_stats


def assign_stratified_splits(
    retained: list[tuple[ScannedImage, str]],
    seed: int = DEFAULT_SEED,
) -> list[dict[str, str | int]]:
    """Assign unique images to stratified 70% train / 15% val / 15% test splits."""
    indices = list(range(len(retained)))
    labels = [item[0].class_name for item in retained]

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=labels,
        random_state=seed,
    )
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=temp_labels,
        random_state=seed,
    )

    split_map: dict[int, str] = {}
    for i in train_idx:
        split_map[i] = "train"
    for i in val_idx:
        split_map[i] = "val"
    for i in test_idx:
        split_map[i] = "test"

    rows: list[dict[str, str | int]] = []
    for i, (rec, group_label) in enumerate(retained):
        rows.append(
            {
                "image_path": rec.relative_path,
                "class_name": rec.class_name,
                "image_width": rec.width,
                "image_height": rec.height,
                "color_mode": rec.color_mode,
                "duplicate_group": group_label,
                "split": split_map[i],
            }
        )

    return sorted(rows, key=lambda r: (str(r["split"]), str(r["class_name"]), str(r["image_path"])))


def write_manifest_csv(rows: list[dict[str, str | int]], output_csv: Path) -> None:
    """Write manifest rows to CSV with exact column order."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(
    output_csv: Path,
    dataset_dir: Path,
    path_to_hash: dict[str, str],
) -> dict[str, object]:
    """Read back the saved CSV and verify paths, uniqueness, and split separation."""
    with output_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != MANIFEST_COLUMNS:
            raise ValueError(
                f"Unexpected CSV columns: {reader.fieldnames}; expected {MANIFEST_COLUMNS}"
            )
        rows = list(reader)

    missing_paths: list[str] = []
    seen_paths: set[str] = set()
    duplicate_paths: list[str] = []
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    dup_group_to_splits: dict[str, set[str]] = defaultdict(set)
    split_class_counts: Counter[tuple[str, str]] = Counter()
    split_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()

    for row in rows:
        rel_path = row["image_path"]
        split = row["split"]
        class_name = row["class_name"]
        dup_group = row["duplicate_group"]

        if rel_path in seen_paths:
            duplicate_paths.append(rel_path)
        seen_paths.add(rel_path)

        full_path = dataset_dir / Path(*rel_path.split("/"))
        if not full_path.is_file():
            missing_paths.append(rel_path)

        pixel_hash = path_to_hash.get(rel_path)
        if pixel_hash is None:
            raise ValueError(f"Missing hash metadata for manifest row: {rel_path}")
        hash_to_splits[pixel_hash].add(split)

        if dup_group != "unique":
            dup_group_to_splits[dup_group].add(split)

        split_class_counts[(split, class_name)] += 1
        split_counts[split] += 1
        class_counts[class_name] += 1

    # Also verify no pixel hash appears more than once anywhere in the CSV.
    hash_counts = Counter(path_to_hash[row["image_path"]] for row in rows)
    repeated_hashes_in_manifest = sum(1 for c in hash_counts.values() if c > 1)
    cross_split_pixel_leaks = sum(1 for s in hash_to_splits.values() if len(s) > 1)
    cross_split_group_leaks = sum(1 for s in dup_group_to_splits.values() if len(s) > 1)

    return {
        "row_count": len(rows),
        "missing_paths_count": len(missing_paths),
        "missing_paths_sample": missing_paths[:10],
        "duplicate_paths_count": len(duplicate_paths),
        "repeated_hashes_in_manifest": repeated_hashes_in_manifest,
        "cross_split_pixel_leaks": cross_split_pixel_leaks,
        "cross_split_group_leaks": cross_split_group_leaks,
        "split_counts": dict(sorted(split_counts.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "split_class_counts": {
            f"{sp}:{cls}": cnt for (sp, cls), cnt in sorted(split_class_counts.items())
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate a reproducible deduplicated dataset_manifest.csv."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to the original Training folder (read-only).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination path for dataset_manifest.csv.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducible stratified splitting (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    """Scan dataset, deduplicate pixel-identical images, split, write, and verify CSV."""
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_csv = args.output_csv.resolve()

    if not dataset_dir.is_dir():
        print(f"ERROR: Dataset directory not found: {dataset_dir}")
        return 1

    print(f"Dataset directory (read-only): {dataset_dir}")
    print(f"Output manifest CSV          : {output_csv}")
    print(f"Random seed                  : {args.seed}")

    scanned, scan_errors = scan_original_images(dataset_dir)
    if scan_errors:
        print(f"WARNING: {len(scan_errors)} unreadable/corrupted image(s) skipped:")
        for err in scan_errors[:10]:
            print(f"  - {err}")

    if not scanned:
        print("ERROR: No readable images found.")
        return 1

    retained, dup_stats = deduplicate_by_pixels(scanned)
    if dup_stats["cross_class_conflict_count"]:
        print(
            "ERROR: Cross-class pixel-identical duplicate conflicts detected! "
            "Resolve before splitting:"
        )
        for group in dup_stats["cross_class_conflicts"]:
            print(f"  - {group}")
        return 1

    manifest_rows = assign_stratified_splits(retained, seed=args.seed)
    write_manifest_csv(manifest_rows, output_csv)

    path_to_hash = {rec.relative_path: rec.pixel_sha256 for rec in scanned}
    verification = verify_manifest(output_csv, dataset_dir, path_to_hash)

    print("\nDUPLICATE DEDUPLICATION SUMMARY")
    print("=" * 56)
    print(f"Total readable images scanned     : {dup_stats['total_scanned']}")
    print(f"Corrupted/unreadable images       : {len(scan_errors)}")
    print(f"Pixel-identical duplicate groups  : {dup_stats['duplicate_group_count']}")
    print(f"Extra duplicate copies excluded   : {dup_stats['extra_duplicates_excluded']}")
    print(f"Extra duplicates by class         : {dup_stats['extra_duplicates_by_class']}")
    print(f"Cross-class duplicate conflicts   : {dup_stats['cross_class_conflict_count']}")
    print(f"Unique images retained in manifest: {dup_stats['unique_retained']}")

    print("\nCLASS-WISE SPLIT STATISTICS (RETAINED UNIQUE IMAGES)")
    print("=" * 56)
    classes = sorted(verification["class_counts"].keys())
    splits = ["train", "val", "test"]
    split_class_map = verification["split_class_counts"]
    print(f"{'Class':<14} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("-" * 50)
    for cls in classes:
        tr = split_class_map.get(f"train:{cls}", 0)
        va = split_class_map.get(f"val:{cls}", 0)
        te = split_class_map.get(f"test:{cls}", 0)
        tot = tr + va + te
        print(f"{cls:<14} {tr:>8} {va:>8} {te:>8} {tot:>8}")
    print("-" * 50)
    tot_tr = verification["split_counts"].get("train", 0)
    tot_va = verification["split_counts"].get("val", 0)
    tot_te = verification["split_counts"].get("test", 0)
    grand = verification["row_count"]
    print(f"{'Total':<14} {tot_tr:>8} {tot_va:>8} {tot_te:>8} {grand:>8}")
    print(
        f"{'Share (%)':<14} "
        f"{tot_tr / grand * 100:>7.2f}% "
        f"{tot_va / grand * 100:>7.2f}% "
        f"{tot_te / grand * 100:>7.2f}% "
        f"{100.0:>7.2f}%"
    )

    print("\nMANIFEST VERIFICATION RESULTS")
    print("=" * 56)
    print(f"CSV rows verified               : {verification['row_count']}")
    print(f"Missing original image paths    : {verification['missing_paths_count']}")
    print(f"Duplicate image_path entries    : {verification['duplicate_paths_count']}")
    print(f"Repeated pixel hashes in CSV    : {verification['repeated_hashes_in_manifest']}")
    print(f"Cross-split pixel hash leaks    : {verification['cross_split_pixel_leaks']}")
    print(f"Cross-split dup_group leaks     : {verification['cross_split_group_leaks']}")

    print("\nIMPORTANT WARNINGS")
    print("=" * 56)
    print("- No patient IDs exist in the dataset metadata; patient-level separation is NOT claimed.")
    print("- Original dataset images and ZIP file were NOT modified, moved, renamed, or deleted.")

    failed = (
        verification["missing_paths_count"] > 0
        or verification["duplicate_paths_count"] > 0
        or verification["repeated_hashes_in_manifest"] > 0
        or verification["cross_split_pixel_leaks"] > 0
        or verification["cross_split_group_leaks"] > 0
    )
    if failed:
        print("\nERROR: One or more manifest verification checks FAILED!")
        return 1

    print(f"\nALL CHECKS PASSED. Manifest saved to: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
