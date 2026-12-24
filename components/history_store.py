"""Persistent per-user analysis history store for NEUROVISION AI.

Stores ONLY genuine MRI analyses performed by the signed-in user inside a local
SQLite database (``app_data/neurovision.db``) plus PNG previews under
``app_data/history_images/`` so users can review previous outputs, track
human-in-the-loop review status, and download generated PDF reports.

Never fabricates patient names, patient IDs, or sample analysis entries.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DATA_DIR = PROJECT_ROOT / "app_data"
DEFAULT_DB_PATH = APP_DATA_DIR / "neurovision.db"
DEFAULT_IMAGES_DIR = APP_DATA_DIR / "history_images"


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection, create table, and migrate new columns safely."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            filename TEXT NOT NULL,
            image_width INTEGER NOT NULL,
            image_height INTEGER NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            probabilities_json TEXT NOT NULL,
            model_name TEXT NOT NULL,
            gradcam_layer TEXT NOT NULL,
            overlay_alpha REAL NOT NULL,
            result_summary TEXT NOT NULL,
            original_preview_path TEXT,
            overlay_preview_path TEXT,
            pdf_path TEXT,
            review_status TEXT NOT NULL DEFAULT 'Pending Radiologist Review',
            reviewer_note TEXT NOT NULL DEFAULT ''
        )
        """
    )

    # Non-destructive migration for databases created before review workflow existed.
    existing_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()
    }
    if "review_status" not in existing_cols:
        conn.execute(
            "ALTER TABLE analyses ADD COLUMN review_status TEXT NOT NULL "
            "DEFAULT 'Pending Radiologist Review'"
        )
    if "reviewer_note" not in existing_cols:
        conn.execute(
            "ALTER TABLE analyses ADD COLUMN reviewer_note TEXT NOT NULL DEFAULT ''"
        )
    conn.commit()
    return conn


def _save_preview_png(image_array: np.ndarray, target_path: Path, max_side: int = 512) -> None:
    """Save a bounded-size RGB PNG preview for history review."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8), mode="RGB")
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img.save(target_path, format="PNG")


def save_analysis_record(
    user_id: int,
    filename: str,
    original_image: np.ndarray,
    overlay_image: np.ndarray,
    predicted_class: str,
    confidence: float,
    probabilities: dict[str, float],
    model_name: str,
    gradcam_layer: str,
    overlay_alpha: float,
    result_summary: str,
    review_status: str = "Pending Radiologist Review",
    reviewer_note: str = "",
    pdf_path: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
    images_dir: Path = DEFAULT_IMAGES_DIR,
) -> int:
    """Persist one genuine analysis record and return its database ID."""
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    token = uuid.uuid4().hex[:12]
    orig_path = images_dir / f"user{user_id}_{token}_orig.png"
    overlay_path = images_dir / f"user{user_id}_{token}_gradcam.png"

    _save_preview_png(original_image, orig_path)
    _save_preview_png(overlay_image, overlay_path)

    height, width = int(original_image.shape[0]), int(original_image.shape[1])

    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                user_id, created_at, filename, image_width, image_height,
                predicted_class, confidence, probabilities_json, model_name,
                gradcam_layer, overlay_alpha, result_summary,
                original_preview_path, overlay_preview_path, pdf_path,
                review_status, reviewer_note
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(user_id),
                created_at,
                str(filename),
                width,
                height,
                str(predicted_class),
                float(confidence),
                json.dumps({k: float(v) for k, v in probabilities.items()}),
                str(model_name),
                str(gradcam_layer),
                float(overlay_alpha),
                str(result_summary),
                str(orig_path),
                str(overlay_path),
                str(pdf_path) if pdf_path else None,
                str(review_status),
                str(reviewer_note),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def attach_pdf_path(
    record_id: int,
    user_id: int,
    pdf_path: Path | str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Link a generated preliminary PDF report path to an existing record."""
    conn = _connect(db_path)
    try:
        conn.execute(
            "UPDATE analyses SET pdf_path = ? WHERE id = ? AND user_id = ?",
            (str(pdf_path), int(record_id), int(user_id)),
        )
        conn.commit()
    finally:
        conn.close()


def update_review_status(
    record_id: int,
    user_id: int,
    review_status: str,
    reviewer_note: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Update the human-in-the-loop review status and note for a record."""
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            UPDATE analyses
            SET review_status = ?, reviewer_note = ?
            WHERE id = ? AND user_id = ?
            """,
            (str(review_status), str(reviewer_note), int(record_id), int(user_id)),
        )
        conn.commit()
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite Row into a plain dict with decoded probabilities."""
    item = dict(row)
    item["probabilities"] = json.loads(item["probabilities_json"])
    return item


def list_user_analyses(
    user_id: int,
    category_filter: str | None = None,
    status_filter: str | None = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return all saved analyses for ``user_id``, newest first."""
    clauses = ["user_id = ?"]
    params: list[Any] = [int(user_id)]

    if category_filter and category_filter != "All":
        clauses.append("predicted_class = ?")
        params.append(str(category_filter))
    if status_filter and status_filter != "All":
        clauses.append("review_status = ?")
        params.append(str(status_filter))

    sql = f"SELECT * FROM analyses WHERE {' AND '.join(clauses)} ORDER BY id DESC"
    conn = _connect(db_path)
    try:
        rows = conn.execute(sql, tuple(params)).fetchall()
    finally:
        conn.close()

    return [_row_to_dict(r) for r in rows]


def get_dashboard_stats(
    user_id: int,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Compute honest live KPI summary counts strictly from real user records."""
    records = list_user_analyses(user_id=user_id, db_path=db_path)
    total = len(records)
    reports_count = sum(
        1 for r in records if r.get("pdf_path") and Path(str(r["pdf_path"])).is_file()
    )
    flagged_count = sum(
        1 for r in records if r.get("review_status") == "Flagged for Priority Review"
    )
    counts_by_class: dict[str, int] = {}
    for rec in records:
        cls = str(rec["predicted_class"])
        counts_by_class[cls] = counts_by_class.get(cls, 0) + 1

    latest_date = records[0]["created_at"] if records else None
    return {
        "total_scans": total,
        "analyzed_scans": total,
        "flagged_for_review": flagged_count,
        "reports_generated": reports_count,
        "latest_activity": latest_date,
        "counts_by_class": counts_by_class,
        "recent_records": records[:5],
    }
