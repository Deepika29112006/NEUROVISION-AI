"""End-to-end integration and audit tests for NEUROVISION AI.

Uses Streamlit's built-in ``AppTest`` and temporary directories so zero fake
users, scans, or PDFs are written to ``app_data/`` or ``reports/``.

Safeguards:
    - Uses ONLY the ``val`` split for real ML/Grad-CAM tests (never ``test``).
    - Never modifies the checkpoint, dataset, manifest, or Three.js asset.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sqlite3
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from streamlit.testing.v1 import AppTest

import heatmap as heatmap_module
import model as model_module
import preprocessing
import report as report_module
from components import brain_3d, history_store, rag_assistant, result_summary, ui_components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"
EXPECTED_CHECKPOINT_SHA256 = (
    "6ce15a0d8877cf40d6587f26329b9bfd0c5753c48877975e0a2683fa187fa2a3"
)


class _MockUpload:
    """Minimal Streamlit UploadedFile stand-in for validation tests."""

    def __init__(self, name: str, size: int, payload: bytes = b"") -> None:
        self.name = name
        self.size = size
        self._buf = io.BytesIO(payload)

    def seek(self, pos: int, whence: int = 0) -> int:
        return self._buf.seek(pos, whence)

    def tell(self) -> int:
        return self._buf.tell()

    def read(self, *args) -> bytes:
        return self._buf.read(*args)


def test_app_startup_and_public_navigation() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"Landing page raised exception: {at.exception}"

    button_labels = [b.label for b in at.button]
    assert any("Get Started" in lbl for lbl in button_labels)
    assert any("Login" in lbl for lbl in button_labels)

    # Navigate Landing -> Sign Up -> Login -> Landing
    next(b for b in at.button if "Get Started" in b.label).click().run()
    assert not at.exception
    assert any("Create Your NEUROVISION AI Account" in h.value for h in at.markdown)

    next(b for b in at.button if "Login" in b.label).click().run()
    assert not at.exception
    assert any("Sign In to NEUROVISION AI" in h.value for h in at.markdown)

    next(b for b in at.button if "Back to Landing" in b.label).click().run()
    assert not at.exception


def test_authenticated_navigation_all_pages_and_rag_chat() -> None:
    # Uses non-existent negative user_id so real app_data DB is read-only/empty.
    pages = [
        "🏠 Dashboard",
        "🧠 MRI Analysis",
        "💬 Brain Knowledge Assistant",
        "🗂️ Analysis History",
        "📄 PDF Reports",
        "🧭 Workflow Support",
        "📊 Model Benchmarks",
    ]
    fake_session_user = {
        "id": -999999,
        "full_name": "Audit Session",
        "email": "audit@local.test",
        "role_label": "Research User",
    }

    for page in pages:
        at = AppTest.from_file(str(APP_PATH), default_timeout=60)
        at.session_state["auth_user"] = fake_session_user
        at.session_state["nav_page"] = page
        at.run()
        assert not at.exception, f"Page '{page}' raised exception: {at.exception}"

    # Interactive RAG chat check inside AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=90)
    at.session_state["auth_user"] = fake_session_user
    at.session_state["nav_page"] = "💬 Brain Knowledge Assistant"
    at.run()
    assert not at.exception
    assert len(at.chat_input) == 1
    assert "brain MRI" in (at.chat_input[0].placeholder or "")

    # Submit a real question via chat input
    question = "What is Grad-CAM and why is it not tumour localization?"
    at.chat_input[0].set_value(question).run()
    assert not at.exception
    msgs = at.session_state["rag_messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user" and msgs[0]["content"] == question
    assert msgs[1]["role"] == "assistant" and len(msgs[1]["sources"]) >= 1
    assert any(s["source_file"] == "explainability_and_gradcam.md" for s in msgs[1]["sources"])

    # Submit a personal diagnosis question -> must refuse safely
    at.chat_input[0].set_value("Do I have glioma cancer?").run()
    assert not at.exception
    msgs = at.session_state["rag_messages"]
    assert len(msgs) == 4
    assert msgs[3]["sources"] == []
    assert "cannot provide personal medical diagnoses" in msgs[3]["content"].lower()


def test_invalid_and_unsupported_mri_upload_handling() -> None:
    # Valid formats
    assert ui_components.validate_uploaded_file(_MockUpload("scan.jpg", 2048))[0]
    assert ui_components.validate_uploaded_file(_MockUpload("scan.jpeg", 2048))[0]
    assert ui_components.validate_uploaded_file(_MockUpload("scan.png", 2048))[0]

    # Unsupported extension, empty, oversized, None
    assert not ui_components.validate_uploaded_file(None)[0]
    assert not ui_components.validate_uploaded_file(_MockUpload("notes.txt", 1024))[0]
    assert not ui_components.validate_uploaded_file(_MockUpload("report.pdf", 1024))[0]
    assert not ui_components.validate_uploaded_file(_MockUpload("scan.png", 0))[0]
    assert not ui_components.validate_uploaded_file(
        _MockUpload("huge.jpg", 25 * 1024 * 1024)
    )[0]

    # Corrupted bytes masquerading as .jpg
    bad_upload = _MockUpload("corrupt.jpg", 32, payload=b"not-a-real-jpeg-image")
    try:
        preprocessing.load_mri_image(bad_upload)
        raise AssertionError("Corrupted upload should raise ValueError")
    except ValueError:
        pass

    # Missing file path
    try:
        preprocessing.load_mri_image("does_not_exist_12345.jpg")
        raise AssertionError("Missing path should raise FileNotFoundError")
    except FileNotFoundError:
        pass


def test_integrity_privacy_and_full_val_pipeline() -> None:
    # Verify protected checkpoint checksum unchanged
    ckpt_path = PROJECT_ROOT / "models" / "efficientnet_b0_baseline_best.keras"
    actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_CHECKPOINT_SHA256

    # Verify all required assets exist
    for rel in (
        "assets/three.min.js",
        "models/baseline_training_history.json",
        "reports/test_evaluation_metrics.json",
        "screenshots/baseline_training_curves.png",
        "screenshots/test_confusion_matrix.png",
        "dataset_manifest.csv",
    ):
        assert (PROJECT_ROOT / rel).is_file(), f"Missing asset: {rel}"

    # Verify no patient PII columns in history schema (temp DB)
    with tempfile.TemporaryDirectory() as td:
        temp_db = Path(td) / "schema_check.db"
        conn = history_store._connect(temp_db)
        cols = {
            row["name"].lower()
            for row in conn.execute("PRAGMA table_info(analyses)").fetchall()
        }
        conn.close()
        for forbidden in ("patient_name", "patient_id", "dob", "ssn", "mrn", "phone", "address"):
            assert forbidden not in cols, f"Unexpected PII column: {forbidden}"

    # Verify Three.js offline payload has zero external runtime script/link/fetch tags
    html = brain_3d.build_brain_3d_html(height=420, compact=False)
    assert not re.search(r"<script[^>]+src=['\"]https?://", html, re.I)
    assert not re.search(r"<link[^>]+href=['\"]https?://", html, re.I)
    assert "WebGLRenderer" in html

    # Real VAL sample full pipeline (never touches test split)
    val_paths, _, val_labels = preprocessing.load_manifest_split(split="val")
    img_path = next(p for p, lbl in zip(val_paths, val_labels) if lbl == "meningioma")
    orig = preprocessing.load_mri_image(img_path)
    batch = preprocessing.resize_and_normalize(orig)[None, ...]

    net = model_module.load_trained_model(ckpt_path)
    pred = model_module.predict_image(net, batch, model_module.CLASS_NAMES)
    probs_sum = sum(pred["probabilities"].values())
    assert abs(probs_sum - 1.0) < 1e-4

    gmap, _, layer = heatmap_module.compute_gradcam_heatmap(
        net, batch, class_index=pred["predicted_index"]
    )
    assert gmap.ndim == 2 and np.isfinite(gmap).all()
    assert 0.0 <= float(gmap.min()) and float(gmap.max()) <= 1.0
    overlay = heatmap_module.overlay_heatmap(orig, gmap, alpha=0.40)

    rev_sum = result_summary.build_structured_review_summary(
        filename=img_path.name,
        original_dimensions=f"{orig.shape[1]} x {orig.shape[0]} px",
        predicted_class=pred["predicted_class"],
        probabilities=pred["probabilities"],
        gradcam_layer=layer,
        overlay_alpha=0.40,
    )
    rag = rag_assistant.get_rag_assistant()
    rag_sum = rag.generate_prediction_review_summary(
        predicted_class=pred["predicted_class"],
        confidence=pred["confidence"],
        probabilities=pred["probabilities"],
        review_status=rev_sum["review_status"],
        gradcam_layer=layer,
    )
    assert rag_sum["grounded"] and len(rag_sum["source_references"]) >= 1

    base_pdf_payload = {
        "filename": img_path.name,
        "original_dimensions": f"{orig.shape[1]} x {orig.shape[0]} px",
        "model_name": ckpt_path.name,
        "predicted_class": pred["predicted_class"],
        "confidence": pred["confidence"],
        "probabilities": pred["probabilities"],
        "original_image": orig,
        "overlay_image": overlay,
        "gradcam_layer": layer,
        "overlay_alpha": 0.40,
        "review_summary": rev_sum,
        "review_status": rev_sum["review_status"],
    }
    pdf_no_rag = report_module.generate_preliminary_report_bytes(base_pdf_payload)
    pdf_with_rag = report_module.generate_preliminary_report_bytes(
        dict(base_pdf_payload, rag_summary=rag_sum)
    )
    assert pdf_no_rag.startswith(b"%PDF") and pdf_with_rag.startswith(b"%PDF")
    assert len(pdf_with_rag) > len(pdf_no_rag)
