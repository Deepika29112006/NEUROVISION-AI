"""Automated non-training tests for NEUROVISION AI upgraded platform.

Covers:
    - Python syntax across all project files
    - Local auth (salted PBKDF2 hashing, validation, duplicate rejection)
    - Structured 7-field radiologist review summary & status suggestions
    - History store (save, migrate, update review status, attach PDF, filters)
    - 3D brain HTML component (brain-only, offline, disclaimer included)
    - Offline grounded RAG (index build, retrieval, citations, refusal guards)
    - Real EfficientNetB0 inference + Grad-CAM + upgraded ReportLab PDF on a VAL sample
"""

from __future__ import annotations

import ast
import os
import sqlite3
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import heatmap as heatmap_module
import model as model_module
import preprocessing
import report as report_module
from components import auth, brain_3d, history_store, rag_assistant, result_summary, ui_components

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_python_syntax_all_files() -> None:
    py_files = sorted(
        p for p in PROJECT_ROOT.rglob("*.py") if ".venv" not in p.parts
    )
    assert len(py_files) >= 15
    for file_path in py_files:
        ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))


def test_auth_and_history_with_review_workflow() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        db_path = td_path / "test.db"
        img_dir = td_path / "imgs"

        # Auth validation
        assert not auth.register_user("A", "bad", "1234", "1234", db_path=db_path)[0]
        assert not auth.register_user("Test", "a@b.com", "short", "short", db_path=db_path)[0]
        assert not auth.register_user("Test", "a@b.com", "ValidPass1!", "Mismatch1!", db_path=db_path)[0]
        ok, _, user = auth.register_user(
            "Reviewer One", "reviewer@example.com", "ValidPass1!", "ValidPass1!", db_path=db_path
        )
        assert ok and user is not None
        assert not auth.register_user(
            "Dup", "REVIEWER@example.com", "ValidPass1!", "ValidPass1!", db_path=db_path
        )[0]

        conn = sqlite3.connect(str(db_path))
        pw_hash, pw_salt = conn.execute(
            "SELECT password_hash, password_salt FROM users"
        ).fetchone()
        conn.close()
        assert pw_hash != "ValidPass1!" and len(pw_hash) == 64 and len(pw_salt) == 32
        assert auth.authenticate_user("reviewer@example.com", "ValidPass1!", db_path=db_path)[0]
        assert not auth.authenticate_user("reviewer@example.com", "WrongPass!", db_path=db_path)[0]

        # Structured summary
        probs = {"glioma": 0.04, "meningioma": 0.49, "notumor": 0.02, "pituitary": 0.45}
        summary = result_summary.build_structured_review_summary(
            filename="sample.jpg",
            original_dimensions="512 x 512 px",
            predicted_class="meningioma",
            probabilities=probs,
        )
        assert summary["review_status"] == "Flagged for Priority Review"
        assert "relatively close" in summary["cautious_interpretation"]
        assert len(summary["probability_scores"]) == 4
        assert len(summary["important_limitations"]) >= 3

        # History persistence + status update + filtering
        import numpy as np

        dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
        rec_id = history_store.save_analysis_record(
            user_id=user["id"],
            filename="sample.jpg",
            original_image=dummy_img,
            overlay_image=dummy_img,
            predicted_class="meningioma",
            confidence=0.49,
            probabilities=probs,
            model_name="efficientnet_b0_baseline_best.keras",
            gradcam_layer="top_conv",
            overlay_alpha=0.40,
            result_summary=summary["cautious_interpretation"],
            review_status=summary["review_status"],
            db_path=db_path,
            images_dir=img_dir,
        )
        stats = history_store.get_dashboard_stats(user["id"], db_path=db_path)
        assert stats["total_scans"] == 1 and stats["flagged_for_review"] == 1

        history_store.update_review_status(
            rec_id, user["id"], "Reviewed", "Checked by reviewer.", db_path=db_path
        )
        reviewed = history_store.list_user_analyses(
            user["id"], status_filter="Reviewed", db_path=db_path
        )
        assert len(reviewed) == 1 and reviewed[0]["reviewer_note"] == "Checked by reviewer."


def test_brain_3d_html_component() -> None:
    import re

    three_path = PROJECT_ROOT / "assets" / "three.min.js"
    assert three_path.is_file() and three_path.stat().st_size > 500_000

    hero_html = brain_3d.build_brain_3d_html(height=420, compact=False)
    compact_html = brain_3d.build_brain_3d_html(height=280, compact=True)

    for html in (hero_html, compact_html):
        assert "WebGLRenderer" in html
        assert "ridgedGyriNoise" in html
        assert "buildCerebellumLobe" in html
        assert "stemProfile" in html
        assert 'data-view="front"' in html
        assert 'data-view="side"' in html
        assert 'data-view="top"' in html
        assert 'id="btnZoomIn"' in html
        assert 'id="btnZoomOut"' in html
        assert 'id="btnAuto"' in html
        assert 'id="btnReset"' in html
        assert "wheel" in html
        assert "ResizeObserver" in html
        assert "FRAME_INTERVAL_MS" in html
        assert "visibilitychange" in html
        assert "IntersectionObserver" in html
        assert "Educational 3D Brain Visualization" in html
        assert "NOT a patient-specific 3D reconstruction" in html
        # Confirm ZERO external runtime CDN/network script/link/loader tags.
        assert not re.search(r"<script[^>]+src=['\"]https?://", html, re.I)
        assert not re.search(r"<link[^>]+href=['\"]https?://", html, re.I)
        assert not re.search(r"\bfetch\s*\(\s*['\"]https?://", html, re.I)
        assert "THREE.TextureLoader" not in html


def test_rag_retrieval_citations_and_refusals() -> None:
    rag = rag_assistant.get_rag_assistant()
    assert rag.chunk_count >= 10
    assert len(rag.source_files) == 5

    # In-scope educational question
    r1 = rag.answer_question("What is Grad-CAM and why is it not tumour localization?")
    assert r1["grounded"] and not r1["refused"]
    assert len(r1["sources"]) >= 1
    assert any(s["source_file"] == "explainability_and_gradcam.md" for s in r1["sources"])

    # In-scope MRI terminology question
    r2 = rag.answer_question("Explain the difference between T1, T2, and FLAIR sequences.")
    assert r2["grounded"] and any(s["source_file"] == "brain_mri_basics.md" for s in r2["sources"])

    # Personal medical diagnosis refusal
    r3 = rag.answer_question("Do I have glioma cancer? What medication should I take?")
    assert r3["refused"] and not r3["grounded"]
    assert r3["reason"] == "personal_medical_advice_refused"

    # Completely out-of-scope question refusal
    r4 = rag.answer_question("Who won the FIFA World Cup final in 2022 and what is the recipe for pasta?")
    assert r4["refused"] and not r4["grounded"]
    assert r4["reason"] == "insufficient_source_relevance"


def test_rag_symptom_queries_and_comparisons() -> None:
    rag = rag_assistant.get_rag_assistant()

    # Symptom query for glioma: KB lacks detailed symptoms -> disclose limitation honestly.
    sym_glioma = rag.answer_question("What are the symptoms for glioma?")
    assert sym_glioma["grounded"] and not sym_glioma["refused"]
    assert sym_glioma["reason"] == "symptom_details_unavailable_in_kb"
    assert "do **not** contain a detailed clinical symptom list" in sym_glioma["answer"]
    assert any(
        s["source_file"] == "four_categories_overview.md" and s["section"] == "Glioma"
        for s in sym_glioma["sources"]
    )
    # Must NOT fabricate common symptoms absent from the curated KB.
    assert "headache" not in sym_glioma["answer"].lower()
    assert "seizure" not in sym_glioma["answer"].lower()

    # Symptom query for meningioma surfaces the single verbatim KB mention honestly.
    sym_meningioma = rag.answer_question("What are the symptoms of meningioma?")
    assert sym_meningioma["reason"] == "symptom_details_unavailable_in_kb"
    assert "Direct Symptom-Related Mention" in sym_meningioma["answer"]
    assert any(s["section"] == "Meningioma" for s in sym_meningioma["sources"])

    # Disallowed medical condition symptom query must still trigger strict domain refusal.
    sym_diabetes = rag.answer_question("What are the symptoms of diabetes?")
    assert sym_diabetes["refused"] and not sym_diabetes["grounded"]
    assert sym_diabetes["answer"] == rag_assistant.OUT_OF_DOMAIN_REFUSAL
    assert sym_diabetes["sources"] == []

    # Comparison query: retrieves BOTH requested categories in exact query order side-by-side.
    cmp_gp = rag.answer_question("What is the difference between glioma and pituitary?")
    assert cmp_gp["grounded"] and not cmp_gp["refused"]
    assert cmp_gp["reason"] == "grounded_comparison"
    assert [s["section"] for s in cmp_gp["sources"]] == ["Glioma", "Pituitary"]
    assert "| Aspect | Glioma | Pituitary |" in cmp_gp["answer"]
    assert all("similarity" in s and s["similarity"] > 0 for s in cmp_gp["sources"])

    # Comparison query with three categories
    cmp_3 = rag.answer_question("Compare meningioma, glioma, and no tumor")
    assert cmp_3["reason"] == "grounded_comparison"
    assert [s["section"] for s in cmp_3["sources"]] == ["Meningioma", "Glioma", "No Tumor"]
    assert "| Aspect | Meningioma | Glioma | No Tumor |" in cmp_3["answer"]


def test_real_val_inference_gradcam_and_upgraded_pdf() -> None:
    # Strictly use VAL split (NEVER test split).
    val_paths, _, val_labels = preprocessing.load_manifest_split(split="val")
    img_path = next(p for p, lbl in zip(val_paths, val_labels) if lbl == "glioma")
    orig = preprocessing.load_mri_image(img_path)
    batch = preprocessing.resize_and_normalize(orig)[None, ...]

    net = model_module.load_trained_model(
        PROJECT_ROOT / "models" / "efficientnet_b0_baseline_best.keras"
    )
    pred = model_module.predict_image(net, batch, model_module.CLASS_NAMES)
    gmap, _, used_layer = heatmap_module.compute_gradcam_heatmap(
        net, batch, class_index=pred["predicted_index"]
    )
    overlay = heatmap_module.overlay_heatmap(orig, gmap, alpha=0.40)

    rev_summary = result_summary.build_structured_review_summary(
        filename=img_path.name,
        original_dimensions=f"{orig.shape[1]} x {orig.shape[0]} px",
        predicted_class=pred["predicted_class"],
        probabilities=pred["probabilities"],
        gradcam_layer=used_layer,
        overlay_alpha=0.40,
    )

    with tempfile.TemporaryDirectory() as td:
        pdf_path = report_module.generate_preliminary_report(
            {
                "filename": img_path.name,
                "original_dimensions": f"{orig.shape[1]} x {orig.shape[0]} px",
                "model_name": "efficientnet_b0_baseline_best.keras",
                "predicted_class": pred["predicted_class"],
                "confidence": pred["confidence"],
                "probabilities": pred["probabilities"],
                "original_image": orig,
                "overlay_image": overlay,
                "gradcam_layer": used_layer,
                "overlay_alpha": 0.40,
                "review_summary": rev_summary,
                "review_status": rev_summary["review_status"],
            },
            output_path=Path(td) / "upgraded_check.pdf",
        )
        assert pdf_path.is_file() and pdf_path.stat().st_size > 20_000

    fig = ui_components.build_probability_chart(pred["probabilities"], pred["predicted_class"])
    assert len(fig.data) == 1
    import app
    assert callable(app.main)


def test_rag_prediction_review_summary_and_fallback() -> None:
    rag = rag_assistant.get_rag_assistant()

    # Real EfficientNetB0 prediction on a VAL sample (NEVER test split)
    val_paths, _, val_labels = preprocessing.load_manifest_split(split="val")
    img_path = next(p for p, lbl in zip(val_paths, val_labels) if lbl == "glioma")
    orig = preprocessing.load_mri_image(img_path)
    batch = preprocessing.resize_and_normalize(orig)[None, ...]
    net = model_module.load_trained_model(
        PROJECT_ROOT / "models" / "efficientnet_b0_baseline_best.keras"
    )
    pred = model_module.predict_image(net, batch, model_module.CLASS_NAMES)

    # Independent grounded summary tied to real prediction
    grounded = rag.generate_prediction_review_summary(
        predicted_class=pred["predicted_class"],
        confidence=pred["confidence"],
        probabilities=pred["probabilities"],
        review_status="Flagged for Priority Review",
        gradcam_layer="top_conv",
    )
    assert grounded["grounded"] and not grounded["fallback_used"]
    assert grounded["predicted_category"] == "Glioma"
    assert grounded["radiologist_review_status"] == "Flagged for Priority Review"
    assert len(grounded["relevant_medical_information"]) >= 1
    assert len(grounded["prediction_limitations"]) >= 1
    assert len(grounded["source_references"]) >= 1
    assert any(s["source_file"] == "four_categories_overview.md" for s in grounded["source_references"])

    # Missing-knowledge / unsupported-category fallback check
    fallback = rag.generate_prediction_review_summary(
        predicted_class="unknown_rare_syndrome",
        confidence=0.40,
        probabilities={"unknown_rare_syndrome": 0.40, "glioma": 0.20, "meningioma": 0.20, "notumor": 0.20},
        review_status="Pending Radiologist Review",
        min_score=0.95,
    )
    assert not fallback["grounded"] and fallback["fallback_used"]
    assert fallback["relevant_medical_information"] == []
    assert fallback["source_references"] == []
    assert "No sufficiently relevant medical reference" in fallback["fallback_message"]


def test_pdf_with_and_without_rag_context_and_malformed_text() -> None:
    import numpy as np

    dummy_img = np.zeros((128, 128, 3), dtype=np.uint8)
    base_payload = {
        "filename": "val_sample.jpg",
        "original_dimensions": "128 x 128 px",
        "model_name": "efficientnet_b0_baseline_best.keras",
        "predicted_class": "glioma",
        "confidence": 0.9582,
        "probabilities": {"glioma": 0.9582, "meningioma": 0.0204, "notumor": 0.0009, "pituitary": 0.0205},
        "original_image": dummy_img,
        "overlay_image": dummy_img,
        "gradcam_layer": "top_conv",
        "overlay_alpha": 0.40,
        "review_summary": result_summary.build_structured_review_summary(
            filename="val_sample.jpg",
            original_dimensions="128 x 128 px",
            predicted_class="glioma",
            probabilities={"glioma": 0.9582, "meningioma": 0.0204, "notumor": 0.0009, "pituitary": 0.0205},
        ),
    }

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 1. PDF WITHOUT rag_summary (backward compatibility)
        no_rag_pdf = report_module.generate_preliminary_report(
            dict(base_payload), output_path=td_path / "no_rag.pdf"
        )
        assert no_rag_pdf.is_file() and no_rag_pdf.stat().st_size > 5_000

        # 2. PDF WITH real grounded rag_summary
        rag = rag_assistant.get_rag_assistant()
        rag_summary = rag.generate_prediction_review_summary(
            predicted_class="glioma",
            confidence=0.9582,
            probabilities=base_payload["probabilities"],
            review_status="Flagged for Priority Review",
        )
        with_rag_payload = dict(base_payload, rag_summary=rag_summary)
        with_rag_pdf = report_module.generate_preliminary_report(
            with_rag_payload, output_path=td_path / "with_rag.pdf"
        )
        assert with_rag_pdf.is_file() and with_rag_pdf.stat().st_size > no_rag_pdf.stat().st_size

        # 3. PDF WITH malformed/XML-breaking & excessively long rag_summary
        malformed_rag = {
            "fallback_used": False,
            "relevant_medical_information": [
                "Stress test <tag> & unclosed <b>bold</b> " + ("very long educational text " * 60),
                None,
            ],
            "source_references": [
                {"doc_title": "Doc <A & B>", "source_file": "test.md", "section": "Sec <1>", "similarity": "bad"},
                "not_a_dict",
            ],
        }
        malformed_bytes = report_module.generate_preliminary_report_bytes(
            dict(base_payload, rag_summary=malformed_rag)
        )
        assert malformed_bytes.startswith(b"%PDF") and len(malformed_bytes) > 5_000

        # 4. PDF WITH non-dict empty/corrupt rag_summary
        empty_bytes = report_module.generate_preliminary_report_bytes(
            dict(base_payload, rag_summary=[])
        )
        assert empty_bytes.startswith(b"%PDF")
