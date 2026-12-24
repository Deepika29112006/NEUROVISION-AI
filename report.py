"""Preliminary PDF report generation module for NEUROVISION AI (Phase 5).

Uses ReportLab to generate clean, structured preliminary summary PDFs from
real model inference outputs, Grad-CAM attention overlays, and mandatory
clinical/educational disclaimers.

This module must never produce fabricated medical reports or claim that an AI
classification result represents a confirmed medical diagnosis or confirmed
tumour localization.
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from PIL import Image
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"

DISCLAIMER_TEXT = (
    "DISCLAIMER: NEUROVISION AI is an assistive prototype for RESEARCH AND "
    "EDUCATIONAL PURPOSES ONLY. Output probabilities are NOT clinical certainty, "
    "and predictions are NOT a confirmed medical diagnosis. A qualified "
    "radiologist or licensed healthcare professional must perform all clinical "
    "interpretations."
)

GRADCAM_PDF_CAPTION = (
    "Grad-CAM Overlay (AI attention visualization only — NOT a tumour "
    "segmentation or confirmed tumour location)."
)

LIMITATIONS_LIST = [
    "This model performs image-level classification across four categories "
    "(glioma, meningioma, notumor, pituitary) only.",
    "Output softmax scores represent uncalibrated model confidence and are NOT "
    "clinical probabilities or diagnostic certainty.",
    "Grad-CAM highlights relative feature-map regions that influenced the "
    "model score; it does not localize, measure, or confirm tumour boundaries.",
    "The training dataset lacked patient identifiers; patient-level "
    "generalization has not been validated.",
    "Variations in MRI scanner hardware, imaging sequence, orientation, crop "
    "margins, or embedded text markers may affect model predictions.",
    "A qualified radiologist must make all final clinical interpretations.",
]

REQUIRED_PAYLOAD_KEYS = (
    "filename",
    "predicted_class",
    "confidence",
    "probabilities",
    "original_image",
    "overlay_image",
    "model_name",
)


def validate_report_payload(payload: dict[str, Any]) -> None:
    """Validate that a report payload contains genuine required review fields.

    Raises:
        ValueError: If ``payload`` is empty, malformed, or missing fields.
    """
    if not isinstance(payload, dict) or not payload:
        raise ValueError(
            "A non-empty report payload derived from real model output is required."
        )

    missing = [key for key in REQUIRED_PAYLOAD_KEYS if key not in payload or payload[key] is None]
    if missing:
        raise ValueError(f"Report payload is missing required fields: {missing}")

    probs = payload["probabilities"]
    if not isinstance(probs, dict) or not probs:
        raise ValueError("payload['probabilities'] must be a non-empty dict.")

    for key in ("original_image", "overlay_image"):
        arr = payload[key]
        if not isinstance(arr, np.ndarray) or arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"payload['{key}'] must be an RGB NumPy array of shape (H, W, 3).")


def _sanitize_pdf_text(value: Any, max_len: int = 650) -> str:
    """Safely convert, strip Markdown noise, truncate, and XML-escape text for ReportLab."""
    if value is None:
        return ""
    text = str(value).replace("**", "").replace("`", "")
    # Remove non-printable control characters except spaces/newlines.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return xml_escape(text)


def _array_to_png_buffer(image_array: np.ndarray) -> io.BytesIO:
    """Encode an RGB uint8 NumPy image array to an in-memory PNG stream."""
    buf = io.BytesIO()
    Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8), mode="RGB").save(
        buf, format="PNG"
    )
    buf.seek(0)
    return buf


def _build_probability_drawing(
    probabilities: dict[str, float],
    width: float = 16.5 * cm,
    height: float = 4.3 * cm,
) -> Drawing:
    """Create a vector ReportLab horizontal bar chart of class probabilities."""
    ordered = list(probabilities.items())
    labels = [name for name, _ in reversed(ordered)]
    values = [round(float(val) * 100.0, 2) for _, val in reversed(ordered)]

    drawing = Drawing(width, height)
    drawing.add(
        String(
            0,
            height - 12,
            "Class Probability Scores (%) — Not Clinical Certainty",
            fontName="Helvetica-Bold",
            fontSize=10,
            fillColor=colors.HexColor("#1B365D"),
        )
    )

    chart = HorizontalBarChart()
    chart.x = 2.8 * cm
    chart.y = 0.7 * cm
    chart.width = width - 4.0 * cm
    chart.height = height - 1.6 * cm
    chart.data = [values]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 9
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = colors.HexColor("#2E6F95")
    chart.barLabelFormat = "%.1f%%"
    chart.barLabels.nudge = 4
    chart.barLabels.boxAnchor = "w"
    chart.barLabels.textAnchor = "start"
    chart.barLabels.fontSize = 8
    chart.barLabels.fontName = "Helvetica-Bold"
    drawing.add(chart)
    return drawing


def _build_pdf_document(payload: dict[str, Any], target: io.BytesIO | Path) -> None:
    """Compose the preliminary A4 PDF summary into ``target``."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NeuroTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17,
        textColor=colors.white,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "NeuroSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#DCE9F5"),
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        textColor=colors.HexColor("#1B365D"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyTextClean",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#222222"),
    )
    caption_style = ParagraphStyle(
        "CaptionText",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#4A5568"),
        alignment=1,
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerText",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.8,
        leading=12.5,
        textColor=colors.HexColor("#7B341E"),
    )

    doc = SimpleDocTemplate(
        target if isinstance(target, io.BytesIO) else str(target),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title="NEUROVISION AI - Preliminary Brain MRI Review Summary",
    )

    story: list[Any] = []
    content_width = A4[0] - doc.leftMargin - doc.rightMargin

    # Brand header banner
    header_table = Table(
        [
            [
                Paragraph("NEUROVISION AI", title_style),
            ],
            [
                Paragraph(
                    "Preliminary AI-Assisted Brain MRI Review Summary (Research & Educational Prototype)",
                    subtitle_style,
                )
            ],
        ],
        colWidths=[content_width],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1B365D")),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 0), (0, 0), 2),
                ("TOPPADDING", (0, 1), (0, 1), 0),
                ("BOTTOMPADDING", (0, 1), (0, 1), 12),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 0.35 * cm))

    # Prominent disclaimer box
    disclaimer_table = Table(
        [[Paragraph(DISCLAIMER_TEXT, disclaimer_style)]],
        colWidths=[content_width],
    )
    disclaimer_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF3CD")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#D69E2E")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(disclaimer_table)
    story.append(Spacer(1, 0.3 * cm))

    # Case & model metadata
    generated_at = payload.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    image_dims = payload.get("original_dimensions") or (
        f"{payload['original_image'].shape[1]} x {payload['original_image'].shape[0]}"
    )
    gradcam_layer = payload.get("gradcam_layer", "top_conv")
    alpha_val = payload.get("overlay_alpha", 0.40)

    story.append(Paragraph("1. Review Summary & Model Metadata", section_style))
    meta_cell_style = ParagraphStyle(
        "MetaCell",
        parent=body_style,
        fontSize=8.0,
        leading=10.5,
    )
    meta_rows = [
        [
            "Uploaded Filename",
            Paragraph(str(payload["filename"]), meta_cell_style),
            "Generated At",
            Paragraph(str(generated_at), meta_cell_style),
        ],
        [
            "Original Dimensions",
            Paragraph(str(image_dims), meta_cell_style),
            "Model Checkpoint",
            Paragraph(str(payload["model_name"]), meta_cell_style),
        ],
        [
            "Predicted Category",
            Paragraph(str(payload["predicted_class"]), meta_cell_style),
            "Model Score (Top Class)*",
            Paragraph(f"{float(payload['confidence']) * 100.0:.2f}%", meta_cell_style),
        ],
        [
            "Grad-CAM Layer",
            Paragraph(str(gradcam_layer), meta_cell_style),
            "Overlay Opacity",
            Paragraph(f"{float(alpha_val):.2f}", meta_cell_style),
        ],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[3.4 * cm, 4.1 * cm, 4.1 * cm, 5.8 * cm],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F0F4F8")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)
    story.append(
        Paragraph(
            "*Model scores reflect softmax outputs from an image-level classifier and do NOT indicate clinical certainty.",
            ParagraphStyle(
                "Footnote",
                parent=body_style,
                fontSize=7.8,
                textColor=colors.HexColor("#4A5568"),
                spaceBefore=3,
            ),
        )
    )

    # Side-by-side images
    story.append(Paragraph("2. Uploaded MRI & Grad-CAM Attention Visualization", section_style))
    orig_buf = _array_to_png_buffer(payload["original_image"])
    overlay_buf = _array_to_png_buffer(payload["overlay_image"])
    img_size = 7.4 * cm
    img_table = Table(
        [
            [
                RLImage(orig_buf, width=img_size, height=img_size, kind="proportional"),
                RLImage(overlay_buf, width=img_size, height=img_size, kind="proportional"),
            ],
            [
                Paragraph("Uploaded MRI Image (Converted to RGB)", caption_style),
                Paragraph(GRADCAM_PDF_CAPTION, caption_style),
            ],
        ],
        colWidths=[content_width / 2.0, content_width / 2.0],
    )
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                ("VALIGN", (0, 1), (-1, 1), "TOP"),
                ("BOX", (0, 0), (0, 0), 0.6, colors.HexColor("#CBD5E0")),
                ("BOX", (1, 0), (1, 0), 0.6, colors.HexColor("#CBD5E0")),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                ("TOPPADDING", (0, 1), (-1, 1), 4),
            ]
        )
    )
    story.append(img_table)

    # Class probability table + vector bar chart
    story.append(Paragraph("3. Predicted Class Probability Scores", section_style))
    prob_rows = [["Image Category", "Model Score (Softmax)", "Percentage", "Note"]]
    top_class = str(payload["predicted_class"])
    for cls_name, score in sorted(
        payload["probabilities"].items(),
        key=lambda item: float(item[1]),
        reverse=True,
    ):
        note = "Top predicted class" if cls_name == top_class else ""
        prob_rows.append(
            [
                str(cls_name),
                f"{float(score):.6f}",
                f"{float(score) * 100.0:.2f}%",
                note,
            ]
        )

    prob_table = Table(
        prob_rows,
        colWidths=[4.2 * cm, 4.2 * cm, 3.2 * cm, 5.8 * cm],
    )
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E6F95")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EBF8FF")),
                ("ALIGN", (1, 1), (2, -1), "RIGHT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(prob_table)
    story.append(Spacer(1, 0.25 * cm))
    story.append(_build_probability_drawing(payload["probabilities"], width=content_width))

    # Optional structured AI-Assisted Radiologist Review Summary
    section_num = 4
    review_summary = payload.get("review_summary")
    if isinstance(review_summary, dict) and review_summary:
        story.append(
            Paragraph(f"{section_num}. AI-Assisted Radiologist Review Summary", section_style)
        )
        section_num += 1
        rev_status = _sanitize_pdf_text(
            review_summary.get("review_status")
            or payload.get("review_status")
            or "Pending Radiologist Review",
            max_len=120,
        )
        summary_rows = [
            ["Review Status", Paragraph(rev_status, meta_cell_style)],
            [
                "Image Reference",
                Paragraph(_sanitize_pdf_text(review_summary.get("uploaded_image_info", ""), 300), meta_cell_style),
            ],
            [
                "Grad-CAM Reference",
                Paragraph(_sanitize_pdf_text(review_summary.get("gradcam_reference", ""), 350), meta_cell_style),
            ],
            [
                "Cautious Interpretation",
                Paragraph(_sanitize_pdf_text(review_summary.get("cautious_interpretation", ""), 700), meta_cell_style),
            ],
            [
                "Radiologist Recommendation",
                Paragraph(_sanitize_pdf_text(review_summary.get("radiologist_recommendation", ""), 450), meta_cell_style),
            ],
        ]
        summary_table = Table(summary_rows, colWidths=[4.8 * cm, content_width - 4.8 * cm])
        summary_table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (0, -1), 8.2),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(summary_table)

    # Optional RAG-grounded Retrieved Medical Context section
    rag_summary = payload.get("rag_summary")
    if isinstance(rag_summary, dict) and rag_summary:
        story.append(Paragraph(f"{section_num}. Retrieved Medical Context", section_style))
        section_num += 1

        context_notice_style = ParagraphStyle(
            "RagNotice",
            parent=body_style,
            fontName="Helvetica-BoldOblique",
            fontSize=8.3,
            leading=11.5,
            textColor=colors.HexColor("#1E4E79"),
        )
        context_notice_table = Table(
            [
                [
                    Paragraph(
                        "INFORMATIONAL ONLY — NOT ACTUAL MRI FINDINGS: The educational "
                        "context below was retrieved from NEUROVISION AI's curated local "
                        "reference documents to explain general medical terminology and "
                        "model limitations. It is NOT a confirmed diagnosis or finding "
                        "observed on the uploaded scan.",
                        context_notice_style,
                    )
                ]
            ],
            colWidths=[content_width],
        )
        context_notice_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EBF5FB")),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#2E6F95")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(context_notice_table)
        story.append(Spacer(1, 0.2 * cm))

        raw_info = rag_summary.get("relevant_medical_information")
        info_items = raw_info if isinstance(raw_info, list) else []
        fallback_used = bool(rag_summary.get("fallback_used", False))

        if fallback_used or not info_items:
            fallback_text = _sanitize_pdf_text(
                rag_summary.get("fallback_message")
                or "No sufficiently relevant reference context was available in the local knowledge base. No medical references were invented.",
                max_len=450,
            )
            story.append(
                Paragraph(
                    f"<b>Context Unavailable:</b> {fallback_text}",
                    ParagraphStyle(
                        "RagFallback",
                        parent=body_style,
                        fontSize=8.6,
                        textColor=colors.HexColor("#7B341E"),
                    ),
                )
            )
        else:
            for item in info_items[:6]:
                safe_item = _sanitize_pdf_text(item, max_len=650)
                if safe_item:
                    story.append(Paragraph(f"&bull; {safe_item}", body_style))

        raw_sources = rag_summary.get("source_references")
        source_items = raw_sources if isinstance(raw_sources, list) else []
        valid_sources = [s for s in source_items[:6] if isinstance(s, dict)]
        if valid_sources:
            story.append(Spacer(1, 0.18 * cm))
            src_rows: list[list[Any]] = [
                ["Document Title", "Source File & Section", "Similarity"]
            ]
            for src in valid_sources:
                doc_title = _sanitize_pdf_text(src.get("doc_title", "Curated Reference"), 100)
                src_file = _sanitize_pdf_text(src.get("source_file", "unknown"), 80)
                section = _sanitize_pdf_text(src.get("section", "General"), 100)
                try:
                    sim_str = f"{float(src.get('similarity', 0.0)):.2f}"
                except (TypeError, ValueError):
                    sim_str = "N/A"
                src_rows.append(
                    [
                        Paragraph(doc_title, meta_cell_style),
                        Paragraph(f"{src_file} &bull; {section}", meta_cell_style),
                        Paragraph(sim_str, meta_cell_style),
                    ]
                )

            src_table = Table(
                src_rows,
                colWidths=[5.4 * cm, content_width - 7.4 * cm, 2.0 * cm],
            )
            src_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E6F95")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("ALIGN", (2, 0), (2, -1), "CENTER"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                    ]
                )
            )
            story.append(src_table)

    # Limitations & clinical responsibility (kept together to prevent orphan splits)
    limitations_block: list[Any] = [
        Paragraph(f"{section_num}. Limitations & Clinical Responsibility", section_style)
    ]
    for item in LIMITATIONS_LIST:
        limitations_block.append(Paragraph(f"&bull; {item}", body_style))

    limitations_block.append(Spacer(1, 0.25 * cm))
    limitations_block.append(
        Paragraph(
            "NEUROVISION AI Preliminary Report | Research & Educational Use Only | Not a Medical Diagnosis.",
            ParagraphStyle(
                "FooterStyle",
                parent=styles["Normal"],
                fontName="Helvetica",
                fontSize=7.8,
                textColor=colors.HexColor("#718096"),
                alignment=1,
            ),
        )
    )
    story.append(KeepTogether(limitations_block))

    doc.build(story)


def generate_preliminary_report_bytes(payload: dict[str, Any]) -> bytes:
    """Validate payload and return generated preliminary PDF bytes in memory."""
    validate_report_payload(payload)
    pdf_buffer = io.BytesIO()
    _build_pdf_document(payload, pdf_buffer)
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


def generate_preliminary_report(
    payload: dict[str, Any],
    output_path: Path | str | None = None,
) -> Path:
    """Generate and save a preliminary PDF review report using ReportLab.

    Args:
        payload: Verified inference and Grad-CAM dictionary.
        output_path: Optional destination path; defaults to a timestamped PDF
            inside ``reports/``.

    Returns:
        Path to the saved PDF report.
    """
    validate_report_payload(payload)

    if output_path is None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_stem = Path(str(payload["filename"])).stem.replace(" ", "_")
        target_path = REPORTS_DIR / f"neurovision_preliminary_{safe_stem}_{stamp}.pdf"
    else:
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

    _build_pdf_document(payload, target_path)
    return target_path
