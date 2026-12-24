"""Structured, cautious AI-assisted review summary helper for NEUROVISION AI.

Generates deterministic non-diagnostic summaries strictly from real
EfficientNetB0 outputs without inventing symptoms, patient details, tumour
locations, or clinical findings.
"""

from __future__ import annotations

from typing import Any

DISPLAY_LABELS: dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}

REVIEW_STATUS_OPTIONS: tuple[str, ...] = (
    "Pending Radiologist Review",
    "Flagged for Priority Review",
    "Reviewed",
)


def format_class_label(raw_label: str) -> str:
    """Convert internal manifest class keys to clean UI display labels."""
    return DISPLAY_LABELS.get(str(raw_label).lower(), str(raw_label))


def build_cautious_summary(
    predicted_class: str,
    probabilities: dict[str, float],
) -> str:
    """Create a cautious, plain-language summary paragraph from real scores."""
    ordered = sorted(
        probabilities.items(),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    top_label = format_class_label(predicted_class)
    top_score = float(probabilities.get(predicted_class, 0.0)) * 100.0

    margin_note = ""
    if len(ordered) >= 2:
        second_key, second_val = ordered[1]
        second_label = format_class_label(second_key)
        second_score = float(second_val) * 100.0
        gap = top_score - second_score
        if gap < 15.0:
            margin_note = (
                f" Model scores are relatively close: the runner-up category is "
                f"{second_label} ({second_score:.1f}%, margin {gap:.1f} percentage points). "
                "Extra caution is warranted during review."
            )
        else:
            margin_note = (
                f" The next highest score is {second_label} ({second_score:.1f}%)."
            )

    if predicted_class == "notumor":
        pattern_sentence = (
            f"The image-level classifier assigned its highest softmax score to "
            f"**{top_label}** ({top_score:.1f}%). This does not rule out subtle "
            "or unlisted abnormalities."
        )
    else:
        pattern_sentence = (
            f"The image-level classifier assigned its highest softmax score to the "
            f"**{top_label}** pattern category ({top_score:.1f}%).{margin_note}"
        )

    return (
        f"{pattern_sentence} "
        "Please treat this output strictly as a preliminary research/educational "
        "review aid — **not** as a confirmed medical diagnosis or tumour localization. "
        "Softmax scores are uncalibrated and do not represent clinical certainty. "
        "Grad-CAM highlights relative model attention only. A qualified radiologist "
        "must perform the final interpretation."
    )


def suggest_review_status(
    predicted_class: str,
    probabilities: dict[str, float],
) -> str:
    """Suggest an initial human-in-the-loop review status without diagnosing."""
    ordered = sorted(probabilities.items(), key=lambda item: float(item[1]), reverse=True)
    margin = (
        (float(ordered[0][1]) - float(ordered[1][1])) * 100.0
        if len(ordered) >= 2
        else 100.0
    )
    if predicted_class != "notumor" or margin < 15.0:
        return "Flagged for Priority Review"
    return "Pending Radiologist Review"


def build_structured_review_summary(
    filename: str,
    original_dimensions: str,
    predicted_class: str,
    probabilities: dict[str, float],
    gradcam_layer: str = "top_conv",
    overlay_alpha: float = 0.40,
    model_name: str = "efficientnet_b0_baseline_best.keras",
    review_status: str | None = None,
) -> dict[str, Any]:
    """Build the 7-field AI-Assisted Radiologist Review Summary.

    Contains zero fabricated patient details, symptoms, tumour locations,
    or confirmed radiological findings.
    """
    ordered = sorted(probabilities.items(), key=lambda item: float(item[1]), reverse=True)
    formatted_scores = [
        {
            "category": format_class_label(cls),
            "key": cls,
            "score": float(val),
            "percentage": f"{float(val) * 100.0:.2f}%",
        }
        for cls, val in ordered
    ]

    status = review_status or suggest_review_status(predicted_class, probabilities)
    cautious_text = build_cautious_summary(predicted_class, probabilities)

    margin_pp = (
        (float(ordered[0][1]) - float(ordered[1][1])) * 100.0
        if len(ordered) >= 2
        else 100.0
    )
    if predicted_class != "notumor":
        recommendation = (
            f"Suggested workflow status: {status}. Flag this image for qualified "
            "radiologist review alongside full multi-slice clinical imaging and "
            "patient history before drawing any conclusion."
        )
    elif margin_pp < 15.0:
        recommendation = (
            f"Suggested workflow status: {status}. Although the top score is No Tumor, "
            "the margin over the runner-up class is narrow; specialist review is recommended."
        )
    else:
        recommendation = (
            f"Suggested workflow status: {status}. Routine radiologist verification "
            "remains required; an AI 'No Tumor' score never rules out pathology."
        )

    return {
        "uploaded_image_info": (
            f"File: {filename} | Original dimensions: {original_dimensions} | "
            f"Model input: 224 × 224 × 3 RGB (float32 [0, 255]) | Checkpoint: {model_name}"
        ),
        "predicted_category": format_class_label(predicted_class),
        "predicted_class_key": predicted_class,
        "probability_scores": formatted_scores,
        "gradcam_reference": (
            f"Layer '{gradcam_layer}' (overlay opacity {float(overlay_alpha):.2f}). "
            "AI attention visualization only — NOT a tumour boundary, segmentation, "
            "or confirmed tumour location."
        ),
        "cautious_interpretation": cautious_text.replace("**", ""),
        "important_limitations": [
            "Image-level classification across four dataset classes only (no slice-level annotations or masks).",
            "Softmax scores are uncalibrated mathematical preferences, not clinical certainty.",
            "No patient IDs exist in the training dataset; patient-level generalization is not validated.",
            "No patient details, symptoms, or anatomical tumour locations are inferred or reported.",
        ],
        "review_status": status,
        "radiologist_recommendation": recommendation,
    }
