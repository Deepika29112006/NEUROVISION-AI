# NEUROVISION AI Model Scope, Benchmarks, and Limitations

## Dataset & Split Characteristics
- Source: Official Mars Shot X Hackathon Brain MRI `Training` directory (`5,712` raw `.jpg` images across four classes).
- Deduplication: Pixel-identical hashing identified `155` duplicate groups (`207` extra copies, predominantly `notumor`), leaving **`5,505` unique images**.
- Stratified split (`random_seed=42`): `3,853` train (69.99%), `826` validation (15.00%), `826` held-out test (15.00%).
- Color modes observed: Mixed `RGB`, grayscale `L`, `RGBA`, and palette `P`, standardized to `224 × 224` RGB before inference.

## Held-Out Baseline Benchmark Results (Frozen EfficientNetB0, Epoch 7)
These figures reflect image-level research evaluation on the held-out test split (`n = 826`, single evaluation pass):
- **Overall Test Accuracy:** `86.44%` (`714 / 826` correct)
- **Test Loss:** `0.37319`
- **Macro F1-Score:** `0.86119` | **Weighted F1-Score:** `0.86264`
- **Per-Class F1-Scores:** `notumor` `0.9667` (Recall `96.2%`), `pituitary` `0.8623` (Recall `99.5%`, Precision `76.1%`), `glioma` `0.8524` (Recall `77.3%`, Precision `95.0%`), `meningioma` `0.7634` (Recall `71.0%`, Precision `82.6%`).
- Notable baseline pattern: `meningioma` had the lowest recall (`71.0%`), with `45` of `200` images predicted as `pituitary`.

## Critical Limitations & Safety Boundaries
- **No Patient IDs:** The dataset does not contain patient identifiers. Although pixel-identical duplicates were separated across splits, same-patient near-duplicate slices cannot be guaranteed disjoint; therefore, **patient-level generalization is not claimed**.
- **No Slice-Level Annotations or Masks:** No bounding boxes, segmentation masks, or radiologist reports exist in the dataset. The system **cannot** perform exact tumour localization or real 3D tumour detection.
- **No Clinical Diagnosis:** Outputs are strictly preliminary educational/research review aids. The system is not an approved medical device and must never be used to diagnose, rule out disease, or guide treatment.
- **Potential Image Artifacts:** Mixed MRI planes, variable black crop borders, scanner contrast differences, and occasional corner text overlays may affect predictions and Grad-CAM attention.
- **Human-in-the-Loop Requirement:** A qualified radiologist must independently evaluate full clinical imaging and make all final interpretations.

## What This Assistant Cannot Answer
The offline Brain Knowledge Assistant does not provide personal medical advice, individualized diagnoses, treatment plans, medication dosing, prognosis predictions, or live clinical consultations. Questions outside its curated brain MRI reference documents are declined transparently.
