# Medical & Report Terminology Glossary

## Terms Appearing in NEUROVISION AI Reports
- **Softmax Score (Probability Score):** Normalized numerical output of the neural network across four classes summing to 100%. Reflects relative model preference, not clinical certainty.
- **Predicted Category:** The single class among Glioma, Meningioma, No Tumor, or Pituitary receiving the highest softmax score for the uploaded image.
- **Grad-CAM (`top_conv`):** Gradient-weighted Class Activation Mapping calculated from the final convolutional layer (`top_conv`) of EfficientNetB0. Displays relative AI attention only.
- **Overlay Opacity (Alpha):** Transparency weight controlling how strongly the Grad-CAM color map blends over the grayscale/RGB MRI image.
- **Macro F1-Score:** Unweighted average of per-class F1 scores, giving equal importance to each of the four categories regardless of class count.
- **Weighted F1-Score:** Average of per-class F1 scores weighted by the number of samples (support) in each class.
- **Precision:** Among all images the model predicted as a given class, the fraction that truly belonged to that class in the evaluation split.
- **Recall (Sensitivity):** Among all images truly belonging to a given class in the evaluation split, the fraction the model correctly identified.
- **Confusion Matrix:** A table comparing true labels (rows) against predicted labels (columns) to show where the model agrees or confuses classes.
- **Review Status (`Pending Review`, `Flagged for Priority Review`, `Reviewed`):** Human-in-the-loop workflow status tracked locally so a qualified reviewer remains the final decision-maker.
- **Image-Level Classification:** Assigning a single category label to an entire 2D image without bounding boxes, pixel-level masks, or slice-by-slice clinical annotations.
- **Extra-Axial / Intra-Axial:** Radiological terms describing whether a structure lies outside the brain tissue itself (e.g., meninges, extra-axial) or within the brain parenchyma (intra-axial).
