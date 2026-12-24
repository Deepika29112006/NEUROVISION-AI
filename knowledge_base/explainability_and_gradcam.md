# Explainable AI, Softmax Scores, and Grad-CAM

## How EfficientNetB0 Classifies an MRI Image
NEUROVISION AI uses a frozen-backbone **EfficientNetB0** neural network pretrained on ImageNet with a custom 4-class classification head. Each uploaded image is safely converted to RGB, resized to 224 × 224 pixels, and passed as `float32` pixel values in `[0, 255]` into the network's internal `Rescaling` and `Normalization` layers.

## What Do Softmax Probability Scores Mean?
The final `Dense(4, activation="softmax")` layer outputs four non-negative numbers that sum to 100%. These scores reflect the model's relative mathematical preference across the four supported classes for that specific image. They are **uncalibrated model outputs**, NOT clinical certainty, NOT disease prevalence estimates, and NOT diagnostic likelihoods. When two classes have close scores (for example, a margin below 15 percentage points), extra caution is warranted during review.

## What Is Grad-CAM?
**Gradient-weighted Class Activation Mapping (Grad-CAM)** computes the gradient of the predicted class score with respect to the feature maps in the model's last convolutional layer (`top_conv`, spatial size 7 × 7). Positive contributions are averaged, normalized to `[0, 1]`, resized, and overlaid using a color map (red/warm regions indicate relatively higher activation contribution; blue/cool regions indicate lower relative contribution).

## Why Grad-CAM Is NOT Tumour Localization or Segmentation
- The 7 × 7 feature map is coarse and upsampled to the original MRI resolution.
- Grad-CAM explains *where the neural network looked mathematically* — not verified anatomical tumour boundaries.
- Models can sometimes focus on irrelevant context such as skull contours, background borders, image orientation, or corner text markers (as observed during Phase 5 validation on `Tr-meTr_0001.jpg` and `Tr-pi_0019.jpg`).
- Therefore, Grad-CAM must always be interpreted as an **AI attention visualization aid**, never as confirmed tumour localization or segmentation.

## About the 3D Brain Visualization
The interactive 3D brain shown on the NEUROVISION AI interface is a **stylized, conceptual educational graphic**. It is NOT reconstructed from the uploaded 2D MRI slice and does NOT show a patient's anatomy or real 3D tumour location.
