# Flower Image Classification — Transfer Learning with PyTorch

Classifying flower photos into 5 classes and comparing classic baselines against deep learning. **Best model: ImageNet-pretrained ResNet-50 (transfer learning), 85% test accuracy, macro F1 0.84, while training only 10K of its 23.5M parameters.**

---

## Repository Structure

```
.
├── data/
│   └── README.md                          # How to download the dataset (images not committed)
├── images/                                # Charts used in this README
├── notebooks/
│   └── flower_image_classification.ipynb  # Full pipeline: data → 4 models → evaluation → Grad-CAM
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup & How to Run

1. **Install dependencies**
   ```
   pip install -r requirements.txt
   ```

2. **Download the dataset** from [Kaggle – Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) and unzip it into `data/flowers/` (see `data/README.md`).

3. **Run the notebook**
   ```
   jupyter notebook notebooks/flower_image_classification.ipynb
   ```
   - The notebook was built in Google Colab. Replace the Google Drive / zip cells with the path to `data/flowers/`.
   - A GPU is recommended. On a Colab GPU each epoch takes about 20 seconds per model.

---

## Problem & Data

| Item | Detail |
|---|---|
| **Task** | Multi-class image classification (5 classes) |
| **Classes** | daisy, dandelion, rose, sunflower, tulip |
| **Data** | 4,317 RGB images of different sizes, resized to 224 × 224 |
| **Split** | Train / Validation / Test = 70 / 15 / 15 → 3,021 / 647 / 649 images |
| **Metric** | Accuracy and macro F1 on the test set |

![Sample images with labels](images/sample_images.png)

## Final Methodology Summary

| Stage | Approach |
|---|---|
| **Preprocessing** | Resize to 224 × 224, normalize with ImageNet mean/std |
| **Data augmentation (train only)** | Random horizontal flip, random rotation ±15°, color jitter (brightness, contrast, saturation 0.2) |
| **Baseline 1** | Logistic Regression on flattened pixels |
| **Baseline 2** | Feedforward Neural Network (FNN) |
| **Baseline 3** | Custom CNN trained from scratch (3 convolutional blocks) |
| **Transfer learning** | ResNet-50 pretrained on ImageNet: all layers frozen, only the new 5-class head trained |
| **Training** | Adam, cross-entropy loss, StepLR (×0.1 every 7 epochs), 15 epochs, batch size 32, seed 42 |
| **Model selection** | Highest validation accuracy, then confirmed once on the test set |
| **Explainability** | Grad-CAM on ResNet-50 to show which image regions drive each prediction |

## Results

**Test set (649 images)**

| Model | Trainable parameters | Best val accuracy | Test accuracy | Macro F1 |
|---|---|---|---|---|
| Logistic Regression | 752,645 | 0.422 | 0.40 | 0.39 |
| FNN | 309,403,909 | 0.498 | 0.51 | 0.51 |
| Custom CNN | 51,476,997 | 0.553 | 0.57 | 0.55 |
| **ResNet-50 (transfer)** | **10,245** | **0.858** | **0.85** | **0.84** |

![Training and validation curves for all models](images/curves_all_models.png)

![Confusion matrices on the test set](images/confusion_matrices.png)

## Key Findings

- **Transfer learning wins by a wide margin.** ResNet-50 reached 85% test accuracy against 57% for the custom CNN, while training about 5,000× fewer parameters (10K vs 51M). Features learned on ImageNet transfer well when the dataset has only a few thousand images.
- **More parameters did not mean better results.** The FNN has 309M trainable parameters but scored only 51%, because flattening the image throws away spatial structure that convolutions keep.
- **Rose vs tulip is the hardest pair.** Even for ResNet-50, the largest error is 19 roses predicted as tulips. The custom CNN mostly confused daisy with dandelion (69 cases).
- **Grad-CAM shows the model mostly attends to the flowers,** not the sky or background. The one miss in the sample below is an image labeled "rose" that looks more like a gerbera, which points to some label noise in the dataset rather than only model error.

![Grad-CAM on ResNet-50](images/gradcam_resnet50.png)

---

## Reproducibility

- **Fixed random seed** (`seed=42`) for Python, NumPy and PyTorch.
- **Augmentation only on training data;** validation and test images use resize + normalize only.
- **Test set used once,** after choosing the model on validation accuracy.
- The dataset is not committed to this repository.

## Team & Contribution

Group project (6 students), Thammasat University — May 2026.

**My contribution: data preprocessing and model selection**
- Built the preprocessing pipeline: resizing to 224 × 224, ImageNet normalization, train-only augmentation (flip, ±15° rotation, color jitter) and the 70/15/15 train/validation/test split.
- Compared the 4 models on validation accuracy and selected ResNet-50 (0.858 val accuracy), then confirmed the choice once on the test set (85% accuracy, macro F1 0.84).
