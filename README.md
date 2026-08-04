# Pneumonia Detection from Chest X-Rays

A classical-meets-deep image processing pipeline for detecting pneumonia in chest
radiographs: frequency-domain preprocessing, handcrafted texture descriptors fused with
pretrained CNN embeddings, and a comparison of classifiers across two dimensionality-
reduction strategies.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-ff6f00.svg)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-f89939.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> ### ⚠️ Not a medical device
> This is a university image-processing project built for learning purposes. It is
> **not** validated for clinical use and must not be used to diagnose anyone. See
> [Limitations](#limitations) before drawing conclusions from the numbers below.

## Results

Six configurations — three classifiers × two feature representations — on the 624-image
held-out test split, ranked by AUC-ROC:

| Classifier | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC-ROC | Kappa |
|---|---|---|---|---|---|---|---|
| XGBoost [PCA] | 0.8446 | 0.9462 | 0.6752 | 0.8292 | 0.8838 | **0.9366** | 0.6520 |
| XGBoost [Selected] | 0.8478 | 0.9718 | 0.6410 | 0.8186 | 0.8886 | 0.9287 | 0.6536 |
| **SVM (RBF) [PCA]** | **0.8686** | 0.8744 | **0.8590** | **0.9118** | **0.8927** | 0.9280 | **0.7234** |
| Random Forest [Selected] | 0.7821 | 0.9821 | 0.4487 | 0.7480 | 0.8492 | 0.9262 | 0.4809 |
| SVM (RBF) [Selected] | 0.8494 | 0.9564 | 0.6709 | 0.8289 | 0.8881 | 0.8868 | 0.6613 |
| Random Forest [PCA] | 0.7468 | 0.9564 | 0.3974 | 0.7257 | 0.8252 | 0.8654 | 0.3958 |

**SVM (RBF) on PCA features is the model to prefer**, despite XGBoost's marginally
higher AUC. It is the only configuration that stays balanced — 85.9% specificity against
87.4% sensitivity — while every other model trades specificity away to inflate recall.
Its Cohen's Kappa (0.7234) is far ahead of the field, and Kappa is the metric that
actually punishes the "just predict pneumonia" shortcut on an imbalanced test set.

The Random Forest rows are a cautionary tale rather than a result: 39.7% specificity
means it flags most healthy patients as sick. That failure is diagnosed in
[Limitations](#limitations).

### CNN backbone comparison

Each frozen backbone's embeddings scored with a linear-SVM probe:

| Backbone | Embedding dim | Accuracy | F1 | AUC-ROC |
|---|---|---|---|---|
| VGG16 | 512 | 0.7756 | 0.8462 | 0.9191 |
| VGG19 | 512 | 0.7788 | 0.8480 | 0.9078 |
| ResNet50 | 2048 | 0.7788 | 0.8480 | **0.9323** |
| EfficientNetB0 | 1280 | **0.7901** | **0.8552** | 0.9312 |

ResNet50 edges ahead on AUC by 0.0011 — noise at this sample size. **EfficientNetB0 is
used for fusion**: it wins on accuracy and F1, and its 1280-dim embedding is 37% smaller
than ResNet50's, keeping the fused vector, PCA, and SMOTE cheaper. The notebook makes
this an explicit `FUSION_BACKBONE` setting; set it to `None` to defer to the AUC winner.

## Pipeline

### Phase 1 — Preprocessing

| Step | Operation | Purpose |
|---|---|---|
| 1 | Grayscale conversion | X-rays carry no diagnostic colour information |
| 2 | Histogram equalisation | Redistributes intensities so lung opacities become visible |
| 3 | Gaussian blur (5×5) | Spatial-domain smoothing baseline |
| 4 | Median filter (5×5) | Removes salt-and-pepper noise while preserving edges |
| 5 | FFT magnitude spectrum | Visualises the frequency content of each image |
| 6 | Ideal low-pass filter (r=30) | Frequency-domain noise suppression, applied to the pipeline |

The production preprocessing path is grayscale → histogram equalisation → ideal low-pass
filter → resize to 224×224 → replicate to 3 channels for the ImageNet backbones.

### Phase 2 — Feature extraction and classification

**Handcrafted features (347 dims)**

- **GLCM** (72) — contrast, dissimilarity, homogeneity, energy, correlation, ASM across
  3 distances × 4 angles
- **LBP** (18) — uniform local binary pattern histogram, radius 2
- **SIFT/ORB** (257) — keypoint count plus per-dimension mean and std of descriptors

**Deep features** — VGG16, VGG19, ResNet50, EfficientNetB0 as frozen extractors with
global average pooling.

**Fusion and reduction** — EfficientNetB0 (1280) ⊕ handcrafted (347) = **1,627 dims**,
standardised, SMOTE-balanced (1341/3875 → 3875/3875), then either:

- **PCA** retaining 95% variance → 572 components
- **RF importance selection** at mean-importance threshold → 208 features (12.8% retained)

**Classification** — SVM (RBF), Random Forest, XGBoost, each evaluated on both
representations with a calibrated decision threshold.

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
by Paul Timothy Mooney — 5,216 training and 624 test images.

```
chest_xray/
├── train/
│   ├── NORMAL/       # 1,341 images
│   └── PNEUMONIA/    # 3,875 images
└── test/
    ├── NORMAL/       # 234 images
    └── PNEUMONIA/    # 390 images
```

The ~2.9:1 class imbalance is why SMOTE, class weighting, and Kappa all appear above.

## Running it

### Kaggle (recommended)

1. Attach the **chest-xray-pneumonia** dataset and enable a **GPU** accelerator.
2. Run `pneumonia_detection.ipynb` top to bottom.

Expect the CNN feature-extraction step to dominate runtime: four backbones × 5,840
images. Set `max_per_class` in the configuration cell to a small integer (e.g. `200`)
for a fast smoke test.

### Local

```bash
pip install -r requirements.txt
jupyter notebook pneumonia_detection.ipynb
```

Then edit `BASE_PATH` in Step 2 to point at your dataset copy. It is the only path you
need to change — the notebook asserts the directory exists and fails immediately with a
clear message if not.

## Repository layout

| Path | Contents |
|---|---|
| `pneumonia_detection.ipynb` | The complete pipeline, Phase 1 and Phase 2 |
| `docs/Research Paper.pdf` / `.docx` | Written report |
| `docs/Chest X-ray Documentation.pdf` / `.docx` | Method documentation |
| `docs/Presentation.pptx` | Slide deck |
| `requirements.txt` | Python dependencies |

## Limitations

Read these before trusting the table above.

**1. The decision threshold is calibrated on in-sample training scores.** The evaluation
helper chooses its threshold by maximising balanced accuracy on `predict_proba(X_train)`
— data the model was just fit on. Those scores are optimistically separable, so the
threshold does not transfer to held-out data.

The Random Forest is the proof: **95.6% sensitivity, 39.7% specificity.** With
`min_samples_leaf=2` the forest separates the training set almost perfectly, putting the
"optimal" training threshold far from where held-out data needs it. The fix is
out-of-fold calibration via `cross_val_predict`, or a dedicated validation split. **The
committed results predate that fix and should be regenerated after it.**

**2. Imbalance is corrected three times over.** SMOTE equalises the classes, *and* the
classifiers set `class_weight='balanced'`, *and* XGBoost sets `scale_pos_weight` — which
computes to ≈1.0 post-SMOTE. This over-correction contributes to the skew toward
predicting pneumonia.

**3. The test set does double duty.** Backbone selection, the PCA-vs-selection
comparison, and the final metrics all read the same 624 images, so the headline numbers
are mildly optimistic. A three-way train/validation/test split is the honest structure.

**4. SMOTE runs in 1,627 dimensions**, where "nearest neighbour" is a weak notion, so
synthetic samples may be unrealistic. Applying SMOTE after PCA would be better founded.

**5. Only one dataset, one hospital.** The test split is small and drawn from a single
patient population. These metrics say nothing about generalisation to other equipment,
protocols, or demographics.

## License

[MIT](LICENSE)
