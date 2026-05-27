# Pneumonia Detection Model

Notebook-based pipeline for detecting pneumonia from chest X-ray images. It covers **Phase 1: pre-processing** and **Phase 2: feature extraction & classification**, with visual comparisons and evaluation metrics.

| File | Purpose |
| --- | --- |
| `chest-x-ray-phase-1-2.ipynb` | End-to-end notebook (pre-processing + feature extraction/classification). |
| `Chest X-ray Documentation.docx` / `.pdf` | Project documentation. |
| `ImageProcessing Research paper.docx` / `.pdf` | Research paper write-up. |
| `Pneumonia_Detection_Presentation.pptx` | Project presentation. |

**Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) by Paul Mooney. Download it and update `base_path` inside the notebook to point at the dataset root.

**Phase 1 (Pre-processing):** grayscale conversion, histogram equalization, Gaussian blur & median filtering, FFT-based ideal low‑pass filtering, and side‑by‑side visualizations.

**Phase 2 (Feature Extraction & Classification):** deep CNN feature extraction (VGG16, ResNet50, EfficientNetB0), traditional features (GLCM, LBP, SIFT/ORB), feature fusion + PCA, and ML classification with evaluation metrics.

## Run the notebook

1. Install dependencies:

   ```bash
   python3 -m pip install numpy pandas matplotlib opencv-python scikit-image scikit-learn tensorflow imbalanced-learn xgboost jupyter
   ```

2. Open the notebook and run all cells:

   ```bash
   jupyter notebook chest-x-ray-phase-1-2.ipynb
   ```
