# AI-Based Depression and Mental Health Monitoring Using EEG

An AI-based system for early, non-invasive detection and continuous monitoring of depression using EEG (Electroencephalography) signals, deployed as a real-time mobile application.

> Course Project — Embedded Intelligent System (24ECAC306), 6th Semester, B.E. Computer Science & Engineering (AI), KLE Technological University's Dr. M. S. Sheshgiri College of Engineering and Technology, Belagavi.
> Guide: Dr. Rajashri Khanai

## Overview

Depression affects over 280 million people worldwide, yet diagnosis still largely depends on subjective self-reporting and clinical interviews. This project explores EEG signals — a low-cost, non-invasive way to capture real-time brainwave activity — as an objective, data-driven alternative for detecting depressive states.

The pipeline extracts EEG-derived features (alpha, beta, and gamma band activity, plus Lempel-Ziv Complexity) and feeds them into a deep learning model to classify a subject as depressed or non-depressed. The trained model was optimized for mobile deployment and integrated into an Android app for real-time, offline mental health screening.

## Key Features

- **Signal processing pipeline**: raw EEG `.edf` files converted to structured CSVs, transformed into spectrograms, normalized, and augmented (Gaussian noise, time-shifting, random cropping) to reduce overfitting.
- **Feature extraction**: alpha (8–13 Hz), beta (13–30 Hz), gamma (>30 Hz) band power, and Lempel-Ziv Complexity (LZC) as a nonlinear measure of signal irregularity.
- **Deep learning model**: MobileNetV2-based CNN architecture, chosen for its lightweight, mobile-friendly design (~2.2M trainable parameters).
- **Model optimization**: post-training quantization (32-bit → 8-bit) to shrink model size and inference time for on-device deployment.
- **Mobile deployment**: TensorFlow Lite model integrated into an Android Studio app, supporting fully offline, real-time inference.

## Results

| Metric | Baseline Model | Optimized (Quantized) Model |
|---|---|---|
| Accuracy | 92.4% | Marginally lower, with much faster inference |
| Precision | 91.8% | — |
| Recall | 90.6% | — |
| F1-Score | 91.2% | — |
| Model Size | 12.3 MB | 3.1 MB |
| Inference Time | 130 ms/sample | 48 ms/sample |

The optimized model achieves near real-time, on-device inference on Android hardware, with only a minor accuracy trade-off versus the baseline.

## Tech Stack

- **Modeling**: Python, TensorFlow/Keras (MobileNetV2 architecture)
- **Signal processing**: EEG `.edf` parsing, spectrogram generation, feature extraction (LZC, band power)
- **Deployment**: TensorFlow Lite (TFLite), Android Studio
- **Dataset**: Kaggle EEG dataset — 1,500 samples across depressed / non-depressed classes

## Repository Structure

```
.
├── docs/
│   ├── EIS_Report.pdf            # Full project report
│   └── EIS_paper.pdf             # Conference-style paper
├── data/
│   └── README.md                 # Dataset description & expected folder layout
├── preprocessing/
│   ├── edf_to_csv.py              # Converts raw .edf EEG recordings to CSV
│   ├── feature_extraction.py      # Extracts alpha/beta/gamma band power + LZC
│   └── spectrogram.py             # Generates spectrogram images for the CNN
├── model/
│   ├── model_architecture.py      # MobileNetV2-based classifier definition
│   ├── train.py                   # Training script
│   └── quantize.py                # Post-training quantization -> TFLite export
├── mobile_app/
│   ├── README.md                  # Android + TFLite integration guide
│   └── EEGClassifier.kt           # TFLite inference wrapper for the Android app
├── results/
│   └── metrics.md                 # Reported accuracy/precision/recall + optimization results
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt

# 1. Convert raw EEG .edf files to CSV
python preprocessing/edf_to_csv.py --input_dir data/raw --output_dir data/csv

# 2. Generate spectrogram images
python preprocessing/spectrogram.py --input_dir data/csv --output_dir data/spectrograms

# 3. (Optional) Extract numeric band-power / LZC features
python preprocessing/feature_extraction.py --input_dir data/csv --output_csv data/features.csv

# 4. Train the model
python model/train.py --data_dir data/spectrograms --output_model model/eeg_depression_model.h5

# 5. Quantize for mobile deployment
python model/quantize.py --model_path model/eeg_depression_model.h5 --output_path mobile_app/eeg_depression_model.tflite
```

> Note: Raw EEG data is not included in this repository. Download the dataset (see `data/README.md`) and place it under `data/raw/` before running the pipeline.

## Methodology

1. **Input**: Raw EEG samples from a public Kaggle dataset (or self-recorded sessions).
2. **Preprocessing**: Signal segmentation, normalization to [0,1], and data augmentation.
3. **Model**: CNN (MobileNetV2) trained on spectrogram representations of EEG signals to classify mental state.
4. **Optimization**: Quantization-aware training and fine-tuning for mobile deployment.
5. **Output**: Real-time "Depressed" / "Non-Depressed" classification, displayed in the Android app.

## Limitations & Future Work

- Dataset size is relatively small and may not capture full population-level variability.
- EEG signals are sensitive to noise and recording artifacts.
- Single-modality (EEG-only) approach limits diagnostic depth.
- Planned improvements: larger and more diverse datasets, multimodal data fusion (ECG, GSR, eye-tracking), explainable AI (XAI) for clinical interpretability, and wearable/edge deployment for continuous remote monitoring.

## Authors

- Maithili Joshi
- Jagannath Magadum
- Shriya Bhasme
- Tejas Ghatge

Guidance: Dr. Rajashri Khanai · Course Coordinator: Dr. Preema Akkanavar
Department of Computer Science and Engineering (Artificial Intelligence), KLE Technological University's Dr. M. S. Sheshgiri College of Engineering and Technology, Belagavi.
