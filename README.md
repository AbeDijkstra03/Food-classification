# Food Recognition FGVC: Weighted Loss for Hard Example Robustness

This repository contains the code and results for a scientific study on enhancing the robustness of fine-grained visual classification (FGVC) models using weighted loss functions.

We compare a standard **ConvNeXt V2 Tiny** baseline with a model trained using additional difficulty weights to focus on challenging food samples.

---

## 📊 Scientific Study Findings

Our results demonstrate that while overall validation accuracy remains stable, focusing on difficult samples during training significantly bridges the performance gap on "Hard" and "Very Hard" images.

### Key Performance Metrics
| Image Difficulty | Baseline Accuracy | Weighted Model Accuracy | Improvement |
|------------------|-------------------|--------------------------|-------------|
| Easy             | 98.4%             | 99.2%                    | +0.8%       |
| Medium           | 93.5%             | 91.9%                    | -1.6%       |
| **Hard**         | **71.8%**         | **83.1%**                | **+11.3%**  |
| **Very Hard**    | **30.6%**         | **51.6%**                | **+21.0%**  |

---

## 🚀 Reproduction Guide

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run Analysis
To replicate the comparison and Grad-CAM results:
```bash
# Generate quantitative comparison data
python analysis/compare_models.py

# Generate visualizations (Grad-CAM heatmaps and plots)
python analysis/generate_visualizations.py
```

---

## 🧠 Project Architecture

- `src/` – core model and datamodule components.
- `configs/` – Hydra configuration system.
- `analysis/` – Tools for scientific evaluation and visualization.
  - `analysis/compare_models.py` — Evaluates models against difficulty scores.
  - `analysis/generate_visualizations.py` — Generates Grad-CAM heatmaps and performance charts.
- `poster_assets/` – High-resolution visualizations.
- `poster_data/` – Quantitative results for study verification.

---

## ✅ General Usage

### Training
```bash
python experiments/train.py
```

### MLflow Tracking
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 📦 Dataset Setup
Download the FGVC food recognition dataset and place it in `data/`:
```text
data/
  train_labels.csv
  train_set/train_set/train_set/  # Training images
```

---
*Developed for the FGVC Food Recognition Challenge.*
