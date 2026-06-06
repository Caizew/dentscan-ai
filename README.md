# DentScan AI 🚗

**Car Dent Detection using a Custom CNN Architecture**  
BTEC Level 4 HNC in Digital Technologies — Unit 15: AI & Intelligent Systems

---

## Overview
A deep learning application that detects surface dents on car body panels using a custom Convolutional Neural Network built from scratch with TensorFlow/Keras.

## Model Performance
| Metric | Custom CNN | VGG16 Baseline |
|--------|-----------|----------------|
| Accuracy | 69.29% | 65.43% |
| Precision | 51.53% | 45.80% |
| Recall | 47.42% | 51.17% |
| F1-Score | 49.39% | 48.34% |

## Project Structure
```
├── app.py                          # Streamlit deployment app
├── cnn_defect_detection.ipynb      # Full training notebook
├── task1_prepare_dataset.py        # Dataset preparation script
├── best_custom_cnn.keras           # Trained model weights
├── outputs/                        # Plots, confusion matrices, saved model
├── requirements.txt                # Python dependencies
└── README.md
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
- **Source:** Roboflow (car dent detection dataset)
- **Format:** COCO JSON with images
- **Total images:** 4,484 (Dent: 3,070 | Healthy: 1,414)
- **Split:** 70% train / 15% val / 15% test

## Architecture
- 3 × Double Conv2D blocks (32 → 64 → 128 filters)
- BatchNormalization + ReLU + MaxPooling + Dropout
- GlobalAveragePooling2D
- Dense head with Sigmoid output
- ~190K trainable parameters

## Tech Stack
- TensorFlow / Keras
- Streamlit
- scikit-learn
- Python 3.12
