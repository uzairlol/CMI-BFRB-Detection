# CMI – Detecting Body-Focused Repetitive Behaviors from Wrist-Worn Sensor Data

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-CMI%20BFRB%20Detection-20BEFF?logo=kaggle)](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data)
[![Public Score](https://img.shields.io/badge/Public%20Score-0.77-brightgreen)]()
[![Framework](https://img.shields.io/badge/TensorFlow-2.18-orange?logo=tensorflow)]()

**Kaggle Competition Entry** — *CMI: Detect Behavior with Sensor Data*

---

## Overview

This repository contains my competition submission for the Kaggle challenge hosted by the **Child Mind Institute (CMI)**, which tasks participants with distinguishing **Body-Focused Repetitive Behaviors (BFRBs)** — such as hair pulling or skin picking — from everyday non-BFRB gestures using multimodal wrist-worn sensor data.

This problem is clinically meaningful: BFRBs are associated with a range of mental health conditions including OCD-spectrum disorders, anxiety, and Tourette syndrome. Accurate, wearable-based detection is a critical step towards real-time behavioral monitoring and intervention.

---

## Approach

### Sensor Modalities
The wrist device provides **three sensor streams**:
- **IMU** (Inertial Measurement Unit): Accelerometer (x, y, z), Gyroscope (x, y, z), Quaternion rotation (w, x, y, z)
- **Time-of-Flight (ToF)**: Proximity depth measurements across a sensor array
- **Thermopile**: Infrared thermal readings from the wrist environment

### Feature Engineering
Rather than feeding raw sensor readings directly, I derived physically meaningful features:

| Feature Group | Description |
|:---|:---|
| Acceleration magnitude & angle | Resultant force direction from raw accelerometer |
| Linear acceleration | Gravity removed via quaternion rotation frames |
| Angular velocity | Derived from successive quaternion derivatives (ω = Δq/Δt) |
| Angular jerk | Time derivative of angular velocity (rate of rotational change) |
| Angular snap | Second derivative of angular velocity (onset of jerk transitions) |
| Dominant frequency | FFT of acceleration magnitude to capture periodic motion |

### Model Architecture: Two-Branch BiLSTM-GRU with Attention

The model processes IMU and ToF/Thermal streams through **separate specialized branches** before fusion:

```
IMU Branch                    ToF/Thermal Branch
─────────────────────         ──────────────────────
ResidualSE-CNN (64, k=3)     Conv1D (64, k=3) + BN
ResidualSE-CNN (128, k=5)    Conv1D (128, k=3) + BN
         │                            │
         └──────────── Concatenate ───┘
                            │
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
       BiLSTM(128)    BiGRU(128)    GaussianNoise
              │             │         + Dense(16)
              └──────────── Concatenate ──┘
                            │
                       Attention Layer
                            │
                     Dense(256) → Dense(128)
                            │
                      Softmax (18 classes)
```

**Key design choices:**
- **Squeeze-and-Excitation (SE) blocks** in the CNN for adaptive channel recalibration
- **Parallel BiLSTM + BiGRU heads** to capture complementary temporal patterns
- **Soft attention** over the temporal axis to focus on discriminative motion windows
- **MixUp augmentation** (α=0.4) applied during training for regularization
- **StratifiedGroupKFold** cross-validation to prevent subject-level data leakage

---

## Results

| Split | Score |
|:---|:---:|
| Public Leaderboard | **0.77** |

---

## Repository Structure

```
├── notebook.ipynb       # Full training and inference pipeline
└── README.md
```

> **Note**: The competition dataset cannot be included in this repository. Download it from the [Kaggle competition page](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/data) and place it at `/kaggle/input/cmi-detect-behavior-with-sensor-data/`.

---

## Dependencies

```
tensorflow >= 2.18
numpy
pandas
polars
scikit-learn
scipy
```
