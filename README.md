<div align="center">

# 🛰️ Sentinel — Building Damage Assessment from Satellite Imagery

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Dataset](<https://img.shields.io/badge/Dataset-xBD%20(xView2)-4CAF50>)](https://xview2.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**An end-to-end deep learning pipeline for rapid building damage assessment using pre- and post-disaster satellite imagery, built with a Siamese CNN + U-Net architecture.**

<img src="assets/sample_output.png" alt="Sample Output" width="750"/>

_Pre-disaster image (a) → Post-disaster image (b) → Building segmentation mask (c) → Damage classification map (d)_

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Project Charter](#-project-charter)
- [Dataset](#-dataset)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Pipeline](#-pipeline)
- [Setup & Installation](#%EF%B8%8F-setup--installation)
- [Usage](#-usage)
  - [Data Preprocessing](#1-data-preprocessing)
  - [Training](#2-training)
  - [Inference](#3-inference)
  - [Evaluation & Visualization](#4-evaluation--visualization)
- [Results](#-results)
- [Custom Model](#-custom-model-trained-from-scratch)
- [Technical Details](#-technical-details)
- [References](#-references)
- [License](#-license)
- [Author](#-author)

---

## 🌍 Overview

Natural disasters affect **350 million people every year**. Rapid damage assessment is critical for allocating resources like shelter, medical aid, and food. This project leverages high-resolution satellite imagery to:

1. **Detect buildings** from satellite images using semantic segmentation
2. **Classify damage severity** of each detected building into 4 levels
3. **Generate damage maps** that can be used by humanitarian organizations for disaster response

The system processes pairs of pre- and post-disaster satellite images and produces pixel-level damage classification maps in near real-time.

### Key Features

- 🏗️ **End-to-end pipeline** — From raw satellite imagery to damage maps
- 🔄 **Siamese architecture** — Change detection via weight-shared encoders
- 🎯 **Multi-task learning** — Simultaneous building segmentation + damage classification
- 📊 **Comprehensive evaluation** — Pixel-level and building-level metrics
- 🖼️ **Rich visualizations** — Confusion matrices, prediction overlays, metric charts

---

## 📜 Project Charter

<div align="center">
<img src="assets/project_charter.jpg" alt="Project Charter" width="700"/>
</div>

| Attribute        | Details                                                        |
| ---------------- | -------------------------------------------------------------- |
| **Project Name** | Sentinel Damage Assessment                                     |
| **Author**       | Archit Khandelwal                                              |
| **Purpose**      | AI-powered damage assessment from satellite imagery for HADR   |
| **Target Users** | Humanitarian organizations, government agencies, policy makers |
| **Budget**       | Rs. 0 (fully open-source)                                      |
| **Timeline**     | Jan 2nd (Initiation) → Mar 30th (Deployment)                   |

---

## 📦 Dataset

This project uses the [**xBD dataset**](https://xview2.org/) from the xView2 Challenge — the largest publicly available dataset for building damage assessment from satellite imagery.

> **Reference:** Ritwik Gupta et al., _"xBD: A Dataset for Assessing Building Damage from Satellite Imagery"_ ([arXiv:1911.09296](https://arxiv.org/abs/1911.09296))

| Property               | Details                                                                  |
| ---------------------- | ------------------------------------------------------------------------ |
| **Source**             | High-resolution satellite imagery across multiple disaster types         |
| **Original tile size** | 1024 × 1024 pixels                                                       |
| **Patch size (used)**  | 256 × 256 pixels                                                         |
| **Patches per tile**   | 20 (16 non-overlapping + 4 overlapping)                                  |
| **Image pairs**        | Pre-disaster + Post-disaster for each location                           |
| **Label format**       | GeoJSON polygons → Pixel masks                                           |
| **Disasters covered**  | Hurricanes, volcanic eruptions, earthquakes, floods, wildfires, tsunamis |

### Damage Classes

<div align="center">
<img src="assets/damage_classes.png" alt="Damage Classes" width="500"/>
</div>

| Class ID | Label            | Description                                     |
| :------: | ---------------- | ----------------------------------------------- |
|    0     | **Background**   | No building present                             |
|    1     | **No Damage**    | Building intact, no visible damage              |
|    2     | **Minor Damage** | Slight structural damage, mostly cosmetic       |
|    3     | **Major Damage** | Significant structural damage, partial collapse |
|    4     | **Destroyed**    | Building completely collapsed or demolished     |

> **Note:** Class 5 (`Unclassified`) exists in the dataset but is excluded during training and evaluation.

### Data Splits

| Split          | Ratio | Purpose                                 |
| -------------- | ----- | --------------------------------------- |
| **Training**   | 80%   | Model training with augmentation        |
| **Validation** | 10%   | Hyperparameter tuning & model selection |
| **Test**       | 10%   | Final evaluation                        |

Splits are randomized at the **tile level** (1024×1024) before slicing, ensuring no data leakage between patches from the same tile.

---

## 🧠 Architecture

The core model is a **Siamese CNN + U-Net** — an end-to-end architecture that takes pre- and post-disaster satellite image pairs and outputs both building segmentation masks and damage classification maps.

<div align="center">
<img src="assets/architecture.png" alt="Network Architecture" width="850"/>
</div>

### Architecture Design

The network has **three arms** operating simultaneously:

```
┌──────────────────────────────────────────────────────────────────────┐
│                        SIAMESE U-NET ARCHITECTURE                   │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Pre-Disaster ──→ [Shared UNet Encoder] ──→ [UNet Decoder] ──→ Building Mask (Pre)
│                          │                                           │
│                          │ (feature differencing                     │
│                          │  at each encoder level)                   │
│                          ▼                                           │
│                    [Siamese Difference Decoder] ──→ Damage Map (5-class)
│                          ▲                                           │
│                          │                                           │
│  Post-Disaster ──→ [Shared UNet Encoder] ──→ [UNet Decoder] ──→ Building Mask (Post)
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

#### 1. Upper & Lower Arms — Shared U-Net (Building Segmentation)

Both pre- and post-disaster images pass through **the same U-Net encoder-decoder** (weight sharing = Siamese). Each arm outputs a **2-class building segmentation mask** (building vs. background).

| Layer             | Channels | Spatial Size |
| ----------------- | -------- | ------------ |
| Input             | 3 (RGB)  | 256 × 256    |
| Encoder Block 1   | 16       | 256 × 256    |
| Encoder Block 2   | 32       | 128 × 128    |
| Encoder Block 3   | 64       | 64 × 64      |
| Encoder Block 4   | 128      | 32 × 32      |
| Bottleneck        | 256      | 16 × 16      |
| Decoder Block 4   | 128      | 32 × 32      |
| Decoder Block 3   | 64       | 64 × 64      |
| Decoder Block 2   | 32       | 128 × 128    |
| Decoder Block 1   | 16       | 256 × 256    |
| Output (1×1 conv) | 2        | 256 × 256    |

Each encoder/decoder block: `Conv2d(3×3) → BatchNorm2d → ReLU → Conv2d(3×3) → BatchNorm2d → ReLU`

#### 2. Middle Arm — Siamese Difference Decoder (Damage Classification)

This is the **key innovation**. It captures _what changed_ between pre- and post-disaster:

1. **Feature differencing** at every encoder level: `features_post[i] − features_pre[i]`
2. **Bottleneck differencing**: `bottleneck_post − bottleneck_pre`
3. These differences are progressively upsampled through a separate decoder
4. At each level, the encoder-level difference is concatenated with the upsampled features
5. Final 1×1 conv produces a **5-class damage map**

#### 3. Post-Processing: Building Mask Gating

Damage predictions are **element-wise multiplied** by the building segmentation mask:

```python
for c in range(scores[2].shape[1]):
    scores[2][:, c, :, :] = torch.mul(scores[2][:, c, :, :], preds_seg_pre)
```

This ensures damage is **only predicted where buildings are detected**, eliminating false positives on background pixels.

---

## 📁 Project Structure

```
Sentinel-Damage-Assessment/
│
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
├── assets/                            # Images for README documentation
│
├── final_modal/                       # Pre-trained model & inference pipeline
│   └── building-damage-assessment-cnn-siamese/
│       ├── models/
│       │   ├── end_to_end_Siam_UNet.py    # ★ Core model architecture
│       │   └── model_best.pth.tar         # Pre-trained weights (~29MB)
│       ├── train/
│       │   ├── train.py                   # Training script
│       │   └── utils/                     # Dataset loaders, training utilities
│       ├── inference/
│       │   ├── inference.py               # Inference script
│       │   └── utils/                     # Inference dataset loader
│       ├── eval/
│       │   ├── eval_building_level.py     # Building-level evaluation
│       │   └── eval_building_level.ipynb  # Evaluation notebook
│       ├── data/
│       │   ├── create_label_masks.py      # GeoJSON → pixel masks
│       │   ├── make_smaller_tiles.py      # 1024→256 patch slicing
│       │   ├── make_data_shards.py        # NPY shard creation
│       │   └── raster_label_visualizer.py # Label visualization
│       ├── constants/
│       │   ├── class_lists/               # Label maps & color codes
│       │   └── splits/                    # Train/val/test split JSONs
│       ├── my_outputs/                    # Inference evaluation results (CSVs)
│       ├── my_visualizations/             # Generated plots & confusion matrices
│       ├── visualize_results.py           # Prediction visualization script
│       ├── plot_confusion_matrix.py       # Confusion matrix generation
│       └── make_inference_json.py         # Filter valid inference paths
│
├── model/                             # Custom model trained from scratch
│   ├── EDA.ipynb                      # Exploratory Data Analysis
│   ├── final.ipynb                    # Training notebook (20 epochs)
│   ├── confusion_matrix.png           # Validation confusion matrix
│   ├── training_curve_20epochs.png    # Loss curves
│   └── predictions_visual.png         # Prediction vs ground truth
│
├── src/                               # Documentation & presentation assets
│   ├── Project Charter.jpg            # Project charter
│   └── comp.png                       # Sample comparison visualization
│
└── scripts/                           # Consolidated Python scripts
    └── all_scripts.py                 # All custom scripts in one file
```

---

## 🔄 Pipeline

The complete end-to-end pipeline from raw data to damage maps:

```
                            ┌─────────────────────────────────────┐
                            │       COMPLETE ML PIPELINE          │
                            └─────────────────────────────────────┘

  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
  │  PHASE 1     │    │  PHASE 2     │    │  PHASE 3     │    │  PHASE 4     │
  │  Data Prep   │───→│  Training    │───→│  Inference   │───→│  Evaluation  │
  └──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
        │                    │                    │                    │
        ▼                    ▼                    ▼                    ▼
  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
  │• Download xBD│    │• Phase A:    │    │• Load model  │    │• Confusion   │
  │• Generate    │    │  Building    │    │• Feed image  │    │  matrices    │
  │  masks from  │    │  detection   │    │  pairs       │    │• Per-class   │
  │  GeoJSON     │    │  (UNet)      │    │• Generate    │    │  P/R/F1      │
  │• Slice 1024→ │    │• Phase B:    │    │  damage maps │    │• Building-   │
  │  256 patches │    │  Damage      │    │• Save PNGs   │    │  level eval  │
  │• Create NPY  │    │  classif.    │    │              │    │• Bar charts  │
  │  shards      │    │  (Siamese)   │    │              │    │              │
  │• Compute μ/σ │    │              │    │              │    │              │
  └──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

### Phase 1: Data Preprocessing

```bash
# 1. Generate pixel masks from GeoJSON polygon annotations
python data/create_label_masks.py /path/to/xBD/raw/train -b 2

# 2. Slice 1024x1024 tiles into 256x256 patches (20 patches per tile)
python data/make_smaller_tiles.py

# 3. Convert image patches to NPY shards for fast loading
python data/make_data_shards.py

# 4. Compute per-tile mean and standard deviation for normalization
# (see data/compute_mean_stddev.ipynb)
```

### Phase 2: Two-Phase Training Strategy

The model is trained **sequentially in two phases** — this is critical for good performance:

#### Phase A — Building Detection

| Config         | Value                                             |
| -------------- | ------------------------------------------------- |
| `weights_loss` | `[0.5, 0.5, 0]` — only UNet segmentation losses   |
| `mode`         | `'bld'`                                           |
| All parameters | **Trainable**                                     |
| Objective      | Learn to segment buildings from satellite imagery |

#### Phase B — Damage Classification

| Config             | Value                                                   |
| ------------------ | ------------------------------------------------------- |
| `weights_loss`     | `[0, 0, 1]` — only damage classification loss           |
| `mode`             | `'dmg'`                                                 |
| UNet parameters    | **Frozen**                                              |
| Siamese classifier | **Re-initialized** (Xavier uniform) & trained           |
| Objective          | Learn damage severity from pre/post feature differences |

### Phase 3: Inference

Load a trained checkpoint and run on new pre/post image pairs to generate damage maps.

### Phase 4: Evaluation

Compute pixel-level and building-level metrics, generate confusion matrices and visualization plots.

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended, 8GB+ VRAM)
- [Anaconda](https://www.anaconda.com/) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html)

### Option 1: Conda (Recommended)

```bash
# Clone the repository
git clone https://github.com/ARCHIT3024/Sentinel-Damage-Assessment.git
cd Sentinel-Damage-Assessment

# Create conda environment
conda create -n sentinel python=3.8 -y
conda activate sentinel

# Install PyTorch (adjust CUDA version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install remaining dependencies
pip install -r requirements.txt
```

### Option 2: Docker

```bash
# Build the Docker image
docker build . -t sentinel-damage-assessment:latest

# Run inference with GPU support
docker run --gpus all --rm -v /path/to/data:/mnt sentinel-damage-assessment:latest \
    "--output_dir" "/mnt/outputs" \
    "--data_img_dir" "/mnt/dataset" \
    "--data_inference_dict" "/mnt/constants/splits/all_disaster_splits_sliced_img_augmented_20.json" \
    "--data_mean_stddev" "/mnt/constants/splits/all_disaster_mean_stddev_tiles_0_1.json" \
    "--label_map_json" "/mnt/constants/class_lists/xBD_label_map.json" \
    "--model" "/mnt/models/model_best.pth.tar"
```

### Dataset Setup

1. Register and download the xBD dataset from [xview2.org](https://xview2.org/)
2. Place the raw data in `final_modal/xBD/raw/`
3. Run the preprocessing pipeline (see [Usage](#-usage))

---

## 🚀 Usage

### 1. Data Preprocessing

```bash
cd final_modal/building-damage-assessment-cnn-siamese

# Generate masks from polygon annotations (border width = 2)
python data/create_label_masks.py ../xBD/raw/train -b 2

# Slice 1024x1024 tiles into 256x256 patches
python data/make_smaller_tiles.py

# Create NPY shards for fast data loading
python data/make_data_shards.py
```

### 2. Training

Edit the `config` dictionary in `train/train.py` to set paths and hyperparameters:

```python
config = {
    'labels_dmg': [0, 1, 2, 3, 4],
    'labels_bld': [0, 1],
    'weights_seg': [1, 15],                    # Class weights for segmentation
    'weights_damage': [1, 35, 70, 150, 120],   # Class weights for damage
    'weights_loss': [0.5, 0.5, 0],             # Phase A: building detection
    'mode': 'bld',                              # Phase A mode
    'init_learning_rate': 0.01,
    'epochs': 1500,
    'batch_size': 32,
    # ... (update paths to your data)
}
```

```bash
# Phase A: Train building detection
python train/train.py

# Phase B: Update config → weights_loss=[0,0,1], mode='dmg',
#          set starting_checkpoint_path to best Phase A checkpoint
python train/train.py
```

Monitor training with TensorBoard:

```bash
tensorboard --logdir ./outputs/experiment_name/logs/ --port 8009
```

### 3. Inference

```bash
python inference/inference.py \
    --output_dir outputs/ \
    --data_img_dir /path/to/xBD_sliced/ \
    --data_inference_dict constants/splits/all_disaster_splits_sliced_img_augmented_20.json \
    --data_mean_stddev constants/splits/all_disaster_mean_stddev_tiles_0_1.json \
    --label_map_json constants/class_lists/xBD_label_map.json \
    --model models/model_best.pth.tar
```

### 4. Evaluation & Visualization

```bash
# Generate side-by-side visualizations (pre / post / damage map)
python visualize_results.py

# Generate confusion matrix heatmaps and per-class metric bar charts
python plot_confusion_matrix.py
```

---

## 📊 Results

### Pre-trained Model — Per-Class Metrics (Pixel Level)

<div align="center">
<img src="assets/metrics_bar_chart.png" alt="Per-Class Metrics" width="700"/>
</div>

| Class            | Precision | Recall | F1 Score |
| :--------------- | :-------: | :----: | :------: |
| **No Damage**    |   0.91    |  0.85  | **0.88** |
| **Minor Damage** |   0.20    |  0.05  |   0.08   |
| **Major Damage** |   0.49    |  0.61  | **0.54** |
| **Destroyed**    |   0.88    |  0.76  | **0.82** |

> **Note:** Minor Damage is the hardest class due to subtle visual differences at 256×256 resolution. This is a known challenge across the xBD benchmark — the model excels at detecting extreme damage states.

### Confusion Matrices

<details>
<summary><b>📋 Building Detection Confusion Matrix</b></summary>
<div align="center">
<img src="assets/confusion_matrix_building.png" alt="Building Detection CM" width="700"/>
</div>
</details>

<details>
<summary><b>📋 Damage Classification Confusion Matrix (Pixel Level)</b></summary>
<div align="center">
<img src="assets/confusion_matrix_pretrained.png" alt="Damage Classification CM" width="700"/>
</div>
</details>

### Sample Predictions

<div align="center">
<img src="assets/predictions_visual.png" alt="Prediction Samples" width="700"/>
</div>

_Post-disaster image → Ground truth mask → Model predicted mask. Colors: 🟢 No Damage, 🟡 Minor, 🟠 Major, 🔴 Destroyed_

---

## 🧪 Custom Model (Trained from Scratch)

In addition to the pre-trained Microsoft NLRC model, a custom model was trained from scratch for 20 epochs to validate the architecture independently.

### Training Curve

<div align="center">
<img src="assets/training_curve.png" alt="Training Curve" width="700"/>
</div>

| Metric                 | Value                                 |
| ---------------------- | ------------------------------------- |
| **Epochs**             | 20                                    |
| **Best epoch**         | 18 (lowest validation loss)           |
| **Initial train loss** | ~1.15                                 |
| **Final train loss**   | ~0.45                                 |
| **Final val loss**     | ~0.47                                 |
| **Overfitting**        | None — train/val losses track closely |

### Custom Model Confusion Matrix

<details>
<summary><b>📋 Validation Set (5-class)</b></summary>
<div align="center">
<img src="assets/confusion_matrix_custom.png" alt="Custom Model CM" width="600"/>
</div>
</details>

Detailed EDA and training code is available in:

- [`model/EDA.ipynb`](model/EDA.ipynb) — Exploratory Data Analysis
- [`model/final.ipynb`](model/final.ipynb) — Full training notebook

---

## 🔧 Technical Details

### Hyperparameters

| Parameter                      | Value                                     |
| ------------------------------ | ----------------------------------------- |
| **Optimizer**                  | Adam                                      |
| **Learning rate (building)**   | 0.01                                      |
| **Learning rate (damage)**     | 0.0005                                    |
| **LR scheduler**               | ReduceLROnPlateau                         |
| **Batch size**                 | 32                                        |
| **Segmentation class weights** | `[1, 15]`                                 |
| **Damage class weights**       | `[1, 35, 70, 150, 120]`                   |
| **Loss function**              | Weighted CrossEntropyLoss                 |
| **Data augmentation**          | Random horizontal & vertical flips        |
| **Normalization**              | Per-tile mean/stddev                      |
| **Best model criterion**       | Harmonic mean of F1 across damage classes |

### Loss Function

The total loss is a weighted combination of three components:

```
L_total = w₁ × CE(seg_pre, y_bld) + w₂ × CE(seg_post, y_bld) + w₃ × CE(dmg, y_cls)
```

| Phase                 | w₁  | w₂  | w₃  |
| --------------------- | --- | --- | --- |
| Building detection    | 0.5 | 0.5 | 0.0 |
| Damage classification | 0.0 | 0.0 | 1.0 |

### Model Specifications

| Spec                    | Value                 |
| ----------------------- | --------------------- |
| **Architecture**        | Siamese U-Net         |
| **Input size**          | 2 × (3 × 256 × 256)   |
| **Initial features**    | 16                    |
| **Encoder depth**       | 4 levels + bottleneck |
| **Bottleneck channels** | 256                   |
| **Segmentation output** | 2-class (per arm)     |
| **Damage output**       | 5-class               |
| **Total parameters**    | ~7.3M                 |
| **Checkpoint size**     | ~29 MB                |

### Technology Stack

| Component           | Technology             |
| ------------------- | ---------------------- |
| Deep Learning       | PyTorch                |
| Data Processing     | NumPy, PIL, OpenCV     |
| Visualization       | Matplotlib, Seaborn    |
| Experiment Tracking | TensorBoard            |
| Evaluation          | Pandas, custom metrics |
| Environment         | Conda                  |
| Containerization    | Docker (nvidia-docker) |

---

## 📚 References

1. Gupta, R. et al. (2019). _"xBD: A Dataset for Assessing Building Damage from Satellite Imagery"_. [arXiv:1911.09296](https://arxiv.org/abs/1911.09296)

2. Hao, H. et al. (2020). _"An Attention-Based System for Damage Assessment Using Satellite Imagery"_. [arXiv:2004.06643](https://arxiv.org/pdf/2004.06643v1.pdf)

3. Microsoft AI for Humanitarian Action — [Netherlands Red Cross 510 Initiative](https://www.510.global/)

4. xView2 Challenge — [xview2.org](https://xview2.org/)

5. Ronneberger, O., Fischer, P., Brox, T. (2015). _"U-Net: Convolutional Networks for Biomedical Image Segmentation"_. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

The pre-trained model and base architecture are from the [Microsoft NLRC Building Damage Assessment](https://github.com/microsoft/building-damage-assessment-cnn-siamese) repository, also licensed under MIT.

---

## 👤 Author

**Archit Khandelwal**

- Project: Sentinel Damage Assessment (HADR)

---

<div align="center">
<i>Built for humanitarian impact — enabling faster, data-driven disaster response.</i>
</div>
