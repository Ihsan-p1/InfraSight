---
title: InfraSight
emoji: 🕳️
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# InfraSight - Pothole Volumetric Analysis System

**AI-Powered Road Maintenance Assistant** - Computer Vision system for automated pothole volume measurement using monocular depth estimation and instance segmentation.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-red.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4+-green.svg)](https://developer.nvidia.com/cuda-downloads)

## Project Overview

### Objectives

Build a comprehensive Computer Vision system capable of:
- Accurate pothole volume measurement using monocular depth estimation
- Road surface material type detection (asphalt/concrete/paving)
- Repair material recommendations with cost estimation
- GPS-based pothole location mapping for infrastructure planning


### Technical Strategy

#### Core Models
- **Custom Model**: YOLOv8-Seg (trained on pothole + reference object dataset)
- **Pretrained Model #1**: Depth Anything V2 Small (monocular depth estimation)
- **Pretrained Model #2** (Phase 7): MobileNetV3-Small (material classification)

#### Reference Object Approach
- **Primary**: Standard card (ATM/KTP/SIM - 8.5cm × 5.4cm) - Recommended
- **Secondary**: Rp500 coin (2.7cm diameter) - Backup option

## Features

### Core Features
- **Instance Segmentation**: Pothole and reference object detection using YOLOv8-Seg.
- **Monocular Depth Tomography**: Depth map generation with Depth Anything V2.
- **3D Visualization**: Downward-projection 3D mesh rendering with Plotly.
- **Volumetric Analysis**: Area (cm²), average depth (cm), and volume (cm³) estimation.
- **Web Interface**: Dashboard in Streamlit (Full English).

A card or coin must be visible in the photo. Every figure in cm is derived from it, so a
photo without one gets its detection and depth map but no measurements.

### Advanced Features
- **Surface Material Detection**: Automated classification (Asphalt, Concrete, Paving).
- **Maintenance Recommendations**: Material quantity (kg) and cost estimation (IDR).
- **Damage Map & GPS**: Extraction from EXIF metadata with interactive Folium maps.
- **Automated Reporting**: PDF maintenance report per photo, CSV export of the full history.

## Project Structure

```
InfraSight/
├── config/              # Configuration files (config.yaml)
├── data/                # Database and processed images
├── docs/                # PRD, use cases, known limitations
├── scripts/             # Core utilities and archived dev scripts
├── src/
│   ├── pipeline.py      # Photo in, measurements out. No Streamlit import.
│   ├── core/            # Volumetric logic, calibration, severity, repair advisor
│   ├── models/          # Model inference (YOLO, Depth Anything, Material)
│   ├── utils/           # Logger, GPS, weight resolution
│   └── visualization/   # 3D Mesh Engine (Plotly)
├── tests/               # Assert-based scripts, no framework
├── webapp/              # Streamlit dashboard, UI only
└── README.md            # Documentation
```

`src/pipeline.py` holds everything between a JPEG and a repair estimate. It takes its
models as arguments rather than building them, so the web app, a batch script, and the
tests all drive the same code. `webapp/app.py` renders and persists; it does no
measurement of its own.

## Technology Stack

- **Deep Learning**: PyTorch 2.6+, Ultralytics (YOLOv8), Transformers (HuggingFace)
- **Computer Vision**: OpenCV
- **3D Visualization**: Plotly (browser-compatible surface plots)
- **Web Interface**: Streamlit + Streamlit-Folium
- **Datasets**: RDD2022, Roboflow Pothole Segmentation
- **GPS & Mapping**: Geopy, Folium

## Installation and Setup

### System Requirements
- **Python**: 3.10 or 3.11 (Note: Python 3.14 not supported by PyTorch CUDA)
- **GPU**: NVIDIA GPU with CUDA support (recommended for training)
  - Minimum: 6GB VRAM (e.g., RTX 3050)
  - Estimated training time: 4-5 hours for 50 epochs on RTX 3050

### Installation Steps

```bash
# Step 1: Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Step 2: Install PyTorch with CUDA support
# First, check your CUDA version using: nvidia-smi
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # For CUDA 12.1

# Step 3: Install remaining dependencies
pip install -r requirements.txt

# Step 4: Verify GPU detection
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
```

## Usage Guide

### Phase 2: Dataset Preparation
```bash
# Download RDD2022 dataset
python -c "from src.dataset.downloader import DatasetDownloader; DatasetDownloader().download_rdd2022()"

# Collect 20-30 photos with CARD reference object
# Generate synthetic card data (500+ images)
# See src/dataset/preprocessor.py for details
```

### Phase 3: Model Training
```bash
# Train custom YOLOv8-Seg on local GPU
python models/training/train_yolo.py

# Expected output: 4-5 hours training time, mAP@50 > 0.60
```

### Phase 4-6: Core Development
```bash
# Integrate depth estimation, volumetric calculation, and 3D visualization
# Launch web application
cd webapp
streamlit run app.py
```

### Phase 7: Advanced Features (Optional)
```bash
# Train material classifier using MobileNetV3
# Implement GPS extraction and reverse geocoding
# Integrate repair recommendation engine
```

## Performance Metrics

- **YOLO mAP@50**: > 0.60 (instance segmentation)
- **Material Classification**: > 95% accuracy on the training split, not re-validated on field photos
- **Confidence Level**: High with card reference, Low with coin reference
- **Volume Accuracy**: target ±30%, **not yet measured**

The volume target is a design goal, not a result. The calibration constant in
`config/config.yaml` was never fitted against hand-measured potholes, so depth and volume
carry unknown error. Fitting it needs photos of objects whose volume is already known,
such as a measured container placed on the road beside a reference card.
`docs/PRD.md` records this as limitation L2.


## Technical Algorithms

### Volumetric Calculation (Surface vs Bottom Heuristic)
1. **Ground Plane Estimation**: Combine reference object depth with healthy asphalt measurements
2. **Pothole Bottom Detection**: Average the deepest 10% of pixels inside the mask
3. **Depth Difference**: Extract normalized relative depth
4. **Calibration**: Apply empirical constant (default: 30.0) for cm conversion
5. **Volume Calculation**: Multiply area (cm²) by depth (cm)

Depth Anything V2 emits inverse depth, so a smaller value sits farther from the camera
and the deepest pixels are the smallest ones. Measured on 12 Indonesian pothole photos,
11 agreed with this direction. Re-check it after any change to the depth model:

```bash
python scripts/probe_depth_convention.py --limit 12
```

### Synthetic Data Generation (Class Imbalance Mitigation)
- Automated pasting of card PNG onto RDD2022 base images
- Random scaling, positioning, and alpha blending
- Automatic generation of YOLO polygon annotations
- Improves class ratio from 1000:30 to 2:1

## Tests

No test framework. Each file is a script that prints its checks and exits non-zero on
failure.

```bash
python tests/test_pipeline.py                 # end to end with stub models, no GPU needed
python tests/test_volumetric_calibration.py   # area, depth axis, mesh direction, unit conversion
python tests/test_severity_repair.py          # severity levels and repair costs
```

`test_pipeline.py` drives the real pipeline with stub models, so it runs in under a
second and needs no weights. If it ever needs a real model, the pipeline has grown a
dependency it should not have.

## Deployment

The app ships as a CPU-only Docker image, 2.92 GB built. Measured locally: about 2 s per
photo, and a Python process holding 723 MB with the models loaded, peaking at 1210 MB on
a 4032 px photo.

```bash
docker build -t infrasight .
docker run --rm -p 7860:7860 -e INFRASIGHT_WEIGHTS_REPO=<username>/infrasight-weights infrasight
```

Model weights are not in this repository. They come from a Hugging Face model repo at
runtime, resolved by `src/utils/weights.py`, which prefers a local file when one exists.
`docs/DEPLOY.md` covers publishing the weights, creating the Space, and the limits of the
free tier.

## Documentation

`docs/PRD.md` holds the requirements, the twelve use cases, the data model, and the known
limitations of the current build. `docs/DEPLOY.md` covers deployment.

## Acknowledgments

- **YOLOv8**: [Ultralytics](https://github.com/ultralytics/ultralytics)
- **Depth Anything V2**: [HuggingFace](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)
- **RDD2022 Dataset**: [Road Damage Detection](https://github.com/sekilab/RoadDamageDetector)





