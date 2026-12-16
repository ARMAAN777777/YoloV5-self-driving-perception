# YOLOv5-Powered Self-Driving Cars: Enhancing Perception with Deep Learning

A complete, modular real-time object detection and custom training pipeline built with **YOLOv5 (Ultralytics)**, **PyTorch**, and **OpenCV**, designed for autonomous vehicle perception on both desktop GPUs and resource-constrained edge devices (Jetson Nano / Raspberry Pi).

---

## Project Overview

Autonomous vehicles rely on low-latency visual perception to detect pedestrians, vehicles, traffic lights, and region-specific obstacles (such as autorickshaws and two-wheelers). Unlike two-stage detectors (e.g., Faster R-CNN), **YOLO (You Only Look Once)** processes the entire frame in a single forward pass—predicting bounding boxes, confidence scores, and class probabilities simultaneously.

This project fulfills both problem statements in the AI & ML Vocational Training curriculum:
1. **Part 1 — Real-Time Object Detection (`YOLOv5s`)**: Static image testing, live webcam perception, and street-scene video analysis with a custom **Self-Driving HUD** (live FPS counter, object tally, and proximity-based collision warning).
2. **Part 2 — Custom Object Detection Pipeline**: End-to-end workflow for dataset structuring, YOLO annotation validation, `custom.yaml` configuration, model fine-tuning (`train.py`), metric validation (`val.py`), and custom inference (`detect.py`).

---

## YOLOv5 Model Variants Comparison

| Model Variant | Speed | Accuracy | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **YOLOv5s (Small)** | Fastest | Moderate | Edge devices (Raspberry Pi, Jetson Nano), real-time mobile/dashcam |
| **YOLOv5m (Medium)** | Balanced | Good | Drones, standard surveillance, general-purpose perception |
| **YOLOv5l (Large)** | Slower | High | Industrial inspection, high-accuracy traffic analytics |
| **YOLOv5x (X-Large)** | Slowest | Highest | Research benchmarks, cloud-based systems |

*This project uses **YOLOv5s** as the primary backbone to maximize real-time FPS while keeping compute requirements low.*

---

## Project Structure

```text
YOLOv5_Self_Driving_Perception/
├── README.md                              # Project documentation & viva guide
├── requirements.txt                       # Python dependencies
├── run_demo.bat                           # One-click Windows menu launcher
├── config/
│   └── custom.yaml                        # Custom class config (car, bike, autorickshaw)
├── src/
│   ├── realtime_perception.py             # Image, Video & Webcam detector + Self-Driving HUD
│   ├── train_custom_pipeline.py           # Automated train -> val -> detect wrapper
│   ├── dataset_validator.py               # Verifies YOLO dataset layout & label normalization
│   └── benchmark_models.py                # Local CPU/GPU latency & FPS benchmark
├── notebooks/
│   └── YOLOv5_Self_Driving_Colab.ipynb    # Ready-to-run Google Colab notebook (Free GPU)
├── custom_dataset/
│   ├── DATASET_GUIDE.md                   # LabelImg & Roboflow annotation instructions
│   ├── images/{train,val}/                # Training & validation images
│   └── labels/{train,val}/                # Matching YOLO .txt annotations
└── outputs/                               # Saved annotated images & videos
```

---

## Quick Start (Windows / Linux / macOS)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(On Windows, you can simply double-click `run_demo.bat` and select option `[1]`.)*

### 2. Part 1 — Real-Time Object Detection
**Static Image:**
```bash
python src/realtime_perception.py --source path/to/bus.jpg --weights yolov5s.pt --conf 0.25
```

**Live Webcam Feed:**
```bash
python src/realtime_perception.py --source 0 --weights yolov5s.pt --conf 0.25
```

**Real-World Driving Video (Road-Only Filter Enabled):**
```bash
python src/realtime_perception.py --source path/to/traffic.mp4 --weights yolov5s.pt --conf 0.25 --road-only
```

### 3. Part 2 — Custom Object Detection (Autorickshaw / Car / Bike)
1. Place your labeled dataset inside `custom_dataset/images/` and `custom_dataset/labels/` (see `custom_dataset/DATASET_GUIDE.md`).
2. Validate your annotations:
   ```bash
   python src/dataset_validator.py --data config/custom.yaml
   ```
3. Run the automated training, validation, and testing pipeline:
   ```bash
   python src/train_custom_pipeline.py --data config/custom.yaml --weights yolov5s.pt --epochs 50 --batch 16 --img 640
   ```
   *(If you do not have a local NVIDIA GPU, upload `notebooks/YOLOv5_Self_Driving_Colab.ipynb` to **Google Colab** and select a free **T4 GPU**.)*

4. Run the Self-Driving HUD with your custom trained weights:
   ```bash
   python src/realtime_perception.py --source path/to/test_video.mp4 --weights yolov5/runs/train/my_custom_model/weights/best.pt --conf 0.25
   ```

---

## Key Concepts for Viva / Presentation

- **Why YOLO over Faster R-CNN for Self-Driving?** Faster R-CNN uses a two-stage Region Proposal Network (accurate but slow). YOLO is a single-stage detector that predicts bounding boxes and class probabilities in one pass, achieving real-time FPS critical for braking and steering decisions.
- **What does `--conf 0.25` control?** It sets the minimum confidence threshold (25%). Lowering it increases recall (fewer missed objects) but may introduce false positives; raising it increases precision.
- **How is model accuracy evaluated?** Using **Precision**, **Recall**, and **mAP (mean Average Precision)** at IoU thresholds (`mAP@0.5` and `mAP@0.5:0.95`), where IoU (Intersection over Union) measures overlap between predicted and ground-truth boxes.
- **Why Custom Training?** Pre-trained COCO weights (80 classes) do not include region-specific vehicles like Indian **autorickshaws**, construction cones, or local traffic signage. Transfer learning from `yolov5s.pt` lets the model learn new classes quickly with far less data than training from scratch.
