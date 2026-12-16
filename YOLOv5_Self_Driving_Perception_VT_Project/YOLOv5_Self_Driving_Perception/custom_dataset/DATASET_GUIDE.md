# Custom Dataset Preparation Guide (YOLOv5 Format)

To train YOLOv5 on domain-specific objects not covered by the default COCO dataset (such as **autorickshaws**, **construction cones**, or **Indian road signs**), follow these steps:

## 1. Collect Images
- Aim for **1,500+ diverse images per class** for production accuracy (or **100–300 images per class** for a fast college/VT proof-of-concept demo).
- Vary lighting (day, dusk, night), camera angles, occlusion, and weather conditions.

## 2. Annotate Using LabelImg or Roboflow
- **Roboflow (Recommended for speed):** Upload images -> draw bounding boxes -> Export as **YOLOv5 PyTorch** format.
- **LabelImg (Offline tool):** Install with `pip install labelImg`, set output format to **YOLO**, and draw boxes around each object.

## 3. YOLO Annotation Format
Each image (`img001.jpg`) must have a matching `.txt` file (`img001.txt`) with one object per line:

```text
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are normalized between `0.0` and `1.0` relative to image width and height. Example:

```text
2 0.512500 0.634000 0.245000 0.310000
0 0.220000 0.580000 0.180000 0.150000
```
*(where `0 = car`, `1 = bike`, `2 = autorickshaw` as defined in `config/custom.yaml`)*

## 4. Directory Layout
```text
custom_dataset/
├── images/
│   ├── train/   # ~80% of images
│   └── val/     # ~20% of images
└── labels/
    ├── train/   # matching .txt files
    └── val/     # matching .txt files
```

## 5. Validate Before Training
Run the built-in validator to verify there are no missing labels or out-of-range coordinates:
```bash
python src/dataset_validator.py --data config/custom.yaml
```
