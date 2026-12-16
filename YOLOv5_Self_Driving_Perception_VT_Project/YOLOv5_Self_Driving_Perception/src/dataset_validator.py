"""
YOLO Custom Dataset Validator
-----------------------------
Verifies that your custom dataset matches the exact YOLOv5 directory layout
and normalized label format (<class_id> <x_center> <y_center> <width> <height>)
before launching training.
"""

import argparse
from pathlib import Path
import yaml


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def validate_label_file(label_path: Path, nc: int):
    """Check each line of a YOLO .txt annotation file."""
    errors = []
    with open(label_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for idx, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path.name}:{idx} -> expected 5 values, found {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            errors.append(f"{label_path.name}:{idx} -> non-numeric value detected")
            continue

        if not (0 <= cls_id < nc):
            errors.append(f"{label_path.name}:{idx} -> class_id {cls_id} out of range [0, {nc - 1}]")
        if not all(0.0 <= c <= 1.0 for c in coords):
            errors.append(f"{label_path.name}:{idx} -> coordinates not normalized to [0, 1]: {coords}")
    return errors


def validate_dataset(yaml_path: str):
    yaml_file = Path(yaml_path).resolve()
    if not yaml_file.exists():
        print(f"[ERROR] YAML config not found: {yaml_file}")
        return False

    with open(yaml_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    nc = cfg.get("nc", 0)
    names = cfg.get("names", [])
    root = Path(cfg.get("path", yaml_file.parent))
    if not root.is_absolute():
        root = (yaml_file.parent / root).resolve()

    print("=" * 60)
    print("YOLOv5 Custom Dataset Integrity Report")
    print("=" * 60)
    print(f"Config File : {yaml_file}")
    print(f"Dataset Root: {root}")
    print(f"Classes ({nc}) : {names}")

    if len(names) != nc:
        print(f"[FAIL] Mismatch: nc={nc} but len(names)={len(names)}")
        return False

    overall_ok = True
    for split in ("train", "val"):
        img_dir = root / cfg[split]
        lbl_dir = Path(str(img_dir).replace("images", "labels"))

        if not img_dir.exists():
            print(f"[FAIL] Missing {split} images directory: {img_dir}")
            overall_ok = False
            continue

        images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
        missing_labels = 0
        format_errors = []

        for img in images:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                missing_labels += 1
            else:
                format_errors.extend(validate_label_file(lbl, nc))

        print(f"\n[{split.upper()} SPLIT]")
        print(f"  Images found       : {len(images)}")
        print(f"  Missing label files: {missing_labels}")
        print(f"  Annotation errors  : {len(format_errors)}")

        if len(images) == 0:
            print(f"  [WARN] No images found in {img_dir}. Add labeled images before training.")
            overall_ok = False
        if format_errors:
            overall_ok = False
            for err in format_errors[:10]:
                print(f"    - {err}")

    print("=" * 60)
    print("Status:", "READY FOR TRAINING" if overall_ok else "NEEDS ATTENTION")
    return overall_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate custom YOLOv5 dataset structure and labels.")
    parser.add_argument("--data", type=str, default="config/custom.yaml", help="Path to custom.yaml")
    args = parser.parse_args()
    validate_dataset(args.data)
