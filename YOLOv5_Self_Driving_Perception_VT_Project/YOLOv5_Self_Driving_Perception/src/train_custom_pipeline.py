"""
Automated YOLOv5 Custom Object Detection Pipeline
-------------------------------------------------
Automates the official Ultralytics YOLOv5 workflow:
  1. Clones the Ultralytics YOLOv5 repository (if not already present)
  2. Validates the custom dataset using dataset_validator.py
  3. Runs train.py with configurable hyperparameters
  4. Runs val.py to compute Precision, Recall, mAP@0.5, and mAP@0.5:0.95
  5. Runs detect.py on test images/videos using best.pt
"""

import argparse
import subprocess
import sys
from pathlib import Path

from dataset_validator import validate_dataset


def run_cmd(cmd: list, cwd: Path = None):
    print(f"\n[CMD] {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if result.returncode != 0:
        print(f"[ERROR] Command failed with exit code {result.returncode}")
        sys.exit(result.returncode)


def ensure_yolov5_repo(repo_dir: Path):
    if not repo_dir.exists():
        print("[INFO] Cloning official Ultralytics YOLOv5 repository...")
        run_cmd(["git", "clone", "https://github.com/ultralytics/yolov5.git", str(repo_dir)])
        run_cmd([sys.executable, "-m", "pip", "install", "-r", str(repo_dir / "requirements.txt")])
    else:
        print(f"[INFO] Found existing YOLOv5 repository at: {repo_dir}")


def main():
    parser = argparse.ArgumentParser(description="End-to-End YOLOv5 Custom Training Pipeline")
    parser.add_argument("--data", type=str, default="config/custom.yaml", help="Dataset YAML path")
    parser.add_argument("--weights", type=str, default="yolov5s.pt", help="Pre-trained weights")
    parser.add_argument("--img", type=int, default=640, help="Input image resolution")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--name", type=str, default="my_custom_model", help="Experiment run name")
    parser.add_argument("--test-source", type=str, default="", help="Optional test image/video path")
    parser.add_argument("--skip-validation-check", action="store_true", help="Skip pre-training dataset check")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    repo_dir = project_root / "yolov5"
    data_yaml = (project_root / args.data).resolve()

    if not args.skip_validation_check:
        if not validate_dataset(str(data_yaml)):
            print("[ABORT] Fix dataset issues above (or add images to custom_dataset/) before training.")
            sys.exit(1)

    ensure_yolov5_repo(repo_dir)

    # Step 1: Train
    run_cmd([
        sys.executable, "train.py",
        "--img", str(args.img),
        "--batch", str(args.batch),
        "--epochs", str(args.epochs),
        "--data", str(data_yaml),
        "--weights", args.weights,
        "--name", args.name
    ], cwd=repo_dir)

    best_weights = repo_dir / "runs" / "train" / args.name / "weights" / "best.pt"

    # Step 2: Validate
    if best_weights.exists():
        run_cmd([
            sys.executable, "val.py",
            "--data", str(data_yaml),
            "--weights", str(best_weights)
        ], cwd=repo_dir)

        # Step 3: Optional Test Detection
        if args.test_source:
            run_cmd([
                sys.executable, "detect.py",
                "--weights", str(best_weights),
                "--source", str(Path(args.test_source).resolve()),
                "--conf", "0.25"
            ], cwd=repo_dir)


if __name__ == "__main__":
    main()
