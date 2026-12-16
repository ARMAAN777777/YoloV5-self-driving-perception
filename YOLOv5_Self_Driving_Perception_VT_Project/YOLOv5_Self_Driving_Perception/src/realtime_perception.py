"""
YOLOv5-Powered Self-Driving Perception Module
---------------------------------------------
Supports real-time object detection on:
  1. Static images
  2. Recorded driving videos (.mp4, .avi, etc.)
  3. Live webcam / dashcam feed (source = 0)

Features:
  - Uses YOLOv5s (or any custom trained best.pt weights) via PyTorch Hub
  - Live Self-Driving HUD: auto-scaled large & crisp FPS counter, detected
    object summary, and proximity-based Collision Warning alert
  - Full-screen auto-fit OpenCV preview window
  - Automatically saves annotated output to the outputs/ directory
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


# Road-relevant COCO classes for autonomous perception highlighting
ROAD_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "traffic light", "stop sign", "autorickshaw", "bike"
}

# Color palette (BGR format for OpenCV)
COLOR_SAFE = (60, 210, 90)       # Green
COLOR_CAUTION = (0, 195, 255)    # Amber/Yellow
COLOR_DANGER = (40, 40, 240)     # Red
COLOR_DEFAULT = (230, 170, 50)   # Cyan-Blue


def load_yolov5_model(weights: str, conf: float, device: str = ""):
    """Load either a pre-trained YOLOv5 variant or custom .pt weights."""
    selected_device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Loading model '{weights}' on device: {selected_device.upper()} ...")

    if weights.endswith(".pt") and os.path.isfile(weights):
        model = torch.hub.load("ultralytics/yolov5", "custom", path=weights, force_reload=False)
    else:
        variant = Path(weights).stem  # e.g., 'yolov5s'
        model = torch.hub.load("ultralytics/yolov5", variant, pretrained=True, force_reload=False)

    model.to(selected_device)
    model.conf = conf
    print(f"[INFO] Model ready! Confidence threshold = {conf}")
    return model


def assess_proximity(box_height: float, frame_height: int) -> str:
    """
    Estimate relative obstacle proximity using bounding-box height ratio.
    A larger vertical footprint indicates a closer object in the lane.
    """
    ratio = box_height / max(frame_height, 1)
    if ratio >= 0.42:
        return "DANGER"
    elif ratio >= 0.24:
        return "CAUTION"
    return "SAFE"


def draw_perception_hud(frame: np.ndarray, detections, fps: float, road_only: bool = False):
    """Draw bounding boxes, proximity alerts, and a large, resolution-scaled HUD."""
    h, w = frame.shape[:2]
    # Scale HUD and labels proportionally to video resolution so they stay large & crisp
    scale = max(w / 1000.0, 1.15)
    box_thick = max(2, int(2 * scale))
    label_font_scale = 0.65 * scale
    label_thick = max(2, int(2 * scale))

    class_counts = {}
    danger_alerts = 0

    for _, row in detections.iterrows():
        label = str(row["name"])
        if road_only and label.lower() not in ROAD_CLASSES:
            continue

        x1, y1, x2, y2 = int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"])
        conf = float(row["confidence"])
        box_h = y2 - y1

        status = assess_proximity(box_h, h) if label.lower() in ROAD_CLASSES else "INFO"
        if status == "DANGER":
            color = COLOR_DANGER
            danger_alerts += 1
        elif status == "CAUTION":
            color = COLOR_CAUTION
        elif status == "SAFE":
            color = COLOR_SAFE
        else:
            color = COLOR_DEFAULT

        class_counts[label] = class_counts.get(label, 0) + 1

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick)

        # Label pill
        tag = f"{label} {conf:.2f}"
        if status == "DANGER":
            tag += " [CLOSE!]"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, label_thick)
        pad = int(6 * scale)
        cv2.rectangle(frame, (x1, max(y1 - th - pad * 2, 0)), (x1 + tw + pad * 2, max(y1, th + pad * 2)), color, -1)
        cv2.putText(
            frame, tag, (x1 + pad, max(y1 - pad, th + pad)),
            cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, (255, 255, 255), label_thick, cv2.LINE_AA
        )

    # Top-left semi-transparent HUD panel (scaled large for clear visibility)
    margin = int(18 * scale)
    panel_w = int(430 * scale)
    title_scale = 0.92 * scale
    stats_scale = 0.78 * scale
    item_scale = 0.72 * scale
    title_thick = max(2, int(2.6 * scale))
    text_thick = max(2, int(2.0 * scale))
    line_step = int(34 * scale)

    num_items = min(len(class_counts), 5)
    panel_h = int(115 * scale) + num_items * line_step

    overlay = frame.copy()
    cv2.rectangle(overlay, (margin, margin), (margin + panel_w, margin + panel_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    # Subtle cyan border around HUD
    cv2.rectangle(frame, (margin, margin), (margin + panel_w, margin + panel_h), (0, 210, 255), max(2, int(2 * scale)))

    text_x = margin + int(18 * scale)
    cv2.putText(
        frame, "YOLOv5 PERCEPTION HUD", (text_x, margin + int(42 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX, title_scale, (0, 225, 255), title_thick, cv2.LINE_AA
    )
    cv2.putText(
        frame, f"FPS: {fps:.1f}  |  Objects: {sum(class_counts.values())}", (text_x, margin + int(82 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX, stats_scale, (245, 245, 245), text_thick, cv2.LINE_AA
    )

    y_offset = margin + int(122 * scale)
    for cls_name, cnt in list(class_counts.items())[:5]:
        cv2.putText(
            frame, f"- {cls_name}: {cnt}", (text_x + int(8 * scale), y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, item_scale, (190, 240, 200), text_thick, cv2.LINE_AA
        )
        y_offset += line_step

    # Collision warning banner if close object detected
    if danger_alerts > 0:
        banner_text = f"WARNING: {danger_alerts} CLOSE OBSTACLE(S) DETECTED"
        banner_scale = 0.85 * scale
        banner_thick = max(2, int(2.4 * scale))
        (bw, bh), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, banner_scale, banner_thick)
        bx1 = max((w - bw) // 2 - int(24 * scale), margin + panel_w + 10)
        bx2 = min(bx1 + bw + int(48 * scale), w - margin)
        by1 = margin
        by2 = margin + bh + int(28 * scale)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), COLOR_DANGER, -1)
        cv2.putText(
            frame, banner_text, (bx1 + int(20 * scale), by2 - int(12 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX, banner_scale, (255, 255, 255), banner_thick, cv2.LINE_AA
        )

    return frame


def run_image_detection(model, source: str, output_dir: Path, road_only: bool, show: bool):
    """Run perception inference on a single static image."""
    img = cv2.imread(source)
    if img is None:
        print(f"[ERROR] Could not read image: {source}")
        sys.exit(1)

    t0 = time.time()
    results = model(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dt = max(time.time() - t0, 1e-6)
    fps = 1.0 / dt

    df = results.pandas().xyxy[0]
    annotated = draw_perception_hud(img, df, fps, road_only=road_only)

    out_path = output_dir / f"detected_{Path(source).name}"
    cv2.imwrite(str(out_path), annotated)
    print(f"[SUCCESS] Saved annotated image to: {out_path} ({len(df)} objects detected in {dt*1000:.1f} ms)")

    if show:
        win_name = "YOLOv5 Self-Driving Perception"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(win_name, annotated)
        print("[INFO] Press any key in the image window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream_detection(model, source, output_dir: Path, road_only: bool, show: bool):
    """Run real-time perception on a webcam index or video file."""
    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)

    if not cap.isOpened():
        print(f"[ERROR] Unable to open video source: {source}")
        sys.exit(1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    out_name = "webcam_perception.mp4" if is_webcam else f"detected_{Path(source).stem}.mp4"
    out_path = output_dir / out_name
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))

    print(f"[INFO] Running real-time detection on '{source}'. Press 'q' to stop.")
    frame_count = 0
    total_time = 0.0

    win_name = "YOLOv5 Self-Driving Perception (Press Q to Quit)"
    if show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.time()
            results = model(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            dt = max(time.time() - t0, 1e-6)
            fps = 1.0 / dt

            frame_count += 1
            total_time += dt

            df = results.pandas().xyxy[0]
            annotated = draw_perception_hud(frame, df, fps, road_only=road_only)
            writer.write(annotated)

            if show:
                cv2.imshow(win_name, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    avg_fps = frame_count / max(total_time, 1e-6)
    print(f"[SUCCESS] Processed {frame_count} frames | Avg FPS: {avg_fps:.2f}")
    print(f"[SUCCESS] Output video saved to: {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv5 Self-Driving Real-Time Perception System")
    parser.add_argument("--source", type=str, default="0",
                        help="Path to image, video file, or webcam index (default: '0')")
    parser.add_argument("--weights", type=str, default="yolov5s.pt",
                        help="Model variant (yolov5s.pt/m/l/x) or custom trained best.pt path")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--output", type=str, default="outputs",
                        help="Directory to save annotated results")
    parser.add_argument("--road-only", action="store_true",
                        help="Filter detections to road-relevant classes only")
    parser.add_argument("--no-display", action="store_true",
                        help="Disable OpenCV preview window (useful on headless servers/Colab)")
    parser.add_argument("--device", type=str, default="",
                        help="Computation device: 'cpu' or 'cuda' (auto-detects by default)")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_yolov5_model(args.weights, args.conf, args.device)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if not args.source.isdigit() and Path(args.source).suffix.lower() in image_exts:
        run_image_detection(model, args.source, output_dir, args.road_only, not args.no_display)
    else:
        run_stream_detection(model, args.source, output_dir, args.road_only, not args.no_display)


if __name__ == "__main__":
    main()
