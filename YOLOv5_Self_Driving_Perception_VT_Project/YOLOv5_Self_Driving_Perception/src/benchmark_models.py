"""
YOLOv5 Model Variant Benchmark Utility
--------------------------------------
Benchmarks inference latency (ms/frame) and FPS across YOLOv5 variants
on your local machine (CPU or GPU) and prints a comparison summary table.
"""

import time
import numpy as np
import torch


def benchmark_variant(variant: str, runs: int = 10, img_size: int = 640):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.hub.load("ultralytics/yolov5", variant, pretrained=True, force_reload=False)
    model.to(device)
    model.eval()

    dummy_img = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)

    # Warmup
    _ = model(dummy_img)

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(dummy_img)
        times.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = sum(times) / len(times)
    fps = 1000.0 / avg_ms
    return avg_ms, fps, device


def main():
    variants = ["yolov5s", "yolov5m"]
    print(f"Benchmarking YOLOv5 variants on {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}...")
    print("-" * 58)
    print(f"{'Model':<12} | {'Avg Latency (ms)':<18} | {'Throughput (FPS)':<18}")
    print("-" * 58)
    for v in variants:
        avg_ms, fps, _ = benchmark_variant(v, runs=8)
        print(f"{v:<12} | {avg_ms:<18.2f} | {fps:<18.2f}")
    print("-" * 58)


if __name__ == "__main__":
    main()
