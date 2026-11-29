
import time
import torch
import cv2
from pathlib import Path
from ultralytics import YOLO

torch.set_num_threads(8)
cv2.setNumThreads(1)

BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "assets" / "apple_test.jpg"

MODELS = {
    "PyTorch": BASE_DIR / "models" / "best.pt",
    "ONNX": BASE_DIR / "models" / "best.onnx",
}

summary = {}

print("===== FOODVISION BENCHMARK =====")
print("Device: CPU")
print("Image Size: 512")

for name, path in MODELS.items():

    print(f"\n===== {name} =====")

    model = YOLO(str(path), task="detect")

    settings = {
        "source": str(IMAGE_PATH),
        "imgsz": 512,
        "device": "cpu",
        "conf": 0.25,
        "iou": 0.50,
        "verbose": False,
    }

    # Warmup
    for _ in range(3):
        model.predict(**settings)

    times = []

    for i in range(10):

        start = time.perf_counter()

        results = model.predict(**settings)

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        print(f"Run {i+1}: {elapsed:.2f} ms")

    average = sum(times) / len(times)
    summary[name] = average

    print(f"Average: {average:.2f} ms")
    print(f"FPS: {1000 / average:.2f}")
    print("Detected objects:", len(results[0].boxes))

print("\n===== FINAL COMPARISON =====")

for name, average in summary.items():
    print(f"{name}: {average:.2f} ms")

speedup = summary["PyTorch"] / summary["ONNX"]

print(f"ONNX Speedup: {speedup:.2f}x")
print("\n===== COMPLETED =====")

