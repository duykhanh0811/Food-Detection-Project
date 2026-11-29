
import time
import torch
import cv2
from ultralytics import YOLO
from pathlib import Path

# CPU Optimization
torch.set_num_threads(8)
cv2.setNumThreads(1)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"
IMAGE_PATH = BASE_DIR / "assets" / "apple_test.jpg"

model = YOLO(str(MODEL_PATH))

print("===== FOODVISION BENCHMARK =====")
print("Device: CPU")
print("CPU Threads:", torch.get_num_threads())

for size in [640, 512]:

    print(f"\nImage Size: {size}")

    # Warmup
    model.predict(
        source=str(IMAGE_PATH),
        imgsz=size,
        device="cpu",
        conf=0.25,
        iou=0.50,
        verbose=False
    )

    times = []

    for i in range(5):

        start = time.perf_counter()

        model.predict(
            source=str(IMAGE_PATH),
            imgsz=size,
            device="cpu",
            conf=0.25,
            iou=0.50,
            verbose=False
        )

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        print(f"Run {i+1}: {elapsed:.2f} ms")

    average = sum(times) / len(times)

    print(f"Average: {average:.2f} ms")
    print(f"FPS: {1000 / average:.2f}")

print("\n===== COMPLETED =====")
