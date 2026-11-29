
from pathlib import Path
from ultralytics import YOLO
import cv2

# ==========================================
# 1. DUONG DAN MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"

# ==========================================
# 2. CHON ANH TEST
# ==========================================

IMAGE_PATH = BASE_DIR / "assets" / "apple_test.jpg"

# ==========================================
# 3. KIEM TRA FILE
# ==========================================

print("=" * 60)
print("FOODVISION AI - TEST MODEL TRUC TIEP")
print("=" * 60)

print("Model:", MODEL_PATH)
print("Model ton tai:", MODEL_PATH.exists())

print("Anh test:", IMAGE_PATH)
print("Anh ton tai:", IMAGE_PATH.exists())

if not MODEL_PATH.exists():
    raise FileNotFoundError("Khong tim thay best.pt")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        "Khong tim thay anh test.jpg trong thu muc assets"
    )

# ==========================================
# 4. LOAD MODEL
# ==========================================

print("\nDang load model...")

model = YOLO(str(MODEL_PATH))

print("Load model thanh cong!")
print("Classes:", model.names)

# ==========================================
# 5. CHAY NHAN DIEN
# ==========================================

print("\nDang chay detection...")

results = model.predict(
    source=str(IMAGE_PATH),
    conf=0.25,
    iou=0.50,
    imgsz=640,
    device="cpu",
    verbose=False
)

result = results[0]

# ==========================================
# 6. IN KET QUA
# ==========================================

print("\n" + "=" * 60)
print("KET QUA NHAN DIEN")
print("=" * 60)

boxes = result.boxes

if boxes is None or len(boxes) == 0:
    print("Khong phat hien vat the nao!")
else:
    print("Tong so vat the:", len(boxes))

    for i, box in enumerate(boxes, start=1):
        cls_id = int(box.cls.item())
        confidence = float(box.conf.item())

        xyxy = box.xyxy[0].tolist()

        class_name = model.names[cls_id]

        print(f"\nVat the {i}")
        print("Class:", class_name)
        print("Confidence:", round(confidence, 4))
        print("Bounding Box:", [round(x, 2) for x in xyxy])

# ==========================================
# 7. VE BOUNDING BOX
# ==========================================

annotated = result.plot()

# Luu anh ket qua
OUTPUT_PATH = BASE_DIR / "test_result.jpg"

cv2.imwrite(str(OUTPUT_PATH), annotated)

print("\nDa luu anh:", OUTPUT_PATH)

# ==========================================
# 8. THONG KE CLASS
# ==========================================

print("\n" + "=" * 60)
print("THONG KE CLASS")
print("=" * 60)

if boxes is not None and len(boxes) > 0:
    counts = {}

    for box in boxes:
        cls_id = int(box.cls.item())
        class_name = model.names[cls_id]

        counts[class_name] = counts.get(class_name, 0) + 1

    for name, quantity in counts.items():
        print(f"{name}: {quantity}")

print("\nTEST HOAN TAT!")
