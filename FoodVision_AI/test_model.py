
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# FOODVISION AI - KIEM TRA MODEL
# ==========================================

model_path = Path("models/best.pt")

print("=" * 50)
print("FOODVISION AI - MODEL CHECK")
print("=" * 50)

if not model_path.exists():
    print("ERROR: Khong tim thay file models/best.pt")
    exit()

print(f"Model path: {model_path.resolve()}")
print(f"Dung luong: {model_path.stat().st_size / (1024 * 1024):.2f} MB")

try:
    print("\nDang load model...")
    model = YOLO(str(model_path))

    print("\nLOAD MODEL THANH CONG!")
    print(f"So class: {len(model.names)}")
    print("\nDANH SACH 10 LOAI THUC PHAM:")

    for class_id, name in model.names.items():
        print(f"{class_id}: {name}")

    print("\n" + "=" * 50)
    print("FOODVISION AI - MODEL SAN SANG")
    print("=" * 50)

except Exception as e:
    print("\nLOI KHI LOAD MODEL:")
    print(e)
