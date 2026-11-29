
from pathlib import Path
import time

import streamlit as st
import pandas as pd
from PIL import Image
from ultralytics import YOLO


# =========================================================
# 1. CONFIG
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"

CLASS_NAMES = [
    "Apple",
    "Banana",
    "Orange",
    "Tomato",
    "Carrot",
    "Potato",
    "Cucumber",
    "Chicken",
    "Beef",
    "Egg",
]


st.set_page_config(
    page_title="FoodVision AI",
    page_icon="🍎",
    layout="wide",
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
        color: #E8EAF0;
    }

    [data-testid="stSidebar"] {
        background-color: #171B24;
    }

    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #72E6A1;
        margin-bottom: 0px;
    }

    .sub-title {
        color: #A0A8B8;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .metric-card {
        background-color: #1B2130;
        border: 1px solid #30394D;
        padding: 18px;
        border-radius: 14px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #72E6A1;
    }

    div[data-testid="stMetric"] {
        background-color: #1B2130;
        border: 1px solid #30394D;
        padding: 15px;
        border-radius: 12px;
    }

    .stButton button {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay model: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


try:
    model = load_model()
except Exception as e:
    st.error(f"Không thể tải model: {e}")
    st.stop()


# =========================================================
# 4. SIDEBAR
# =========================================================

st.sidebar.markdown("## ⚙️ Cấu hình AI")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
)

iou_threshold = st.sidebar.slider(
    "IoU Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
)

image_size = st.sidebar.selectbox(
    "Image Size",
    options=[512, 640],
    index=1,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🧠 Model Information")
st.sidebar.write("**Model:** YOLO26n")
st.sidebar.write("**Classes:** 10")
st.sidebar.write("**Device:** CPU")
st.sidebar.write("**Framework:** Ultralytics")


# =========================================================
# 5. HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🍎 FoodVision AI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">'
    'AI Food Detection System — Intelligent food recognition'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown("---")


# =========================================================
# 6. UPLOAD IMAGE
# =========================================================

uploaded_file = st.file_uploader(
    "📷 Tải ảnh thực phẩm lên để nhận diện",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is None:
    st.info("Hãy tải một ảnh thực phẩm lên để bắt đầu nhận diện.")

    st.markdown("### 🎯 10 loại thực phẩm hỗ trợ")

    cols = st.columns(5)

    for i, name in enumerate(CLASS_NAMES):
        cols[i % 5].markdown(f"**{name}**")

    st.stop()


# =========================================================
# 7. READ IMAGE
# =========================================================

image = Image.open(uploaded_file).convert("RGB")


# =========================================================
# 8. DETECTION
# =========================================================

with st.spinner("🤖 AI đang phân tích hình ảnh..."):

    start_time = time.perf_counter()

    results = model.predict(
        source=image,
        conf=confidence,
        iou=iou_threshold,
        imgsz=image_size,
        device="cpu",
        verbose=False,
    )

    elapsed_time = time.perf_counter() - start_time

result = results[0]


# =========================================================
# 9. EXTRACT DETECTIONS
# =========================================================

detections = []

if result.boxes is not None:

    for box in result.boxes:

        class_id = int(box.cls[0].item())
        score = float(box.conf[0].item())

        xyxy = box.xyxy[0].tolist()

        class_name = model.names[class_id]

        detections.append({
            "Class": class_name,
            "Confidence": round(score, 4),
            "X1": round(xyxy[0], 2),
            "Y1": round(xyxy[1], 2),
            "X2": round(xyxy[2], 2),
            "Y2": round(xyxy[3], 2),
        })


df = pd.DataFrame(detections)


# =========================================================
# 10. DISPLAY IMAGES
# =========================================================

st.markdown("## 🖼️ Kết quả nhận diện")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Ảnh gốc")
    st.image(image, use_container_width=True)

with col2:
    st.markdown("### AI Detection")
    annotated_image = result.plot()
    annotated_image = annotated_image[:, :, ::-1]
    st.image(annotated_image, use_container_width=True)


# =========================================================
# 11. METRICS
# =========================================================

total_objects = len(detections)

unique_classes = (
    df["Class"].nunique()
    if not df.empty
    else 0
)

avg_confidence = (
    df["Confidence"].mean() * 100
    if not df.empty
    else 0
)

fps = (
    1 / elapsed_time
    if elapsed_time > 0
    else 0
)

st.markdown("---")
st.markdown("## 📊 Detection Overview")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Total Objects", total_objects)

m2.metric("Unique Classes", unique_classes)

m3.metric(
    "Average Confidence",
    f"{avg_confidence:.2f}%"
)

m4.metric(
    "Inference Time",
    f"{elapsed_time * 1000:.2f} ms"
)


# =========================================================
# 12. CLASS STATISTICS
# =========================================================

st.markdown("---")
st.markdown("## 📦 Thống kê thực phẩm")

if not df.empty:

    class_counts = df["Class"].value_counts()

    chart_data = pd.DataFrame({
        "Food": class_counts.index,
        "Quantity": class_counts.values,
    })

    st.bar_chart(
        chart_data.set_index("Food"),
        y="Quantity",
    )

    st.markdown("### Số lượng theo từng loại")

    st.dataframe(
        chart_data,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.warning(
        "Không phát hiện thực phẩm nào. "
        "Bạn có thể thử ảnh khác hoặc giảm Confidence Threshold."
    )


# =========================================================
# 13. DETECTION DETAILS
# =========================================================

st.markdown("---")
st.markdown("## 🔍 Chi tiết nhận diện")

if not df.empty:

    display_df = df.copy()

    display_df["Confidence"] = (
        display_df["Confidence"] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    # CSV EXPORT
    csv_data = df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 Download Detection Results (CSV)",
        data=csv_data,
        file_name="foodvision_detection_results.csv",
        mime="text/csv",
    )


# =========================================================
# 14. FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "FoodVision AI | YOLO26n | AI Food Detection System"
)
