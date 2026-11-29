from pathlib import Path
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import time

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO
import torch
import cv2

# =========================================================
# CPU OPTIMIZATION
# =========================================================

torch.set_num_threads(8)
cv2.setNumThreads(1)
# 1. Configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.onnx"
CSS_PATH = BASE_DIR / "assets" / "style.css"

st.set_page_config(page_title="FoodVision AI", page_icon="🍎", layout="wide")

if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# 2. Model and session state
@st.cache_resource
def load_model(path, modified_ns):
    return YOLO(str(MODEL_PATH), task="detect")

try:
    model_version = MODEL_PATH.stat().st_mtime_ns
    model = load_model(str(MODEL_PATH), model_version)
    if model.task != "detect":
        raise ValueError(f"Model có tác vụ {model.task}, ứng dụng cần Object Detection.")
    names = model.names
    class_names = list(names.values()) if isinstance(names, dict) else list(names)
except Exception as exc:
    st.error(f"Không thể tải model: {exc}")
    st.info("Kiểm tra file models/best.pt và phiên bản Ultralytics trong .venv.")
    st.stop()

if "fv_history" not in st.session_state:
    st.session_state.fv_history = []
if "fv_result" not in st.session_state:
    st.session_state.fv_result = None

# 3. Sidebar
with st.sidebar:
    st.markdown("## 🍎 FoodVision AI")
    st.caption("AI FOOD DETECTION • V2.0")
    st.success("Model đã được tải")
    st.markdown("### Menu")
    page = st.radio("Điều hướng", ["Nhận diện", "Lịch sử", "Thống kê", "Giới thiệu"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### ⚙️ Cấu hình AI")
    confidence = st.slider("Ngưỡng tin cậy", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("Ngưỡng IoU", 0.10, 0.90, 0.50, 0.05, help="Có thể không tác động với model end-to-end không sử dụng NMS.")
    imgsz = st.selectbox("Kích thước ảnh", [512, 640], index=1)
    st.markdown("---")
    st.caption(f"Model: {MODEL_PATH.name} · {len(class_names)} lớp")
    st.caption("Thiết bị: CPU · Ultralytics")

st.markdown('<div class="main-title">🍎 FoodVision AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Nhận diện thực phẩm thông minh • Computer Vision Dashboard</div>', unsafe_allow_html=True)

# 4. Inference helpers
COLUMNS = ["Class", "Confidence", "X1", "Y1", "X2", "Y2"]


def run_detection(image):
    start = time.perf_counter()
    result = model.predict(source=image, conf=confidence, iou=iou,
                           imgsz=imgsz, device="cpu", verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    rows = []
    if result.boxes is not None:
        for box in result.boxes:
            cls = int(box.cls.item())
            score = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            rows.append({"Class": result.names[cls], "Confidence": score,
                         "X1": round(x1, 2), "Y1": round(y1, 2),
                         "X2": round(x2, 2), "Y2": round(y2, 2)})
    df = pd.DataFrame(rows, columns=COLUMNS)
    annotated = Image.fromarray(result.plot()[:, :, ::-1].copy())
    return df, annotated, elapsed_ms


def show_metrics(df, elapsed_ms):
    cols = st.columns(4)
    cols[0].metric("Vật thể phát hiện", len(df))
    cols[1].metric("Loại thực phẩm", df["Class"].nunique())
    mean = f'{df["Confidence"].mean():.1%}' if not df.empty else "—"
    cols[2].metric("Tin cậy trung bình", mean)
    cols[3].metric("Thời gian xử lý", f"{elapsed_ms:.0f} ms")


def show_counts(df):
    counts = df.groupby("Class").size().rename("Số lượng").sort_values(ascending=False)
    st.bar_chart(counts)
    st.dataframe(counts.reset_index().rename(columns={"Class": "Thực phẩm"}),
                 hide_index=True, use_container_width=True)

# 5. Detection page
if page == "Nhận diện":
    st.header("Nhận diện thực phẩm")
    st.caption("Tải ảnh lên và nhấn bắt đầu để AI phân tích hình ảnh.")
    uploaded = st.file_uploader("Chọn ảnh thực phẩm", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is None:
        st.info("Chưa có ảnh. Hãy chọn một ảnh thực phẩm để bắt đầu.")
        with st.expander(f"Danh sách {len(class_names)} loại thực phẩm hỗ trợ", expanded=True):
            cols = st.columns(4)
            for i, name in enumerate(class_names):
                cols[i % 4].write(f"• {name}")
    else:
        raw = uploaded.getvalue()
        image_key = sha256(raw).hexdigest()
        try:
            with Image.open(BytesIO(raw)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except Exception as exc:
            st.error(f"Không thể đọc ảnh: {exc}")
            st.stop()
        settings = (confidence, iou, imgsz, model_version)
        if st.button("🚀 Bắt đầu nhận diện", type="primary", use_container_width=True):
            st.session_state.fv_result = None
            try:
                with st.spinner("AI đang phân tích hình ảnh..."):
                    df, annotated, elapsed_ms = run_detection(image)
                st.session_state.fv_result = {"key": image_key, "settings": settings,
                                             "df": df, "annotated": annotated, "ms": elapsed_ms}
                entry = {"Thời gian": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                         "Tên ảnh": uploaded.name, "Vật thể": len(df),
                         "Số loại": df["Class"].nunique(), "Xử lý (ms)": round(elapsed_ms, 1),
                         "Tin cậy TB (%)": round(df["Confidence"].mean() * 100, 2) if not df.empty else None,
                         "counts": df["Class"].value_counts().to_dict()}
                st.session_state.fv_history.insert(0, entry)
            except Exception as exc:
                st.error(f"Nhận diện thất bại: {exc}")
        saved = st.session_state.fv_result
        valid = saved is not None and saved["key"] == image_key and saved["settings"] == settings
        left, right = st.columns(2)
        with left:
            st.subheader("Ảnh gốc")
            st.image(image, use_container_width=True)
        with right:
            st.subheader("Kết quả AI")
            if valid:
                st.image(saved["annotated"], use_container_width=True)
            else:
                st.info("Nhấn Bắt đầu nhận diện để hiển thị kết quả với ảnh và cấu hình hiện tại.")
        if valid:
            df = saved["df"]
            st.divider()
            st.subheader("Tổng quan nhận diện")
            show_metrics(df, saved["ms"])
            if df.empty:
                st.warning("Không phát hiện thực phẩm. Thử ảnh khác hoặc giảm ngưỡng tin cậy.")
            else:
                results_tab, chart_tab, details_tab = st.tabs(["Kết quả", "Biểu đồ", "Chi tiết kỹ thuật"])
                with results_tab:
                    for row in df.sort_values("Confidence", ascending=False).itertuples(index=False):
                        a, b = st.columns([3, 1])
                        a.write(str(row.Class))
                        b.write(f"{row.Confidence:.1%}")
                        st.progress(float(row.Confidence))
                with chart_tab:
                    show_counts(df)
                with details_tab:
                    display_df = df.copy()
                    display_df["Confidence"] = display_df["Confidence"].map(lambda x: f"{x:.2%}")
                    st.dataframe(display_df, hide_index=True, use_container_width=True)
            png = BytesIO()
            saved["annotated"].save(png, format="PNG")
            d1, d2 = st.columns(2)
            d1.download_button("📥 Tải kết quả CSV", df.to_csv(index=False).encode("utf-8-sig"),
                               "foodvision_results.csv", "text/csv", use_container_width=True)
            d2.download_button("🖼️ Tải ảnh nhận diện", png.getvalue(), "foodvision_detection.png",
                               "image/png", use_container_width=True)

# 6. History page
elif page == "Lịch sử":
    st.header("Lịch sử nhận diện")
    st.caption("Lưu tạm trong phiên làm việc; không phải cơ sở dữ liệu lâu dài.")
    history = st.session_state.fv_history
    if not history:
        st.info("Chưa có lần nhận diện nào.")
    else:
        df = pd.DataFrame([{k: v for k, v in h.items() if k != "counts"} for h in history])
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Tải lịch sử CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           "foodvision_history.csv", "text/csv")
        if st.button("Xóa lịch sử"):
            st.session_state.fv_history = []
            st.rerun()

# 7. Statistics page
elif page == "Thống kê":
    st.header("Thống kê thực phẩm")
    st.caption("Tổng hợp các lần nhận diện trong phiên; ảnh được nhận diện lại sẽ được tính thêm.")
    history = st.session_state.fv_history
    if not history:
        st.info("Hãy thực hiện nhận diện trước để xem thống kê.")
    else:
        counts = {}
        for h in history:
            for name, count in h["counts"].items():
                counts[name] = counts.get(name, 0) + count
        a, b, c = st.columns(3)
        a.metric("Lượt nhận diện", len(history))
        b.metric("Tổng vật thể", sum(counts.values()))
        c.metric("Loại thực phẩm", len(counts))
        if counts:
            chart = pd.Series(counts, name="Số lượng").sort_values(ascending=False)
            st.bar_chart(chart)
            st.dataframe(chart.rename_axis("Thực phẩm").reset_index(), hide_index=True, use_container_width=True)
        else:
            st.info("Các lần nhận diện chưa phát hiện vật thể nào.")

# 8. About page
else:
    st.header("Giới thiệu FoodVision AI")
    st.write("Hệ thống nhận diện và thống kê thực phẩm từ hình ảnh sử dụng mô hình YOLO Object Detection.")
    a, b, c = st.columns(3)
    a.metric("Số lớp", len(class_names))
    b.metric("Thiết bị", "CPU")
    c.metric("Phiên bản", "2.0")
    st.write(f"**Model:** `{MODEL_PATH.name}`")
    st.write(f"**Tác vụ:** `{model.task}`")
    st.write("**Framework:** Streamlit, Ultralytics, Pandas, Pillow")
    with st.expander("Danh sách lớp của model", expanded=True):
        st.write(", ".join(map(str, class_names)))
    st.caption("Độ tin cậy dự đoán không phải độ chính xác được đo trên tập kiểm thử.")

st.divider()
st.caption("FoodVision AI 2.0 • Intelligent Food Detection System")
