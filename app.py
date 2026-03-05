import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
from ultralytics import YOLO
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionAI | Object Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    .stApp {
        background: #0a0a0f;
        color: #e8e8f0;
    }

    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
    }

    .main-header h1 {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff, #7b2fff, #ff6b6b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
        margin-bottom: 0.2rem;
    }

    .main-header p {
        color: #888;
        font-size: 1.1rem;
        font-weight: 300;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .stat-card {
        background: linear-gradient(135deg, #13131f, #1a1a2e);
        border: 1px solid #2a2a4a;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
    }

    .stat-card:hover {
        border-color: #00d4ff44;
        box-shadow: 0 0 20px #00d4ff15;
    }

    .stat-number {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.5rem;
        font-weight: 600;
        color: #00d4ff;
    }

    .stat-label {
        font-size: 0.8rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-top: 0.3rem;
    }

    .detection-badge {
        display: inline-block;
        background: linear-gradient(135deg, #7b2fff22, #00d4ff22);
        border: 1px solid #7b2fff55;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.8rem;
        margin: 3px;
        font-family: 'JetBrains Mono', monospace;
        color: #a78bfa;
    }

    .section-title {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 3px;
        color: #555;
        margin-bottom: 0.8rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #1f1f35;
    }

    div[data-testid="stSidebar"] {
        background: #0d0d1a;
        border-right: 1px solid #1f1f35;
    }

    div[data-testid="stSidebar"] * {
        color: #c8c8e0;
    }

    .stButton > button {
        background: linear-gradient(135deg, #7b2fff, #00d4ff);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        width: 100%;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px #7b2fff44;
    }

    .upload-area {
        border: 2px dashed #2a2a4a;
        border-radius: 16px;
        padding: 3rem;
        text-align: center;
        transition: border-color 0.3s;
    }

    .upload-area:hover {
        border-color: #7b2fff;
    }

    .stSlider > div > div {
        background: #7b2fff !important;
    }

    .result-container {
        background: #0d0d1a;
        border: 1px solid #1f1f35;
        border-radius: 16px;
        padding: 1rem;
    }

    hr {
        border-color: #1f1f35;
    }

    .footer {
        text-align: center;
        color: #333;
        font-size: 0.8rem;
        padding: 2rem 0;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_name: str):
    return YOLO(model_name)


# ─── Detection Logic ────────────────────────────────────────────────────────────
def run_detection(image: np.ndarray, model, conf_threshold: float, iou_threshold: float):
    results = model.predict(
        image,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False
    )[0]
    annotated = results.plot(line_width=2, font_size=12)
    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])
        detections.append({"label": label, "confidence": round(conf * 100, 1)})
    return annotated, detections, results


def build_chart(detections):
    if not detections:
        return None
    df = pd.DataFrame(detections)
    counts = df.groupby("label").size().reset_index(name="count")
    counts = counts.sort_values("count", ascending=True)
    fig = go.Figure(go.Bar(
        x=counts["count"],
        y=counts["label"],
        orientation="h",
        marker=dict(
            color=counts["count"],
            colorscale=[[0, "#7b2fff"], [1, "#00d4ff"]],
            showscale=False
        ),
        text=counts["count"],
        textposition="outside",
        textfont=dict(color="#e8e8f0", family="JetBrains Mono")
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#888", family="Space Grotesk"),
        margin=dict(l=10, r=30, t=10, b=10),
        height=max(200, len(counts) * 45),
        xaxis=dict(showgrid=True, gridcolor="#1f1f35", color="#555"),
        yaxis=dict(showgrid=False, color="#aaa")
    )
    return fig


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    st.markdown('<p class="section-title">Model</p>', unsafe_allow_html=True)
    model_choice = st.selectbox(
        "YOLOv8 variant",
        ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
        index=0,
        help="n=nano (fastest), s=small, m=medium (most accurate)"
    )

    st.markdown('<p class="section-title">Detection</p>', unsafe_allow_html=True)
    conf_threshold = st.slider("Confidence Threshold", 0.1, 0.95, 0.40, 0.05,
                               help="Minimum confidence to show a detection")
    iou_threshold = st.slider("IoU Threshold", 0.1, 0.95, 0.45, 0.05,
                              help="Overlap threshold for Non-Max Suppression")

    st.markdown('<p class="section-title">Input Mode</p>', unsafe_allow_html=True)
    input_mode = st.radio("", ["📷 Image", "🎬 Video"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("### 🧠 Model Info")
    model_info = {
        "yolov8n.pt": ("Nano", "~3.2M params", "Fastest"),
        "yolov8s.pt": ("Small", "~11.2M params", "Balanced"),
        "yolov8m.pt": ("Medium", "~25.9M params", "Accurate"),
    }
    name, params, speed = model_info[model_choice]
    st.markdown(f"""
    <div class="stat-card" style="text-align:left; padding: 1rem;">
        <div style="color:#a78bfa; font-weight:600">{name}</div>
        <div style="color:#666; font-size:0.8rem; margin-top:4px">{params}</div>
        <div style="color:#00d4ff; font-size:0.8rem">{speed}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="color:#444; font-size:0.75rem; line-height:1.8">
    Detects 80 COCO classes including:<br>
    person · car · dog · cat · bicycle<br>
    laptop · phone · chair · bottle...
    </div>
    """, unsafe_allow_html=True)


# ─── Main Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>VisionAI</h1>
    <p>Real-Time Object Detection · YOLOv8 · 80 Classes</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Load model ─────────────────────────────────────────────────────────────────
with st.spinner("Loading model..."):
    model = load_model(model_choice)

# ─── Image Mode ─────────────────────────────────────────────────────────────────
if input_mode == "📷 Image":
    uploaded = st.file_uploader(
        "Drop an image here",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="Supports JPG, PNG, WEBP, BMP"
    )

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        img_array = np.array(img)

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown('<p class="section-title">Original Image</p>', unsafe_allow_html=True)
            st.image(img, use_container_width=True)

        with st.spinner("🔍 Running detection..."):
            start = time.time()
            annotated, detections, results = run_detection(img_array, model, conf_threshold, iou_threshold)
            elapsed = time.time() - start

        with col2:
            st.markdown('<p class="section-title">Detected Objects</p>', unsafe_allow_html=True)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Stats row
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="stat-card">
                <div class="stat-number">{len(detections)}</div>
                <div class="stat-label">Objects Found</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            unique = len(set(d["label"] for d in detections))
            st.markdown(f"""<div class="stat-card">
                <div class="stat-number">{unique}</div>
                <div class="stat-label">Unique Classes</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            avg_conf = round(np.mean([d["confidence"] for d in detections]), 1) if detections else 0
            st.markdown(f"""<div class="stat-card">
                <div class="stat-number">{avg_conf}%</div>
                <div class="stat-label">Avg Confidence</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="stat-card">
                <div class="stat-number">{elapsed*1000:.0f}ms</div>
                <div class="stat-label">Inference Time</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Chart + Detections
        if detections:
            col_chart, col_list = st.columns([3, 2], gap="large")

            with col_chart:
                st.markdown('<p class="section-title">Detection Breakdown</p>', unsafe_allow_html=True)
                fig = build_chart(detections)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

            with col_list:
                st.markdown('<p class="section-title">All Detections</p>', unsafe_allow_html=True)
                df = pd.DataFrame(detections).sort_values("confidence", ascending=False)
                df.index = range(1, len(df) + 1)
                df.columns = ["Class", "Confidence (%)"]
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=False
                )

            # Download
            st.markdown("<br>", unsafe_allow_html=True)
            result_pil = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            import io
            buf = io.BytesIO()
            result_pil.save(buf, format="PNG")
            st.download_button(
                "⬇️ Download Annotated Image",
                data=buf.getvalue(),
                file_name="detection_result.png",
                mime="image/png"
            )
        else:
            st.info("No objects detected above the confidence threshold. Try lowering the confidence slider.")

    else:
        # Empty state
        st.markdown("""
        <div class="upload-area">
            <div style="font-size:3rem; margin-bottom:1rem">📸</div>
            <div style="color:#888; font-size:1.1rem">Upload an image to start detecting</div>
            <div style="color:#555; font-size:0.85rem; margin-top:0.5rem">JPG · PNG · WEBP · BMP</div>
        </div>
        """, unsafe_allow_html=True)

# ─── Video Mode ─────────────────────────────────────────────────────────────────
elif input_mode == "🎬 Video":
    uploaded_video = st.file_uploader(
        "Drop a video here",
        type=["mp4", "avi", "mov", "mkv"],
        help="Supports MP4, AVI, MOV, MKV"
    )

    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        tfile.flush()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        st.markdown(f"""
        <div class="stat-card" style="text-align:left; display:flex; gap:2rem; padding:1rem 2rem">
            <div><span style="color:#00d4ff; font-family:'JetBrains Mono'">{total_frames}</span> <span style="color:#666; font-size:0.85rem">frames</span></div>
            <div><span style="color:#00d4ff; font-family:'JetBrains Mono'">{fps:.0f}</span> <span style="color:#666; font-size:0.85rem">fps</span></div>
            <div><span style="color:#00d4ff; font-family:'JetBrains Mono'">{width}×{height}</span> <span style="color:#666; font-size:0.85rem">resolution</span></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        frame_skip = st.slider("Process every N frames (speed vs quality)", 1, 10, 3,
                               help="Higher = faster processing, fewer detections")

        if st.button("🚀 Run Detection on Video"):
            cap = cv2.VideoCapture(tfile.name)
            out_path = tempfile.mktemp(suffix="_output.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

            progress = st.progress(0)
            status = st.empty()
            preview = st.empty()
            all_detections = []

            frame_idx = 0
            last_annotated = None

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    annotated, dets, _ = run_detection(frame, model, conf_threshold, iou_threshold)
                    last_annotated = annotated
                    all_detections.extend(dets)
                else:
                    annotated = last_annotated if last_annotated is not None else frame

                out.write(annotated)

                if frame_idx % 15 == 0:
                    prog = frame_idx / total_frames
                    progress.progress(min(prog, 1.0))
                    status.markdown(f"<span style='color:#666; font-size:0.85rem'>Processing frame {frame_idx}/{total_frames}</span>", unsafe_allow_html=True)
                    preview.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True, caption="Live preview")

                frame_idx += 1

            cap.release()
            out.release()

            progress.progress(1.0)
            status.markdown("<span style='color:#00d4ff'>✅ Processing complete!</span>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""<div class="stat-card">
                    <div class="stat-number">{len(all_detections)}</div>
                    <div class="stat-label">Total Detections</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                unique = len(set(d["label"] for d in all_detections))
                st.markdown(f"""<div class="stat-card">
                    <div class="stat-number">{unique}</div>
                    <div class="stat-label">Unique Classes</div>
                </div>""", unsafe_allow_html=True)
            with c3:
                avg_conf = round(np.mean([d["confidence"] for d in all_detections]), 1) if all_detections else 0
                st.markdown(f"""<div class="stat-card">
                    <div class="stat-number">{avg_conf}%</div>
                    <div class="stat-label">Avg Confidence</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if all_detections:
                st.markdown('<p class="section-title">Detection Frequency</p>', unsafe_allow_html=True)
                fig = build_chart(all_detections)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

            with open(out_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Annotated Video",
                    data=f.read(),
                    file_name="detection_output.mp4",
                    mime="video/mp4"
                )

            os.unlink(tfile.name)

    else:
        st.markdown("""
        <div class="upload-area">
            <div style="font-size:3rem; margin-bottom:1rem">🎬</div>
            <div style="color:#888; font-size:1.1rem">Upload a video to start detecting</div>
            <div style="color:#555; font-size:0.85rem; margin-top:0.5rem">MP4 · AVI · MOV · MKV</div>
        </div>
        """, unsafe_allow_html=True)


st.markdown("""
<div class="footer">
    Built with YOLOv8 · Streamlit · OpenCV &nbsp;|&nbsp; github.com/yourhandle/visionai
</div>
""", unsafe_allow_html=True)
